"""Workflow orchestrator: a deterministic state machine.

Code owns the workflow; LLMs reason inside each step. An agent cannot
skip review, testing, debate, or judgment, approve its own code, or loop
forever — transitions are validated here, the correction loop is capped,
and code-level guards override a Judge that approves failing tests or
critical security issues.

Pipeline:
    REQUESTED -> PLANNED -> DESIGNED -> IN_DEVELOPMENT -> IN_REVIEW
      -> TESTING -> DEBATING -> JUDGED
           APPROVED          -> JUDGED (Phase 4 prepares the PR)
           NEEDS_REVISION    -> IN_DEVELOPMENT (attempts < max_attempts)
           attempts exhausted / NEEDS_HUMAN_REVIEW -> NEEDS_HUMAN_REVIEW
           REJECTED          -> STOPPED
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .agents.core import (
    CodeReviewerAgent,
    DeveloperAgent,
    ProjectManagerAgent,
    SoftwareArchitectAgent,
)
from .agents.decision import (
    JudgeAgent,
    NegativeAdvocateAgent,
    PositiveAdvocateAgent,
    TestEngineerAgent,
)
from .context import build_context
from .domain import (
    AgentMessage,
    AgentResult,
    AgentRole,
    Decision,
    Severity,
    Task,
    TaskStatus,
)
from .git_tools import GitRepo, PullRequest
from .llm import LLMProvider
from .memory import Memory
from .testing import TestReport, run_tests
from .workspace import write_files

ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.REQUESTED: frozenset({TaskStatus.PLANNED}),
    TaskStatus.PLANNED: frozenset({TaskStatus.DESIGNED}),
    TaskStatus.DESIGNED: frozenset({TaskStatus.IN_DEVELOPMENT}),
    TaskStatus.IN_DEVELOPMENT: frozenset({TaskStatus.IN_REVIEW}),
    TaskStatus.IN_REVIEW: frozenset({TaskStatus.TESTING}),
    TaskStatus.TESTING: frozenset({TaskStatus.DEBATING}),
    TaskStatus.DEBATING: frozenset({TaskStatus.JUDGED}),
    TaskStatus.JUDGED: frozenset(
        {
            TaskStatus.PR_PREPARED,
            TaskStatus.IN_DEVELOPMENT,  # correction cycle
            TaskStatus.NEEDS_HUMAN_REVIEW,
            TaskStatus.STOPPED,
        }
    ),
    TaskStatus.PR_PREPARED: frozenset({TaskStatus.INTEGRATED}),
    TaskStatus.INTEGRATED: frozenset(),
    TaskStatus.NEEDS_HUMAN_REVIEW: frozenset(),
    TaskStatus.STOPPED: frozenset(),
}


class WorkflowError(RuntimeError):
    pass


@dataclass
class RunReport:
    task_id: str
    status: TaskStatus
    plan: AgentResult | None = None
    design: AgentResult | None = None
    implementation: AgentResult | None = None
    review: AgentResult | None = None
    test_engineer: AgentResult | None = None
    test_report: TestReport | None = None
    positive: AgentResult | None = None
    negative: AgentResult | None = None
    judge: AgentResult | None = None
    decision: Decision | None = None
    attempts: int = 0
    branch: str = ""
    commits: list[str] = field(default_factory=list)
    pull_request: PullRequest | None = None
    files_written: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def blocking_issues(self) -> list:
        if not self.review:
            return []
        return [
            i for i in self.review.issues
            if i.severity in (Severity.HIGH, Severity.CRITICAL)
        ]


class Orchestrator:
    def __init__(
        self,
        llm: LLMProvider,
        memory: Memory,
        workspace: str | Path,
        max_attempts: int = 3,
        git_enabled: bool = False,
        push: bool = False,
    ) -> None:
        self.git_enabled = git_enabled
        self.push = push
        self.repo = GitRepo(workspace) if git_enabled else None
        self.memory = memory
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.max_attempts = max(1, max_attempts)
        self.pm = ProjectManagerAgent(llm, memory)
        self.architect = SoftwareArchitectAgent(llm, memory)
        self.developer = DeveloperAgent(llm, memory)
        self.reviewer = CodeReviewerAgent(llm, memory)
        self.test_engineer = TestEngineerAgent(llm, memory)
        self.positive = PositiveAdvocateAgent(llm, memory)
        self.negative = NegativeAdvocateAgent(llm, memory)
        self.judge = JudgeAgent(llm, memory)

    # -- state machine --------------------------------------------------------
    def transition(self, task: Task, new_status: TaskStatus, reason: str) -> None:
        allowed = ALLOWED_TRANSITIONS.get(task.status, frozenset())
        if new_status not in allowed:
            raise WorkflowError(
                f"Illegal transition {task.status.value} -> {new_status.value}"
            )
        old = task.status
        task.status = new_status
        self.memory.save_task(task)
        self.memory.log_event(
            actor=AgentRole.SYSTEM.value,
            event_type="status_changed",
            task_id=task.id,
            payload={"from": old.value, "to": new_status.value, "reason": reason},
        )

    def _message(
        self, task: Task, sender: AgentRole, receiver: AgentRole,
        objective: str, result: AgentResult,
        related_files: list[str] | None = None,
    ) -> None:
        self.memory.save_message(
            AgentMessage(
                task_id=task.id,
                sender=sender,
                receiver=receiver,
                objective=objective,
                result=result.summary,
                related_files=related_files or [],
                problems=[i.title for i in result.issues],
                next_action=result.next_action,
            )
        )

    @staticmethod
    def _require(result: AgentResult, key: str, agent_name: str) -> None:
        if not result.artifacts.get(key):
            raise WorkflowError(
                f"{agent_name} did not return required artifact '{key}'"
            )

    # -- pipeline -------------------------------------------------------------
    def run(self, title: str, request: str) -> RunReport:
        task = Task(title=title, description=request)
        self.memory.save_task(task)
        self.memory.log_event(
            actor=AgentRole.HUMAN.value, event_type="task_created",
            task_id=task.id, payload={"title": title},
        )
        report = RunReport(task_id=task.id, status=task.status)
        try:
            self._plan_and_design(task, report, request)
            feedback = ""
            while True:
                self._develop_review_test_debate_judge(task, report, feedback)
                report.attempts = task.attempts
                if report.decision is Decision.APPROVED:
                    self._prepare_pr(task, report)
                    break
                if report.decision is Decision.REJECTED:
                    self.transition(task, TaskStatus.STOPPED, "Judge rejected")
                    break
                if report.decision is Decision.NEEDS_HUMAN_REVIEW:
                    self.transition(
                        task, TaskStatus.NEEDS_HUMAN_REVIEW,
                        "Judge requested human review",
                    )
                    break
                # NEEDS_REVISION: correction cycle, hard-capped
                if task.attempts >= self.max_attempts:
                    self.transition(
                        task, TaskStatus.NEEDS_HUMAN_REVIEW,
                        f"Correction attempts exhausted ({self.max_attempts})",
                    )
                    break
                feedback = self._feedback(report)
                self.transition(
                    task, TaskStatus.IN_DEVELOPMENT,
                    f"Correction cycle {task.attempts + 1}",
                )
            self.memory.log_event(
                actor=AgentRole.SYSTEM.value, event_type="run_complete",
                task_id=task.id,
                payload={
                    "status": task.status.value,
                    "decision": report.decision.value if report.decision else None,
                    "attempts": task.attempts,
                },
            )
        except Exception as exc:  # agent failure, bad artifacts, security
            report.error = f"{type(exc).__name__}: {exc}"
            task.status = TaskStatus.NEEDS_HUMAN_REVIEW
            self.memory.save_task(task)
            self.memory.log_event(
                actor=AgentRole.SYSTEM.value, event_type="run_failed",
                task_id=task.id, payload={"error": report.error},
            )
        report.status = task.status
        report.attempts = task.attempts
        return report

    def _plan_and_design(
        self, task: Task, report: RunReport, request: str
    ) -> None:
        report.plan = self.pm.run(
            task.id,
            objective=f"Plan this request: {request}",
            context=build_context(self.memory, task.id, AgentRole.PROJECT_MANAGER),
        )
        self._require(report.plan, "subtasks", "Project Manager")
        self.memory.save_artifact(
            task.id, "plan", AgentRole.PROJECT_MANAGER.value,
            report.plan.artifacts,
        )
        self._message(
            task, AgentRole.PROJECT_MANAGER, AgentRole.SOFTWARE_ARCHITECT,
            "Design the architecture for this plan", report.plan,
        )
        task.assignee = AgentRole.SOFTWARE_ARCHITECT
        self.transition(task, TaskStatus.PLANNED, "PM produced a plan")

        report.design = self.architect.run(
            task.id,
            objective="Design the technical architecture",
            context=build_context(
                self.memory, task.id, AgentRole.SOFTWARE_ARCHITECT
            ),
        )
        self._require(report.design, "files", "Software Architect")
        self.memory.save_artifact(
            task.id, "design", AgentRole.SOFTWARE_ARCHITECT.value,
            report.design.artifacts,
        )
        self._message(
            task, AgentRole.SOFTWARE_ARCHITECT, AgentRole.DEVELOPER,
            "Implement following this architecture", report.design,
        )
        task.assignee = AgentRole.DEVELOPER
        self.transition(task, TaskStatus.DESIGNED, "Architect produced a design")
        if self.repo is not None:
            self.repo.init()
            task.branch = self.repo.create_task_branch(task.title, task.id)
            self.memory.save_task(task)
            self.memory.log_event(
                actor=AgentRole.SYSTEM.value, event_type="branch_created",
                task_id=task.id, payload={"branch": task.branch},
            )
        self.transition(task, TaskStatus.IN_DEVELOPMENT, "Developer started")

    def _develop_review_test_debate_judge(
        self, task: Task, report: RunReport, feedback: str
    ) -> None:
        # Development
        task.attempts += 1
        self.memory.save_task(task)
        objective = "Implement the planned subtasks"
        if feedback:
            objective = "Fix the implementation using the correction feedback"
        report.implementation = self.developer.run(
            task.id, objective=objective,
            context=build_context(
                self.memory, task.id, AgentRole.DEVELOPER, feedback=feedback
            ),
        )
        self._require(report.implementation, "files", "Developer")
        report.files_written = write_files(
            self.workspace,
            report.implementation.artifacts["files"],
            actor=AgentRole.DEVELOPER,
        )
        self.memory.save_artifact(
            task.id, "implementation", AgentRole.DEVELOPER.value,
            report.implementation.artifacts,
        )
        if self.repo is not None:
            commit = self.repo.commit_files(
                report.files_written,
                report.implementation.artifacts.get(
                    "commit_message", "feat: implement planned subtasks"
                ),
                actor=AgentRole.DEVELOPER, task_id=task.id,
            )
            if commit:
                report.commits.append(commit)
                self.memory.log_event(
                    actor=AgentRole.DEVELOPER.value,
                    event_type="commit_created", task_id=task.id,
                    payload={"commit": commit, "branch": task.branch},
                )
        self._message(
            task, AgentRole.DEVELOPER, AgentRole.CODE_REVIEWER,
            "Review this implementation", report.implementation,
            related_files=report.files_written,
        )
        task.assignee = AgentRole.CODE_REVIEWER
        self.transition(
            task, TaskStatus.IN_REVIEW,
            f"Developer wrote {len(report.files_written)} file(s) "
            f"(attempt {task.attempts})",
        )

        # Independent review
        report.review = self.reviewer.run(
            task.id,
            objective="Review the implementation against the requirements",
            context=build_context(
                self.memory, task.id, AgentRole.CODE_REVIEWER,
                workspace=self.workspace,
            ),
        )
        self.memory.save_artifact(
            task.id, "review", AgentRole.CODE_REVIEWER.value,
            {**report.review.artifacts,
             "issues": [i.to_dict() for i in report.review.issues]},
        )
        self._message(
            task, AgentRole.CODE_REVIEWER, AgentRole.TEST_ENGINEER,
            "Review complete; validate with tests", report.review,
            related_files=report.files_written,
        )
        task.assignee = AgentRole.TEST_ENGINEER
        self.transition(task, TaskStatus.TESTING, "Review complete")

        # Testing: Test Engineer writes tests, code executes them for real
        report.test_engineer = self.test_engineer.run(
            task.id,
            objective="Write tests verifying the acceptance criteria",
            context=build_context(
                self.memory, task.id, AgentRole.TEST_ENGINEER,
                workspace=self.workspace,
            ),
        )
        self._require(report.test_engineer, "files", "Test Engineer")
        test_files = write_files(
            self.workspace,
            report.test_engineer.artifacts["files"],
            actor=AgentRole.TEST_ENGINEER,
            tool="write_tests",
        )
        if self.repo is not None:
            commit = self.repo.commit_files(
                test_files, "test: add tests for acceptance criteria",
                actor=AgentRole.TEST_ENGINEER, task_id=task.id,
            )
            if commit:
                report.commits.append(commit)
        report.test_report = run_tests(self.workspace)
        self.memory.save_artifact(
            task.id, "test_report", AgentRole.TEST_ENGINEER.value,
            {**report.test_report.to_dict(), "test_files": test_files},
        )
        self.memory.log_event(
            actor=AgentRole.TEST_ENGINEER.value, event_type="tests_executed",
            task_id=task.id,
            payload={
                "passed": report.test_report.passed,
                "tests_run": report.test_report.tests_run,
                "failures": report.test_report.failures,
                "errors": report.test_report.errors,
            },
        )
        self._message(
            task, AgentRole.TEST_ENGINEER, AgentRole.POSITIVE_ADVOCATE,
            "Tests executed; debate the evidence", report.test_engineer,
            related_files=test_files,
        )
        self.transition(task, TaskStatus.DEBATING, "Tests executed")

        # Debate: the Advocates are independent, so they run in parallel
        # (Phase 6). Set MACSE_PARALLEL=0 to force sequential execution.
        def run_positive():
            return self.positive.run(
                task.id,
                objective="Defend approval with technical evidence",
                context=build_context(
                    self.memory, task.id, AgentRole.POSITIVE_ADVOCATE
                ),
            )

        def run_negative():
            return self.negative.run(
                task.id,
                objective="Challenge approval with technical evidence",
                context=build_context(
                    self.memory, task.id, AgentRole.NEGATIVE_ADVOCATE
                ),
            )

        if os.environ.get("MACSE_PARALLEL", "1") != "0":
            with ThreadPoolExecutor(max_workers=2) as pool:
                positive_future = pool.submit(run_positive)
                negative_future = pool.submit(run_negative)
                report.positive = positive_future.result()
                report.negative = negative_future.result()
        else:
            report.positive = run_positive()
            report.negative = run_negative()
        self._require(report.positive, "arguments", "Positive Advocate")
        self.memory.save_artifact(
            task.id, "positive_argument", AgentRole.POSITIVE_ADVOCATE.value,
            report.positive.artifacts,
        )
        self._require(report.negative, "arguments", "Negative Advocate")
        self.memory.save_artifact(
            task.id, "negative_argument", AgentRole.NEGATIVE_ADVOCATE.value,
            report.negative.artifacts,
        )
        self._message(
            task, AgentRole.POSITIVE_ADVOCATE, AgentRole.JUDGE,
            "Arguments for approval", report.positive,
        )
        self._message(
            task, AgentRole.NEGATIVE_ADVOCATE, AgentRole.JUDGE,
            "Arguments against approval", report.negative,
        )
        task.assignee = AgentRole.JUDGE
        self.transition(task, TaskStatus.JUDGED, "Debate complete")

        # Judgment, with code-enforced guards
        report.judge = self.judge.run(
            task.id,
            objective="Decide based on the evidence",
            context=build_context(self.memory, task.id, AgentRole.JUDGE),
        )
        if report.judge.decision is None:
            raise WorkflowError("Judge did not return a decision")
        report.decision = self._apply_guards(task, report)
        self.memory.save_artifact(
            task.id, "decision", AgentRole.JUDGE.value,
            {
                **report.judge.artifacts,
                "decision": report.decision.value,
                "judge_decision": report.judge.decision.value,
                "attempt": task.attempts,
            },
        )

    def _prepare_pr(self, task: Task, report: RunReport) -> None:
        if self.repo is None:
            return
        report.branch = task.branch
        if self.repo.has_merge_conflicts():
            self.memory.log_event(
                actor=AgentRole.SYSTEM.value, event_type="merge_conflict",
                task_id=task.id, payload={"branch": task.branch},
            )
            self.transition(
                task, TaskStatus.NEEDS_HUMAN_REVIEW,
                "Merge conflicts with base branch",
            )
            return
        body = self._pr_body(task, report)
        report.pull_request = self.repo.prepare_pull_request(
            title=task.title, body=body, push=self.push
        )
        self.memory.save_artifact(
            task.id, "pull_request", AgentRole.SYSTEM.value,
            report.pull_request.to_dict(),
        )
        self.memory.log_event(
            actor=AgentRole.SYSTEM.value, event_type="pr_prepared",
            task_id=task.id,
            payload={"branch": task.branch,
                     "pushed": report.pull_request.pushed,
                     "url": report.pull_request.url},
        )
        self.transition(
            task, TaskStatus.PR_PREPARED,
            "Approved; PR prepared for human merge",
        )

    def _pr_body(self, task: Task, report: RunReport) -> str:
        lines = [
            f"## {task.title}",
            "",
            task.description,
            "",
            "### Agent workflow",
            f"- Attempts: {task.attempts}",
        ]
        if report.review:
            lines.append(f"- Code review: {report.review.summary}")
            for issue in report.review.issues:
                lines.append(
                    f"  - [{issue.severity.value}] {issue.title}"
                )
        if report.test_report:
            tr = report.test_report
            lines.append(
                f"- Tests: {'PASSED' if tr.passed else 'FAILED'} "
                f"({tr.tests_run} run, {tr.failures} failures, "
                f"{tr.errors} errors)"
            )
        if report.positive:
            lines.append(f"- Positive Advocate: {report.positive.summary}")
        if report.negative:
            lines.append(f"- Negative Advocate: {report.negative.summary}")
        if report.judge:
            lines.append(f"- Judge: {report.judge.summary}")
            reasoning = report.judge.artifacts.get("reasoning", "")
            if reasoning:
                lines.append(f"  - Reasoning: {reasoning}")
        if self.repo is not None:
            lines += ["", "### Changes", "```",
                      self.repo.diff_stat() or "(no diff)", "```",
                      "", "### Commits"]
            lines += [f"- {c}" for c in self.repo.commit_log()]
        lines += [
            "",
            "---",
            "Prepared by MACSE. **Human approval required to merge.**",
        ]
        return "\n".join(lines)

    def _apply_guards(self, task: Task, report: RunReport) -> Decision:
        """The Judge cannot approve failing tests or critical issues."""
        decision = report.judge.decision
        if decision is not Decision.APPROVED:
            return decision
        reasons = []
        if report.test_report and not report.test_report.passed:
            reasons.append("mandatory tests failed")
        critical = [
            i for i in (report.review.issues if report.review else [])
            if i.severity is Severity.CRITICAL
        ]
        if critical:
            reasons.append(f"{len(critical)} critical review issue(s)")
        if not reasons:
            return decision
        self.memory.log_event(
            actor=AgentRole.SYSTEM.value, event_type="judge_overridden",
            task_id=task.id,
            payload={"from": "approved", "to": "needs_revision",
                     "reasons": reasons},
        )
        return Decision.NEEDS_REVISION

    @staticmethod
    def _feedback(report: RunReport) -> str:
        parts = []
        if report.judge:
            fixes = report.judge.artifacts.get("required_fixes", [])
            if fixes:
                parts.append("Judge required fixes:\n" + json.dumps(fixes, indent=2))
            reasoning = report.judge.artifacts.get("reasoning", "")
            if reasoning:
                parts.append(f"Judge reasoning: {reasoning}")
        if report.review and report.review.issues:
            parts.append(
                "Review issues:\n"
                + json.dumps(
                    [i.to_dict() for i in report.review.issues], indent=2
                )
            )
        if report.test_report and not report.test_report.passed:
            parts.append(
                "Failing test output:\n" + report.test_report.output[-4000:]
            )
        return "\n\n".join(parts) or "Revise the implementation."
