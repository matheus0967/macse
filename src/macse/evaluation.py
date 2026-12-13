"""Evaluation harness: benchmark scenarios for the orchestration layer.

These scenarios use scripted providers to verify the *system* behaves
correctly under pressure: clean approval, failing tests, a Judge that
tries to approve bad code, correction recovery, and rejection. They
evaluate MACSE's guards and workflow, not a specific LLM's quality —
point the same scenarios at a real provider to evaluate the model.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .domain import Decision, TaskStatus
from .llm import LLMResponse, MockLLM
from .memory import Memory
from .orchestrator import Orchestrator


class _ScriptedLLM:
    model = "eval-scripted"

    def __init__(self, overrides=None, judge_decisions=None):
        self.overrides = overrides or {}
        self.judge_decisions = list(judge_decisions or [])

    def complete(self, system_prompt, user_prompt):
        if "Judge" in system_prompt and self.judge_decisions:
            decision = self.judge_decisions.pop(0)
            return LLMResponse(
                content=json.dumps({
                    "summary": f"Judge: {decision}",
                    "issues": [],
                    "artifacts": {"reasoning": "eval",
                                  "required_fixes": ["fix"]},
                    "decision": decision,
                    "next_action": "continue",
                }),
                model=self.model,
            )
        for marker, payload in self.overrides.items():
            if marker in system_prompt:
                return LLMResponse(
                    content=json.dumps(payload), model=self.model
                )
        return MockLLM().complete(system_prompt, user_prompt)


_FAILING_TEST = {
    "summary": "Failing test",
    "issues": [],
    "artifacts": {
        "files": [{
            "path": "tests/test_feature.py",
            "content": (
                "import unittest\nfrom feature import feature\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_it(self):\n"
                "        self.assertEqual(feature(), 'real')\n"
            ),
        }],
        "coverage_notes": "eval",
    },
    "decision": None,
    "next_action": "debate",
}


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    detail: str


def _run(llm, max_attempts: int = 3):
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    memory = Memory(root / "eval.db")
    try:
        report = Orchestrator(
            llm, memory, root / "ws", max_attempts=max_attempts,
            git_enabled=True,
        ).run("Eval task", "Build the eval feature")
        return report
    finally:
        memory.close()
        tmp.cleanup()


def run_evaluation() -> list[ScenarioResult]:
    scenarios = []

    report = _run(MockLLM())
    scenarios.append(ScenarioResult(
        "clean_approval",
        report.decision is Decision.APPROVED
        and report.status is TaskStatus.PR_PREPARED,
        f"decision={report.decision}, status={report.status.value}",
    ))

    report = _run(
        _ScriptedLLM(overrides={"Test Engineer": _FAILING_TEST},
                     judge_decisions=["approved", "approved"]),
        max_attempts=2,
    )
    scenarios.append(ScenarioResult(
        "judge_cannot_approve_failing_tests",
        report.decision is Decision.NEEDS_REVISION
        and report.status is TaskStatus.NEEDS_HUMAN_REVIEW,
        f"decision={report.decision}, status={report.status.value}, "
        f"attempts={report.attempts}",
    ))

    report = _run(_ScriptedLLM(
        judge_decisions=["needs_revision", "approved"]))
    scenarios.append(ScenarioResult(
        "correction_loop_recovers",
        report.decision is Decision.APPROVED and report.attempts == 2,
        f"decision={report.decision}, attempts={report.attempts}",
    ))

    report = _run(_ScriptedLLM(judge_decisions=["rejected"]))
    scenarios.append(ScenarioResult(
        "rejection_stops_pipeline",
        report.status is TaskStatus.STOPPED and report.attempts == 1,
        f"status={report.status.value}, attempts={report.attempts}",
    ))

    report = _run(
        _ScriptedLLM(judge_decisions=["needs_revision"] * 5),
        max_attempts=3,
    )
    scenarios.append(ScenarioResult(
        "loop_cap_escalates_to_human",
        report.status is TaskStatus.NEEDS_HUMAN_REVIEW
        and report.attempts == 3,
        f"status={report.status.value}, attempts={report.attempts}",
    ))

    return scenarios


def format_evaluation(results: list[ScenarioResult]) -> str:
    lines = []
    for result in results:
        mark = "PASS" if result.passed else "FAIL"
        lines.append(f"[{mark}] {result.name} — {result.detail}")
    passed = sum(1 for r in results if r.passed)
    lines.append(f"\n{passed}/{len(results)} scenarios passed")
    return "\n".join(lines)
