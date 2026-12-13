"""Phase 2 tests: core agents + orchestrator state machine."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from macse.domain import AgentRole, Task, TaskStatus
from macse.llm import LLMResponse, MockLLM
from macse.memory import Memory
from macse.orchestrator import Orchestrator, WorkflowError
from macse.security import SecurityError
from macse.workspace import write_files


class ScriptedLLM:
    """Returns a different canned payload per agent role."""

    model = "scripted"

    def __init__(self, overrides: dict | None = None) -> None:
        self.overrides = overrides or {}
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.prompts.append((system_prompt, user_prompt))
        for marker, payload in self.overrides.items():
            if marker in system_prompt:
                return LLMResponse(content=json.dumps(payload), model=self.model)
        return MockLLM().complete(system_prompt, user_prompt)


class Phase2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.memory = Memory(self.root / "test.db")
        self.workspace = self.root / "ws"

    def tearDown(self) -> None:
        self.memory.close()
        self.tmp.cleanup()

    def test_full_pipeline_with_mock(self) -> None:
        report = Orchestrator(MockLLM(), self.memory, self.workspace).run(
            "Login", "Build a login feature with hashed passwords"
        )
        self.assertEqual(report.error, "")
        self.assertEqual(report.status, TaskStatus.JUDGED)
        self.assertEqual(report.files_written, ["src/feature.py"])
        self.assertTrue((self.workspace / "src/feature.py").exists())
        self.assertIsNotNone(report.plan)
        self.assertIsNotNone(report.review)
        # Structured messages flowed PM -> Architect -> Developer -> Reviewer
        senders = [
            m["sender"] for m in self.memory.messages_for_task(report.task_id)
        ]
        self.assertEqual(
            senders,
            ["project_manager", "software_architect", "developer",
             "code_reviewer", "test_engineer", "positive_advocate",
             "negative_advocate"],
        )
        # Status transitions were recorded in order
        transitions = [
            e["payload"]["to"]
            for e in self.memory.events(report.task_id)
            if e["event_type"] == "status_changed"
        ]
        self.assertEqual(
            transitions,
            ["planned", "designed", "in_development", "in_review",
             "testing", "debating", "judged"],
        )

    def test_reviewer_context_contains_real_file_content(self) -> None:
        llm = ScriptedLLM()
        Orchestrator(llm, self.memory, self.workspace).run("T", "Build X")
        reviewer_prompt = next(
            user for system, user in llm.prompts if "Code Reviewer" in system
        )
        self.assertIn("src/feature.py", reviewer_prompt)
        self.assertIn("def feature", reviewer_prompt)
        # Least context: PM never saw file contents
        pm_prompt = next(
            user for system, user in llm.prompts if "Project Manager" in system
        )
        self.assertNotIn("def feature", pm_prompt)

    def test_blocking_review_issues_are_reported(self) -> None:
        llm = ScriptedLLM(
            overrides={
                "Code Reviewer": {
                    "summary": "Critical flaw found",
                    "issues": [
                        {
                            "title": "Plaintext passwords",
                            "severity": "critical",
                            "justification": "Passwords stored unhashed",
                            "recommended_fix": "Use a password hash",
                            "file": "src/feature.py",
                        }
                    ],
                    "artifacts": {"verdict": "request_changes"},
                    "decision": None,
                    "next_action": "fix",
                }
            }
        )
        report = Orchestrator(llm, self.memory, self.workspace).run("T", "Build X")
        self.assertEqual(len(report.blocking_issues), 1)
        self.assertEqual(report.blocking_issues[0].severity.value, "critical")

    def test_developer_path_traversal_fails_safely(self) -> None:
        llm = ScriptedLLM(
            overrides={
                "Developer Agent": {
                    "summary": "Trying to escape",
                    "issues": [],
                    "artifacts": {
                        "files": [
                            {"path": "../evil.py", "content": "bad"}
                        ],
                        "commit_message": "feat: evil",
                    },
                    "decision": None,
                    "next_action": "review",
                }
            }
        )
        report = Orchestrator(llm, self.memory, self.workspace).run("T", "Build X")
        self.assertEqual(report.status, TaskStatus.NEEDS_HUMAN_REVIEW)
        self.assertIn("escapes workspace", report.error)
        self.assertFalse((self.root / "evil.py").exists())

    def test_missing_artifact_fails_safely(self) -> None:
        llm = ScriptedLLM(
            overrides={
                "Project Manager": {
                    "summary": "No plan",
                    "issues": [],
                    "artifacts": {},
                    "decision": None,
                    "next_action": "continue",
                }
            }
        )
        report = Orchestrator(llm, self.memory, self.workspace).run("T", "Build X")
        self.assertEqual(report.status, TaskStatus.NEEDS_HUMAN_REVIEW)
        self.assertIn("subtasks", report.error)

    def test_illegal_transition_rejected(self) -> None:
        orchestrator = Orchestrator(MockLLM(), self.memory, self.workspace)
        task = Task(title="T", description="D")
        self.memory.save_task(task)
        with self.assertRaises(WorkflowError):
            orchestrator.transition(task, TaskStatus.IN_REVIEW, "skip everything")

    def test_only_developer_can_write_files(self) -> None:
        with self.assertRaises(SecurityError):
            write_files(
                self.workspace,
                [{"path": "x.py", "content": "x"}],
                actor=AgentRole.JUDGE,
            )


if __name__ == "__main__":
    unittest.main()
