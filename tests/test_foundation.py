"""Phase 1 foundation tests. Run: PYTHONPATH=src python -m unittest discover -s tests -v"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from macse.agents.base import AgentOutputError, BaseAgent
from macse.domain import AgentMessage, AgentRole, Decision, Task, TaskStatus
from macse.llm import LLMResponse, MockLLM
from macse.memory import Memory
from macse.security import (
    SecurityError,
    check_command,
    check_permission,
    resolve_inside_workspace,
)


class StubAgent(BaseAgent):
    role = AgentRole.JUDGE
    name = "Judge (test)"
    system_prompt = "You are the Judge."


class FixedLLM:
    model = "fixed"

    def __init__(self, content: str) -> None:
        self.content = content

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(content=self.content, model=self.model)


class FoundationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self.tmp.name) / "test.db")

    def tearDown(self) -> None:
        self.memory.close()
        self.tmp.cleanup()

    def test_task_and_message_round_trip(self) -> None:
        task = Task(title="Login", description="Hashed passwords")
        self.memory.save_task(task)
        msg = AgentMessage(
            task_id=task.id,
            sender=AgentRole.PROJECT_MANAGER,
            receiver=AgentRole.DEVELOPER,
            objective="Implement login",
            related_files=["src/auth.py"],
        )
        self.memory.save_message(msg)
        stored = self.memory.get_task(task.id)
        self.assertEqual(stored["status"], TaskStatus.REQUESTED.value)
        messages = self.memory.messages_for_task(task.id)
        self.assertEqual(messages[0]["related_files"], ["src/auth.py"])
        event_types = [e["event_type"] for e in self.memory.events(task.id)]
        self.assertIn("message_sent", event_types)

    def test_mock_agent_run_is_logged(self) -> None:
        task = Task(title="T", description="D")
        self.memory.save_task(task)
        result = StubAgent(MockLLM(), self.memory).run(task.id, "Decide")
        self.assertIn("[mock]", result.summary)
        types = [e["event_type"] for e in self.memory.events(task.id)]
        self.assertEqual(types, ["agent_started", "agent_finished"])

    def test_invalid_llm_output_is_rejected_and_logged(self) -> None:
        task = Task(title="T", description="D")
        self.memory.save_task(task)
        agent = StubAgent(FixedLLM("not json at all"), self.memory)
        with self.assertRaises(AgentOutputError):
            agent.run(task.id, "Decide")
        types = [e["event_type"] for e in self.memory.events(task.id)]
        self.assertIn("agent_output_invalid", types)

    def test_judge_decision_parsing(self) -> None:
        payload = json.dumps(
            {
                "summary": "Evidence supports approval",
                "issues": [
                    {
                        "title": "Minor naming",
                        "severity": "low",
                        "justification": "Style only",
                        "recommended_fix": "Rename variable",
                        "file": "src/auth.py",
                    }
                ],
                "artifacts": {},
                "decision": "approved",
                "next_action": "prepare_pr",
            }
        )
        task = Task(title="T", description="D")
        self.memory.save_task(task)
        result = StubAgent(FixedLLM(payload), self.memory).run(task.id, "Decide")
        self.assertEqual(result.decision, Decision.APPROVED)
        self.assertEqual(result.issues[0].severity.value, "low")

    def test_unknown_decision_is_rejected(self) -> None:
        payload = json.dumps({"summary": "x", "decision": "maybe"})
        task = Task(title="T", description="D")
        self.memory.save_task(task)
        with self.assertRaises(AgentOutputError):
            StubAgent(FixedLLM(payload), self.memory).run(task.id, "Decide")

    def test_least_privilege_permissions(self) -> None:
        check_permission(AgentRole.DEVELOPER, "write_code")
        with self.assertRaises(SecurityError):
            check_permission(AgentRole.JUDGE, "write_code")
        with self.assertRaises(SecurityError):
            check_permission(AgentRole.POSITIVE_ADVOCATE, "run_tests")

    def test_workspace_traversal_blocked(self) -> None:
        root = Path(self.tmp.name)
        inside = resolve_inside_workspace(root, "src/auth.py")
        self.assertTrue(str(inside).startswith(str(root.resolve())))
        with self.assertRaises(SecurityError):
            resolve_inside_workspace(root, "../escape.py")

    def test_command_allowlist(self) -> None:
        check_command(["pytest", "-q"])
        check_command(["git", "status"])
        with self.assertRaises(SecurityError):
            check_command(["rm", "-rf", "/"])
        with self.assertRaises(SecurityError):
            check_command(["git", "push", "--force"])


if __name__ == "__main__":
    unittest.main()
