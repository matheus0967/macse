"""Phase 3 tests: testing, debate, judge, correction loop."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from macse.domain import AgentRole, Decision, TaskStatus
from macse.llm import LLMResponse, MockLLM
from macse.memory import Memory
from macse.orchestrator import Orchestrator
from macse.security import SecurityError
from macse.testing import run_tests


class ScriptedLLM:
    model = "scripted"

    def __init__(self, overrides=None, judge_decisions=None):
        self.overrides = overrides or {}
        self.judge_decisions = list(judge_decisions or [])
        self.calls = []

    def complete(self, system_prompt, user_prompt):
        self.calls.append(system_prompt)
        if "Judge" in system_prompt and self.judge_decisions:
            decision = self.judge_decisions.pop(0)
            payload = {
                "summary": f"Judge says {decision}",
                "issues": [],
                "artifacts": {
                    "reasoning": "scripted",
                    "required_fixes": ["fix it"] if decision == "needs_revision" else [],
                },
                "decision": decision,
                "next_action": "continue",
            }
            return LLMResponse(content=json.dumps(payload), model=self.model)
        for marker, payload in self.overrides.items():
            if marker in system_prompt:
                return LLMResponse(content=json.dumps(payload), model=self.model)
        return MockLLM().complete(system_prompt, user_prompt)


FAILING_TEST = {
    "summary": "Wrote a failing test",
    "issues": [],
    "artifacts": {
        "files": [
            {
                "path": "tests/test_feature.py",
                "content": (
                    "import unittest\nfrom feature import feature\n\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_it(self):\n"
                    "        self.assertEqual(feature(), 'real implementation')\n"
                ),
            }
        ],
        "coverage_notes": "scripted failure",
    },
    "decision": None,
    "next_action": "debate",
}


class Phase3Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.memory = Memory(self.root / "test.db")
        self.workspace = self.root / "ws"

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_full_pipeline_approved_with_mock(self):
        report = Orchestrator(MockLLM(), self.memory, self.workspace).run(
            "Login", "Build a login feature"
        )
        self.assertEqual(report.error, "")
        self.assertEqual(report.decision, Decision.APPROVED)
        self.assertEqual(report.status, TaskStatus.JUDGED)
        self.assertEqual(report.attempts, 1)
        self.assertTrue(report.test_report.passed)
        self.assertEqual(report.test_report.tests_run, 1)
        self.assertIsNotNone(report.positive)
        self.assertIsNotNone(report.negative)
        events = [e["event_type"] for e in self.memory.events(report.task_id)]
        self.assertIn("tests_executed", events)
        self.assertIn("run_complete", events)

    def test_real_test_execution_pass_and_fail(self):
        (self.workspace / "src").mkdir(parents=True)
        (self.workspace / "tests").mkdir()
        (self.workspace / "src" / "calc.py").write_text(
            "def add(a, b):\n    return a + b\n"
        )
        (self.workspace / "tests" / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n"
        )
        report = run_tests(self.workspace)
        self.assertTrue(report.passed)
        self.assertEqual(report.tests_run, 1)

        (self.workspace / "tests" / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 99)\n"
        )
        report = run_tests(self.workspace)
        self.assertFalse(report.passed)
        self.assertEqual(report.failures, 1)

    def test_only_test_engineer_runs_tests(self):
        with self.assertRaises(SecurityError):
            run_tests(self.workspace, actor=AgentRole.DEVELOPER)

    def test_judge_cannot_approve_failing_tests(self):
        # Judge tries to approve despite failing tests, every attempt.
        llm = ScriptedLLM(
            overrides={"Test Engineer": FAILING_TEST},
            judge_decisions=["approved", "approved"],
        )
        report = Orchestrator(
            llm, self.memory, self.workspace, max_attempts=2
        ).run("T", "Build X")
        # Guard overrode approval -> correction loop -> cap -> human review
        self.assertEqual(report.decision, Decision.NEEDS_REVISION)
        self.assertEqual(report.status, TaskStatus.NEEDS_HUMAN_REVIEW)
        self.assertEqual(report.attempts, 2)
        events = [e["event_type"] for e in self.memory.events(report.task_id)]
        self.assertIn("judge_overridden", events)

    def test_correction_loop_recovers(self):
        llm = ScriptedLLM(judge_decisions=["needs_revision", "approved"])
        report = Orchestrator(
            llm, self.memory, self.workspace, max_attempts=3
        ).run("T", "Build X")
        self.assertEqual(report.decision, Decision.APPROVED)
        self.assertEqual(report.attempts, 2)
        developer_calls = sum(
            1 for p in llm.calls if "Developer Agent" in p
        )
        self.assertEqual(developer_calls, 2)

    def test_rejected_stops_pipeline(self):
        llm = ScriptedLLM(judge_decisions=["rejected"])
        report = Orchestrator(llm, self.memory, self.workspace).run("T", "Build X")
        self.assertEqual(report.decision, Decision.REJECTED)
        self.assertEqual(report.status, TaskStatus.STOPPED)
        self.assertEqual(report.attempts, 1)


if __name__ == "__main__":
    unittest.main()
