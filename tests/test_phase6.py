"""Phase 6 tests: parallelism, retries, repair, metrics, evaluation."""

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from macse.agents.base import BaseAgent
from macse.context import MAX_TOTAL_CHARS, build_context, estimate_tokens
from macse.domain import AgentRole, Decision, Task
from macse.evaluation import run_evaluation
from macse.llm import LLMError, LLMResponse, MockLLM
from macse.memory import Memory
from macse.metrics import collect_metrics
from macse.orchestrator import Orchestrator


class StubAgent(BaseAgent):
    role = AgentRole.JUDGE
    name = "Judge (test)"
    system_prompt = "You are the Judge."


class FlakyLLM:
    model = "flaky"

    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    def complete(self, system_prompt, user_prompt):
        self.calls += 1
        if self.calls <= self.failures:
            raise LLMError("transient provider error")
        return MockLLM().complete(system_prompt, user_prompt)


class InvalidThenValidLLM:
    model = "repair"

    def __init__(self):
        self.calls = 0

    def complete(self, system_prompt, user_prompt):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(content="Sure! Here is my answer...",
                               model=self.model)
        return MockLLM().complete(system_prompt, user_prompt)


class SlowAdvocateLLM:
    """Advocates sleep; records which threads they ran on."""

    model = "slow"

    def __init__(self):
        self.threads = {}
        self.intervals = {}

    def complete(self, system_prompt, user_prompt):
        if system_prompt.startswith("You are the Positive Advocate") or \
                system_prompt.startswith("You are the Negative Advocate"):
            role = "positive" if "Positive" in system_prompt else "negative"
            self.threads[role] = threading.current_thread().name
            start = time.monotonic()
            time.sleep(0.3)
            self.intervals[role] = (start, time.monotonic())
        return MockLLM().complete(system_prompt, user_prompt)


class Phase6Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.memory = Memory(self.root / "test.db")
        self.workspace = self.root / "ws"

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_transient_llm_failure_is_retried(self):
        task = Task(title="T", description="D")
        self.memory.save_task(task)
        agent = StubAgent(FlakyLLM(failures=2), self.memory, retry_delay=0.01)
        result = agent.run(task.id, "Decide")
        self.assertIn("[mock]", result.summary)
        retries = [e for e in self.memory.events(task.id)
                   if e["event_type"] == "llm_retry"]
        self.assertEqual(len(retries), 2)

    def test_invalid_output_gets_one_repair_attempt(self):
        task = Task(title="T", description="D")
        self.memory.save_task(task)
        llm = InvalidThenValidLLM()
        result = StubAgent(llm, self.memory).run(task.id, "Decide")
        self.assertEqual(llm.calls, 2)
        self.assertIsNotNone(result)
        events = [e["event_type"] for e in self.memory.events(task.id)]
        self.assertIn("agent_output_repair", events)

    def test_advocates_run_in_parallel(self):
        llm = SlowAdvocateLLM()
        report = Orchestrator(llm, self.memory, self.workspace).run(
            "T", "Build X"
        )
        self.assertEqual(report.decision, Decision.APPROVED)
        # The advocates' execution intervals must overlap (parallel),
        # on different threads.
        self.assertNotEqual(llm.threads["positive"], llm.threads["negative"])
        p_start, p_end = llm.intervals["positive"]
        n_start, n_end = llm.intervals["negative"]
        self.assertLess(max(p_start, n_start), min(p_end, n_end))

    def test_metrics_after_run(self):
        Orchestrator(MockLLM(), self.memory, self.workspace,
                     git_enabled=True).run("T", "Build X")
        metrics = collect_metrics(self.memory)
        self.assertEqual(metrics["tasks"], 1)
        self.assertEqual(metrics["decisions"], {"approved": 1})
        self.assertEqual(metrics["approval_rate"], 1.0)
        self.assertEqual(metrics["test_pass_rate"], 1.0)
        self.assertEqual(metrics["judge_overrides"], 0)
        self.assertEqual(len(metrics["per_agent"]), 8)
        self.assertEqual(metrics["per_agent"]["judge"]["calls"], 1)

    def test_evaluation_scenarios_all_pass(self):
        results = run_evaluation()
        self.assertEqual(len(results), 5)
        for result in results:
            self.assertTrue(result.passed, f"{result.name}: {result.detail}")

    def test_context_budget_and_token_estimate(self):
        task = Task(title="T", description="x" * 100_000)
        self.memory.save_task(task)
        context = build_context(self.memory, task.id, AgentRole.DEVELOPER)
        self.assertLessEqual(len(context), MAX_TOTAL_CHARS + 100)
        self.assertIn("truncated", context)
        self.assertEqual(estimate_tokens("abcd" * 100), 100)


if __name__ == "__main__":
    unittest.main()
