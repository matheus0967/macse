"""Phase 5 tests: dashboard API over real HTTP."""

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from macse.dashboard import start_in_thread
from macse.llm import MockLLM
from macse.memory import Memory
from macse.orchestrator import Orchestrator


class Phase5Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = str(self.root / "test.db")
        self.workspace = str(self.root / "ws")
        self.server, self.port = start_in_thread(self.db, self.workspace)
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.server.shutdown()
        self.tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, r.read().decode("utf-8")

    def get_json(self, path):
        status, body = self.get(path)
        return status, json.loads(body)

    def test_page_and_agents(self):
        status, page = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("MACSE", page)
        self.assertIn("Run pipeline", page)

        status, agents = self.get_json("/api/agents")
        self.assertEqual(status, 200)
        self.assertEqual(len(agents), 8)
        roles = {a["role"] for a in agents}
        self.assertIn("judge", roles)
        self.assertIn("negative_advocate", roles)

    def test_task_detail_after_real_run(self):
        memory = Memory(self.db)
        report = Orchestrator(
            MockLLM(), memory, self.workspace, git_enabled=True
        ).run("Login", "Build a login feature")
        memory.close()

        status, tasks = self.get_json("/api/tasks")
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["status"], "pr_prepared")

        status, detail = self.get_json(f"/api/tasks/{report.task_id}")
        self.assertEqual(status, 200)
        artifacts = detail["artifacts"]
        self.assertEqual(artifacts["decision"]["decision"], "approved")
        self.assertTrue(artifacts["test_report"]["passed"])
        self.assertIn("positive_argument", artifacts)
        self.assertIn("negative_argument", artifacts)
        self.assertIn("pull_request", artifacts)
        self.assertGreater(len(detail["events"]), 20)
        self.assertGreater(len(detail["messages"]), 5)

    def test_run_endpoint(self):
        request = urllib.request.Request(
            self.base + "/api/run",
            data=json.dumps({"request": "Build a calculator"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as r:
            payload = json.loads(r.read().decode())
        self.assertEqual(payload["status"], "pr_prepared")
        self.assertEqual(payload["decision"], "approved")
        self.assertTrue(payload["branch"].startswith("feature/"))

    def test_unknown_task_404(self):
        try:
            self.get("/api/tasks/does-not-exist")
            self.fail("expected 404")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 404)


if __name__ == "__main__":
    unittest.main()
