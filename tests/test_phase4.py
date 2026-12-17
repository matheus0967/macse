"""Phase 4 tests: Git branches, commits, conflicts, PR preparation."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from macse.domain import AgentRole, Decision, TaskStatus
from macse.git_tools import GitRepo, slugify
from macse.llm import MockLLM
from macse.memory import Memory
from macse.orchestrator import Orchestrator
from macse.security import SecurityError, check_command


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


class Phase4Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.memory = Memory(self.root / "test.db")
        self.workspace = self.root / "ws"

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_slugify(self):
        self.assertEqual(slugify("Build a Login Feature!"), "build-a-login-feature")
        self.assertEqual(slugify("!!!"), "task")

    def test_push_rules(self):
        check_command(["git", "push", "-u", "origin", "feature/login-abc"])
        with self.assertRaises(SecurityError):
            check_command(["git", "push", "--force", "origin", "feature/x"])
        with self.assertRaises(SecurityError):
            check_command(["git", "push", "origin", "main"])
        with self.assertRaises(SecurityError):
            check_command(["git", "push", "origin", "HEAD:main"])

    def test_command_guard_cannot_be_bypassed(self):
        # Legitimate commands stay allowed, including git global options
        # before the subcommand and versioned/Windows Python names.
        check_command(["git", "-C", "/tmp/repo", "status"])
        check_command(["git", "--no-pager", "log", "--oneline"])
        check_command(["git", "push", "-u", "origin", "feature/main-fix"])
        check_command(["git", "push", "origin", "HEAD:refs/heads/feature/x"])
        check_command(["python3.12", "-m", "unittest"])
        check_command(["python.exe", "-m", "unittest"])

        blocked = [
            # Global options must not hide the real subcommand.
            ["git", "-C", "/tmp/repo", "push", "--force", "origin", "main"],
            ["git", "-c", "x=y", "reset", "--hard"],
            ["git", "--git-dir=/tmp/repo/.git", "clean", "-fdx"],
            # Force spelled other ways: lease value, combined -uf, and
            # the "+" refspec prefix.
            ["git", "push", "--force-with-lease=feature/x",
             "origin", "feature/x"],
            ["git", "push", "-uf", "origin", "feature/x"],
            ["git", "push", "origin", "+HEAD:feature/x"],
            # Protected destination written in full, deleted, or swept
            # up by --all/--mirror.
            ["git", "push", "origin", "HEAD:refs/heads/main"],
            ["git", "push", "origin", ":master"],
            ["git", "push", "--all", "origin"],
            ["git", "push", "--mirror", "origin"],
            # Only real Python names are the allowed interpreter.
            ["python-evil", "-c", "print(1)"],
            ["pythonfoo"],
        ]
        for argv in blocked:
            with self.subTest(argv=argv):
                with self.assertRaises(SecurityError):
                    check_command(argv)

    def test_agents_cannot_commit_on_main(self):
        repo = GitRepo(self.workspace)
        repo.init()
        self.assertEqual(repo.current_branch(), "main")
        (self.workspace / "x.py").write_text("x = 1\n")
        with self.assertRaises(SecurityError):
            repo.commit_files(
                ["x.py"], "feat: x", actor=AgentRole.DEVELOPER, task_id="t1"
            )

    def test_full_pipeline_with_git(self):
        report = Orchestrator(
            MockLLM(), self.memory, self.workspace, git_enabled=True
        ).run("Login feature", "Build a login feature with hashed passwords")
        self.assertEqual(report.error, "")
        self.assertEqual(report.decision, Decision.APPROVED)
        self.assertEqual(report.status, TaskStatus.PR_PREPARED)
        self.assertTrue(report.branch.startswith("feature/login-feature-"))
        self.assertEqual(len(report.commits), 2)  # developer + test engineer

        # main is untouched: no feature file there
        main_files = git(self.workspace, "ls-tree", "-r", "--name-only", "main")
        self.assertNotIn("src/feature.py", main_files)

        # Commits are agent-attributed with trailers
        log = git(self.workspace, "log", "--format=%an <%ae>%n%b%x00",
                  f"main..{report.branch}")
        self.assertIn("MACSE Developer <developer@macse.local>", log)
        self.assertIn("MACSE Test Engineer <tester@macse.local>", log)
        self.assertIn("Agent: developer", log)
        self.assertIn(f"Task: {report.task_id}", log)

        # PR prepared but not pushed (safe default), human merge gate stated
        self.assertIsNotNone(report.pull_request)
        self.assertFalse(report.pull_request.pushed)
        self.assertEqual(report.pull_request.base, "main")
        self.assertIn("Human approval required", report.pull_request.body)
        self.assertIn("Tests: PASSED", report.pull_request.body)

        events = [e["event_type"] for e in self.memory.events(report.task_id)]
        for expected in ("branch_created", "commit_created", "pr_prepared"):
            self.assertIn(expected, events)

    def test_merge_conflict_detection(self):
        repo = GitRepo(self.workspace)
        repo.init()
        branch = repo.create_task_branch("conflict demo", "abcd1234")
        (self.workspace / "README.md").write_text("branch version\n")
        repo.commit_files(["README.md"], "docs: branch edit",
                          actor=AgentRole.DEVELOPER, task_id="t1")
        git(self.workspace, "checkout", "main")
        (self.workspace / "README.md").write_text("main version\n")
        git(self.workspace, "-c", "user.name=Human", "-c",
            "user.email=human@example.com", "commit", "-am", "docs: main edit")
        git(self.workspace, "checkout", branch)
        self.assertTrue(repo.has_merge_conflicts())

    def test_clean_branch_has_no_conflicts(self):
        repo = GitRepo(self.workspace)
        repo.init()
        repo.create_task_branch("clean demo", "abcd1234")
        (self.workspace / "new.py").write_text("x = 1\n")
        repo.commit_files(["new.py"], "feat: new",
                          actor=AgentRole.DEVELOPER, task_id="t1")
        self.assertFalse(repo.has_merge_conflicts())
        self.assertEqual(repo.changed_files(), ["new.py"])


if __name__ == "__main__":
    unittest.main()
