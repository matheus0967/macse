"""Git and GitHub integration (Phase 4).

Safety rules enforced in code:
- Agents never commit on main/master.
- Every commit is attributed to the agent that produced it, with
  MACSE trailers (Agent, Task) for traceability.
- Pushes are feature-branch only, never forced, never to main
  (see security.check_command).
- A Pull Request is prepared automatically; merging is always human.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .domain import AgentRole
from .security import SecurityError, check_command, check_permission

PROTECTED_BRANCHES = frozenset({"main", "master"})

AGENT_IDENTITIES: dict[AgentRole, tuple[str, str]] = {
    AgentRole.DEVELOPER: ("MACSE Developer", "developer@macse.local"),
    AgentRole.TEST_ENGINEER: ("MACSE Test Engineer", "tester@macse.local"),
    AgentRole.PROJECT_MANAGER: ("MACSE Project Manager", "pm@macse.local"),
}


class GitError(RuntimeError):
    pass


@dataclass
class PullRequest:
    branch: str
    base: str
    title: str
    body: str
    url: str = ""          # set when actually created on GitHub
    pushed: bool = False

    def to_dict(self) -> dict:
        return {
            "branch": self.branch, "base": self.base, "title": self.title,
            "body": self.body, "url": self.url, "pushed": self.pushed,
        }


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].strip("-") or "task")


class GitRepo:
    def __init__(self, workspace: str | Path) -> None:
        self.root = Path(workspace).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        argv = ["git", "-C", str(self.root), *args]
        # Validate the exact command that will run; check_command skips
        # git global options such as -C to find the real subcommand.
        check_command(argv)
        proc = subprocess.run(
            argv, shell=False, capture_output=True, text=True, timeout=120
        )
        if check and proc.returncode != 0:
            raise GitError(
                f"git {' '.join(args)} failed: {proc.stderr.strip()[:500]}"
            )
        return proc

    # -- repository state -----------------------------------------------------
    def is_repo(self) -> bool:
        return (self.root / ".git").exists()

    def init(self, base_branch: str = "main") -> None:
        if self.is_repo():
            return
        self._git("init", "-b", base_branch)
        (self.root / "README.md").write_text(
            "# MACSE workspace\n\nManaged by MACSE agents. "
            "Changes arrive via Pull Requests.\n",
            encoding="utf-8",
        )
        self._commit_all(
            "chore: initialize MACSE workspace",
            AgentRole.PROJECT_MANAGER, task_id="-",
        )

    def current_branch(self) -> str:
        return self._git("branch", "--show-current").stdout.strip()

    def base_branch(self) -> str:
        for name in ("main", "master"):
            proc = self._git("rev-parse", "--verify", "--quiet", name,
                             check=False)
            if proc.returncode == 0:
                return name
        return self.current_branch() or "main"

    def remote_url(self) -> str:
        proc = self._git("remote", "get-url", "origin", check=False)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    # -- branches and commits -------------------------------------------------
    def create_task_branch(self, title: str, task_id: str) -> str:
        branch = f"feature/{slugify(title)}-{task_id[:8]}"
        base = self.base_branch()
        self._git("checkout", base)
        self._git("checkout", "-b", branch)
        return branch

    def commit_files(
        self, files: list[str], message: str, actor: AgentRole, task_id: str
    ) -> str:
        """Commit exactly ``files`` as ``actor``. Returns the commit hash,
        or '' when there was nothing to commit."""
        check_permission(actor, "git_commit")
        branch = self.current_branch()
        if branch in PROTECTED_BRANCHES:
            raise SecurityError(
                f"Agents must never commit directly on {branch}"
            )
        if not files:
            return ""
        self._git("add", "--", *files)
        staged = self._git("diff", "--cached", "--name-only").stdout.strip()
        if not staged:
            return ""
        return self._commit_staged(message, actor, task_id)

    def _commit_all(self, message: str, actor: AgentRole, task_id: str) -> str:
        self._git("add", "-A")
        return self._commit_staged(message, actor, task_id)

    def _commit_staged(self, message: str, actor: AgentRole, task_id: str) -> str:
        name, email = AGENT_IDENTITIES.get(
            actor, (f"MACSE {actor.value}", f"{actor.value}@macse.local")
        )
        full_message = (
            f"{message}\n\nAgent: {actor.value}\nTask: {task_id}\n"
            "Generated-by: MACSE"
        )
        self._git(
            "-c", f"user.name={name}", "-c", f"user.email={email}",
            "commit", "-m", full_message,
        )
        return self._git("rev-parse", "HEAD").stdout.strip()

    # -- comparison and conflicts ---------------------------------------------
    def diff_stat(self, base: str | None = None) -> str:
        base = base or self.base_branch()
        return self._git("diff", "--stat", f"{base}...HEAD").stdout.strip()

    def changed_files(self, base: str | None = None) -> list[str]:
        base = base or self.base_branch()
        out = self._git("diff", "--name-only", f"{base}...HEAD").stdout
        return [line for line in out.splitlines() if line.strip()]

    def has_merge_conflicts(self, base: str | None = None) -> bool:
        """True when merging this branch into base would conflict."""
        base = base or self.base_branch()
        proc = self._git(
            "merge-tree", "--write-tree", base, "HEAD", check=False
        )
        # Exit 0 = clean merge, 1 = conflicts, other = error.
        if proc.returncode == 0:
            return False
        if proc.returncode == 1:
            return True
        raise GitError(f"merge-tree failed: {proc.stderr.strip()[:300]}")

    def commit_log(self, base: str | None = None) -> list[str]:
        base = base or self.base_branch()
        out = self._git(
            "log", "--format=%h %an <%ae> %s", f"{base}..HEAD"
        ).stdout
        return [line for line in out.splitlines() if line.strip()]

    # -- Pull Request ---------------------------------------------------------
    def prepare_pull_request(
        self, title: str, body: str, push: bool = False
    ) -> PullRequest:
        branch = self.current_branch()
        if branch in PROTECTED_BRANCHES:
            raise SecurityError("Cannot open a PR from a protected branch")
        base = self.base_branch()
        pr = PullRequest(branch=branch, base=base, title=title, body=body)

        if not push:
            return pr
        if not self.remote_url():
            raise GitError("push requested but no 'origin' remote configured")
        self._git("push", "-u", "origin", branch)
        pr.pushed = True

        gh = shutil.which("gh")
        if gh:
            proc = subprocess.run(
                [gh, "pr", "create", "--base", base, "--head", branch,
                 "--title", title, "--body", body],
                cwd=self.root, shell=False, capture_output=True,
                text=True, timeout=120,
            )
            if proc.returncode == 0:
                pr.url = proc.stdout.strip().splitlines()[-1]
            else:
                raise GitError(
                    f"gh pr create failed: {proc.stderr.strip()[:500]}"
                )
        else:
            pr.url = self._compare_url(base, branch)
        return pr

    def _compare_url(self, base: str, branch: str) -> str:
        remote = self.remote_url()
        match = re.search(r"github\.com[:/](.+?)(?:\.git)?$", remote)
        if not match:
            return ""
        return f"https://github.com/{match.group(1)}/compare/{base}...{branch}"
