"""Security primitives: workspace sandbox and per-agent permissions.

Agents never get unrestricted access. File access is confined to a
per-task workspace, and each role declares exactly which tools it may use.
"""

from __future__ import annotations

from pathlib import Path

from .domain import AgentRole


class SecurityError(RuntimeError):
    pass


# Least privilege per role. The Judge and Advocates are read-only by design:
# they evaluate evidence, they never modify code.
ROLE_PERMISSIONS: dict[AgentRole, frozenset[str]] = {
    AgentRole.PROJECT_MANAGER: frozenset({"read_context", "assign_task"}),
    AgentRole.SOFTWARE_ARCHITECT: frozenset({"read_context", "write_docs"}),
    AgentRole.DEVELOPER: frozenset(
        {"read_context", "write_code", "git_branch", "git_commit"}
    ),
    AgentRole.CODE_REVIEWER: frozenset({"read_context", "read_diff"}),
    AgentRole.TEST_ENGINEER: frozenset(
        {"read_context", "write_tests", "run_tests", "git_commit"}
    ),
    AgentRole.POSITIVE_ADVOCATE: frozenset({"read_context", "read_reports"}),
    AgentRole.NEGATIVE_ADVOCATE: frozenset({"read_context", "read_reports"}),
    AgentRole.JUDGE: frozenset({"read_context", "read_reports", "decide"}),
    AgentRole.HUMAN: frozenset({"*"}),
    AgentRole.SYSTEM: frozenset({"orchestrate"}),
}


def check_permission(role: AgentRole, tool: str) -> None:
    allowed = ROLE_PERMISSIONS.get(role, frozenset())
    if "*" not in allowed and tool not in allowed:
        raise SecurityError(f"Agent {role.value} is not allowed to use '{tool}'")


def resolve_inside_workspace(workspace: str | Path, relative: str) -> Path:
    """Resolve ``relative`` inside ``workspace`` or raise on traversal."""
    root = Path(workspace).resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise SecurityError(f"Path escapes workspace: {relative}")
    return target


# Commands the Test Engineer / Git layer may run (Phase 3-4). Anything else
# is rejected before execution; shell=True is never used.
ALLOWED_COMMANDS = frozenset({"pytest", "python", "git"})


def check_command(argv: list[str]) -> None:
    if not argv:
        raise SecurityError("Empty command")
    program = Path(argv[0]).name
    if program.startswith("python"):
        program = "python"  # python, python3, python3.12 are the same tool
    if program not in ALLOWED_COMMANDS:
        raise SecurityError(f"Command not allowed: {program}")
    if program == "git" and len(argv) > 1 and argv[1] in {
        "reset", "clean", "rebase",
    }:
        raise SecurityError(f"Destructive git command blocked: git {argv[1]}")
    if program == "git" and len(argv) > 1 and argv[1] == "push":
        # Only feature-branch pushes; never force, never main/master.
        args = argv[2:]
        if any(a in {"--force", "-f", "--force-with-lease"} for a in args):
            raise SecurityError("Force push blocked")
        if any(a in {"main", "master", "HEAD:main", "HEAD:master"}
               or a.endswith(":main") or a.endswith(":master") for a in args):
            raise SecurityError("Pushing to main/master blocked")
