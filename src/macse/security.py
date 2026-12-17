"""Security primitives: workspace sandbox and per-agent permissions.

Agents never get unrestricted access. File access is confined to a
per-task workspace, and each role declares exactly which tools it may use.
"""

from __future__ import annotations

import re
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

# python, python3 and python3.12 are the same tool; python-evil is not.
_PYTHON_NAME = re.compile(r"python(\d+(\.\d+)?)?")

# git options that may appear before the subcommand and take a separate
# value, e.g. `git -C <path> status`. Skipping them is what stops
# `git -C <path> push --force` from hiding the real subcommand.
_GIT_GLOBAL_VALUE_OPTIONS = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace",
    "--super-prefix", "--attr-source",
})
_PROTECTED_BRANCHES = frozenset({"main", "master"})


def _program_name(argv0: str) -> str:
    name = Path(argv0).name.lower()
    if name.endswith(".exe"):  # Windows: python.exe, git.exe, ...
        name = name[:-4]
    if _PYTHON_NAME.fullmatch(name):
        return "python"
    return name


def _git_subcommand(args: list[str]) -> tuple[str, list[str]]:
    """Return (subcommand, remaining args), skipping git global options."""
    index = 0
    while index < len(args):
        arg = args[index]
        if not arg.startswith("-"):
            return arg, args[index + 1:]
        if arg in _GIT_GLOBAL_VALUE_OPTIONS:
            index += 2  # option plus its value
        else:
            # Flag (--no-pager), attached value (--git-dir=<path>,
            # -C<path>, -c<name>=<value>), or an option git itself will
            # reject; either way it is not the subcommand.
            index += 1
    return "", []


def _check_git_push(args: list[str]) -> None:
    """Only feature-branch pushes; never force, never main/master."""
    # Push options whose value is the next argument, so a value that
    # happens to read "main" is not mistaken for a refspec.
    value_options = {"-o", "--push-option", "--repo", "--exec",
                     "--receive-pack"}
    positionals: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            positionals.extend(args[index + 1:])
            break
        if arg in value_options:
            index += 2
            continue
        if arg.startswith("-") and arg != "-":
            if (arg in {"--force", "--force-if-includes", "--all",
                        "--mirror"}
                    or arg.startswith("--force-with-lease")
                    or (not arg.startswith("--") and "f" in arg[1:])):
                # --all/--mirror would push main too; -f may hide inside
                # a combined short-option group such as -uf.
                raise SecurityError("Force push blocked")
            index += 1
            continue
        positionals.append(arg)
        index += 1

    # The first positional is the remote/repository; the rest are refspecs
    # of the form [+][<src>][:<dst>], where "+" means force and <dst> may
    # be written out in full as refs/heads/main.
    for refspec in positionals[1:]:
        if refspec.startswith("+"):
            raise SecurityError("Force push blocked")
        if refspec == ":":
            raise SecurityError("Pushing to main/master blocked")
        destination = refspec.rpartition(":")[2]
        if destination.startswith("refs/heads/"):
            destination = destination[len("refs/heads/"):]
        if destination in _PROTECTED_BRANCHES:
            raise SecurityError("Pushing to main/master blocked")


def check_command(argv: list[str]) -> None:
    if not argv:
        raise SecurityError("Empty command")
    program = _program_name(argv[0])
    if program not in ALLOWED_COMMANDS:
        raise SecurityError(f"Command not allowed: {program}")
    if program != "git":
        return
    subcommand, args = _git_subcommand(argv[1:])
    if subcommand in {"reset", "clean", "rebase"}:
        raise SecurityError(f"Destructive git command blocked: git {subcommand}")
    if subcommand == "push":
        _check_git_push(args)
