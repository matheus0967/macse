"""Real test execution for the Test Engineer.

Generated tests run in a subprocess with a timeout, no shell, and a
stripped environment (no API keys or credentials leak into test code).
This is process isolation, not a security sandbox — Docker isolation for
untrusted code is the Phase 4/6 hardening step.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .domain import AgentRole
from .security import check_command, check_permission

MAX_OUTPUT_CHARS = 20_000


@dataclass
class TestReport:
    passed: bool
    tests_run: int
    failures: int
    errors: int
    output: str
    timed_out: bool = False

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "tests_run": self.tests_run,
            "failures": self.failures,
            "errors": self.errors,
            "output": self.output,
            "timed_out": self.timed_out,
        }


def run_tests(
    workspace: str | Path,
    actor: AgentRole = AgentRole.TEST_ENGINEER,
    timeout_seconds: int = 60,
) -> TestReport:
    check_permission(actor, "run_tests")
    root = Path(workspace).resolve()
    tests_dir = root / "tests"
    if not tests_dir.is_dir() or not any(tests_dir.glob("test_*.py")):
        return TestReport(
            passed=False, tests_run=0, failures=0, errors=1,
            output="No test files found in workspace/tests",
        )

    argv = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    check_command(argv)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        proc = subprocess.run(
            argv, cwd=root, env=env, shell=False,
            capture_output=True, text=True, timeout=timeout_seconds,
        )
        output = (proc.stdout + proc.stderr)[-MAX_OUTPUT_CHARS:]
        returncode = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        output = ((exc.stdout or b"").decode(errors="replace")
                  + (exc.stderr or b"").decode(errors="replace"))
        output = (output + f"\nTimed out after {timeout_seconds}s")[
            -MAX_OUTPUT_CHARS:
        ]
        returncode = -1
        timed_out = True

    ran = re.search(r"Ran (\d+) test", output)
    tests_run = int(ran.group(1)) if ran else 0
    failures = errors = 0
    summary = re.search(r"FAILED \(([^)]*)\)", output)
    if summary:
        f = re.search(r"failures=(\d+)", summary.group(1))
        e = re.search(r"errors=(\d+)", summary.group(1))
        failures = int(f.group(1)) if f else 0
        errors = int(e.group(1)) if e else 0
    passed = returncode == 0 and tests_run > 0 and not timed_out
    return TestReport(
        passed=passed, tests_run=tests_run, failures=failures,
        errors=errors, output=output, timed_out=timed_out,
    )
