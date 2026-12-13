"""MACSE command-line interface.

Usage:
    python -m macse.cli demo                 # offline full pipeline (mock LLM)
    python -m macse.cli run "Build a login feature"
    python -m macse.cli history              # append-only event log
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .llm import provider_from_env
from .memory import Memory
from .orchestrator import Orchestrator, RunReport


def _print_report(report: RunReport, workspace: Path) -> None:
    print(f"Task {report.task_id[:8]}  status={report.status.value}")
    for label, result in [
        ("Project Manager", report.plan),
        ("Architect", report.design),
        ("Developer", report.implementation),
        ("Code Reviewer", report.review),
        ("Test Engineer", report.test_engineer),
        ("Positive Adv.", report.positive),
        ("Negative Adv.", report.negative),
        ("Judge", report.judge),
    ]:
        if result:
            print(f"  {label:<16} {result.summary}")
    if report.test_report:
        tr = report.test_report
        print(f"  Tests: {'PASSED' if tr.passed else 'FAILED'} "
              f"({tr.tests_run} run, {tr.failures} failures, {tr.errors} errors)")
    if report.decision:
        print(f"  Decision: {report.decision.value.upper()} "
              f"after {report.attempts} attempt(s)")
    if report.files_written:
        print(f"  Files written to {workspace}:")
        for path in report.files_written:
            print(f"    - {path}")
    if report.blocking_issues:
        print(f"  Blocking issues: {len(report.blocking_issues)}")
        for issue in report.blocking_issues:
            print(f"    [{issue.severity.value}] {issue.title}")
    if report.branch:
        print(f"  Branch: {report.branch} ({len(report.commits)} commit(s))")
    if report.pull_request:
        pr = report.pull_request
        print(f"  Pull Request prepared: {pr.branch} -> {pr.base}"
              + (f"  {pr.url}" if pr.url else "  (not pushed; use --push)"))
        print("  Human approval required to merge.")
    if report.error:
        print(f"  ERROR: {report.error}")
    print("Run `python -m macse.cli history` to see the full audit trail.")


def cmd_run(memory: Memory, request: str, workspace: Path,
            git_enabled: bool = False, push: bool = False) -> int:
    orchestrator = Orchestrator(provider_from_env(), memory, workspace,
                                git_enabled=git_enabled, push=push)
    report = orchestrator.run(title=request[:80], request=request)
    _print_report(report, workspace)
    return 1 if report.error else 0


def cmd_history(memory: Memory) -> int:
    events = memory.events()
    if not events:
        print("No events yet. Run the demo first.")
        return 0
    for event in events:
        task = (event["task_id"] or "-")[:8]
        print(
            f"#{event['id']:<3} [{task}] {event['actor']:<20} "
            f"{event['event_type']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="macse")
    parser.add_argument("command", choices=["demo", "run", "history", "dashboard", "metrics", "evaluate"])
    parser.add_argument("request", nargs="?", default="")
    parser.add_argument(
        "--db", default=os.environ.get("MACSE_DB_PATH", "macse.db")
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--git", action="store_true",
                        help="enable Git branch/commit/PR workflow")
    parser.add_argument("--push", action="store_true",
                        help="push branch and create the GitHub PR (needs --git)")
    parser.add_argument(
        "--workspace",
        default=os.environ.get("MACSE_WORKSPACE", "macse-workspace"),
    )
    args = parser.parse_args(argv)
    if args.command == "dashboard":
        from .dashboard import serve
        serve(db_path=args.db, workspace=args.workspace, port=args.port)
        return 0
    memory = Memory(args.db)
    try:
        if args.command == "metrics":
            from .metrics import collect_metrics, format_metrics
            print(format_metrics(collect_metrics(memory)))
            return 0
        if args.command == "evaluate":
            from .evaluation import format_evaluation, run_evaluation
            results = run_evaluation()
            print(format_evaluation(results))
            return 0 if all(r.passed for r in results) else 1
        if args.command == "demo":
            return cmd_run(
                memory,
                "Build a login feature with hashed passwords",
                Path(args.workspace), git_enabled=True, push=args.push,
            )
        if args.command == "run":
            if not args.request:
                parser.error('run requires a request, e.g. run "Build X"')
            return cmd_run(memory, args.request, Path(args.workspace),
                           git_enabled=args.git, push=args.push)
        return cmd_history(memory)
    finally:
        memory.close()


if __name__ == "__main__":
    raise SystemExit(main())
