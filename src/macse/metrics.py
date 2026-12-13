"""Agent performance and cost metrics, aggregated from the event log."""

from __future__ import annotations

import os
from collections import defaultdict

from .memory import Memory


def collect_metrics(memory: Memory) -> dict:
    events = memory.events()
    tasks = memory.list_tasks()

    per_agent: dict[str, dict] = defaultdict(
        lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                 "duration_ms": 0, "retries": 0, "repairs": 0}
    )
    decisions: dict[str, int] = defaultdict(int)
    test_runs = test_passes = overrides = 0

    for event in events:
        payload = event["payload"]
        if event["event_type"] == "agent_finished":
            stats = per_agent[event["actor"]]
            stats["calls"] += 1
            stats["prompt_tokens"] += payload.get("prompt_tokens", 0)
            stats["completion_tokens"] += payload.get("completion_tokens", 0)
            stats["duration_ms"] += payload.get("duration_ms", 0)
        elif event["event_type"] == "llm_retry":
            per_agent[event["actor"]]["retries"] += 1
        elif event["event_type"] == "agent_output_repair":
            per_agent[event["actor"]]["repairs"] += 1
        elif event["event_type"] == "tests_executed":
            test_runs += 1
            if payload.get("passed"):
                test_passes += 1
        elif event["event_type"] == "judge_overridden":
            overrides += 1
        elif event["event_type"] == "run_complete":
            if payload.get("decision"):
                decisions[payload["decision"]] += 1

    # Optional cost estimate: USD per 1M tokens, from the environment.
    price_in = float(os.environ.get("MACSE_PRICE_INPUT_PER_1M", "0") or 0)
    price_out = float(os.environ.get("MACSE_PRICE_OUTPUT_PER_1M", "0") or 0)
    total_prompt = sum(s["prompt_tokens"] for s in per_agent.values())
    total_completion = sum(s["completion_tokens"] for s in per_agent.values())
    estimated_cost = (
        total_prompt / 1_000_000 * price_in
        + total_completion / 1_000_000 * price_out
    )

    attempts = [t["attempts"] for t in tasks if t["attempts"]]
    return {
        "tasks": len(tasks),
        "decisions": dict(decisions),
        "approval_rate": (
            decisions.get("approved", 0) / sum(decisions.values())
            if decisions else None
        ),
        "avg_attempts": (sum(attempts) / len(attempts)) if attempts else None,
        "test_pass_rate": (test_passes / test_runs) if test_runs else None,
        "judge_overrides": overrides,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "estimated_cost_usd": round(estimated_cost, 6),
        "per_agent": {k: dict(v) for k, v in sorted(per_agent.items())},
    }


def format_metrics(metrics: dict) -> str:
    lines = [
        f"Tasks: {metrics['tasks']}",
        f"Decisions: {metrics['decisions'] or '{}'}",
    ]
    if metrics["approval_rate"] is not None:
        lines.append(f"Approval rate: {metrics['approval_rate']:.0%}")
    if metrics["avg_attempts"] is not None:
        lines.append(f"Average attempts: {metrics['avg_attempts']:.2f}")
    if metrics["test_pass_rate"] is not None:
        lines.append(f"Test pass rate: {metrics['test_pass_rate']:.0%}")
    lines += [
        f"Judge overrides (guard interventions): {metrics['judge_overrides']}",
        f"Tokens: {metrics['total_prompt_tokens']} prompt / "
        f"{metrics['total_completion_tokens']} completion",
        f"Estimated cost: ${metrics['estimated_cost_usd']:.4f} "
        "(set MACSE_PRICE_INPUT_PER_1M / MACSE_PRICE_OUTPUT_PER_1M)",
        "",
        "Per agent:",
    ]
    for agent, stats in metrics["per_agent"].items():
        avg_ms = stats["duration_ms"] // stats["calls"] if stats["calls"] else 0
        lines.append(
            f"  {agent:<20} calls={stats['calls']:<3} "
            f"tokens={stats['prompt_tokens'] + stats['completion_tokens']:<7} "
            f"avg={avg_ms}ms retries={stats['retries']} repairs={stats['repairs']}"
        )
    return "\n".join(lines)
