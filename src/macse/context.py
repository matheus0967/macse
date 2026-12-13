"""Per-role context building.

Each agent receives only what its role needs: the Reviewer gets the
requirements and the actual file contents, the Advocates and Judge get
reports and evidence, nobody gets the whole project history. This
controls token cost and shrinks the prompt-injection surface.
"""

from __future__ import annotations

import json
from pathlib import Path

from .domain import AgentRole
from .memory import Memory
from .security import SecurityError, resolve_inside_workspace

MAX_FILE_CHARS = 8_000
MAX_TOTAL_CHARS = 40_000


def _artifact(memory: Memory, task_id: str, kind: str) -> dict:
    found = memory.get_artifact(task_id, kind)
    return found["payload"] if found else {}


def _render_files(
    files: list[dict], workspace: str | Path | None
) -> str:
    rendered = []
    total = 0
    for entry in files:
        path = entry.get("path", "")
        content = entry.get("content", "")
        if workspace is not None:
            try:
                target = resolve_inside_workspace(workspace, path)
                content = target.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError, SecurityError):
                pass
        content = content[:MAX_FILE_CHARS]
        total += len(content)
        if total > MAX_TOTAL_CHARS:
            rendered.append(f"--- {path} (omitted: context budget) ---")
            continue
        rendered.append(f"--- {path} ---\n{content}")
    return "\n\n".join(rendered)


def build_context(
    memory: Memory,
    task_id: str,
    role: AgentRole,
    workspace: str | Path | None = None,
    feedback: str = "",
) -> str:
    task = memory.get_task(task_id) or {}
    sections: list[str] = [
        f"Task: {task.get('title', '')}\nRequest: {task.get('description', '')}"
    ]
    if feedback:
        sections.append("Correction feedback from previous attempt:\n" + feedback)

    plan = _artifact(memory, task_id, "plan")
    design = _artifact(memory, task_id, "design")
    implementation = _artifact(memory, task_id, "implementation")
    review = _artifact(memory, task_id, "review")
    test_report = _artifact(memory, task_id, "test_report")

    requirements = {
        "requirements": plan.get("requirements", []),
        "acceptance_criteria": plan.get("acceptance_criteria", []),
    }

    if role is AgentRole.SOFTWARE_ARCHITECT and plan:
        sections.append("Project plan:\n" + json.dumps(plan, indent=2))

    if role is AgentRole.DEVELOPER:
        if plan:
            sections.append("Project plan:\n" + json.dumps(plan, indent=2))
        if design:
            sections.append(
                "Architecture to follow:\n" + json.dumps(design, indent=2)
            )

    if role in (AgentRole.CODE_REVIEWER, AgentRole.TEST_ENGINEER):
        if plan:
            sections.append(
                "Requirements and acceptance criteria:\n"
                + json.dumps(requirements, indent=2)
            )
        files = implementation.get("files", [])
        if files:
            sections.append(
                "Implemented files:\n" + _render_files(files, workspace)
            )

    if role in (
        AgentRole.POSITIVE_ADVOCATE,
        AgentRole.NEGATIVE_ADVOCATE,
        AgentRole.JUDGE,
    ):
        if plan:
            sections.append(
                "Requirements and acceptance criteria:\n"
                + json.dumps(requirements, indent=2)
            )
        if review:
            sections.append(
                "Code review report:\n" + json.dumps(review, indent=2)
            )
        if test_report:
            sections.append(
                "Test execution results:\n"
                f"TESTS_PASSED: {str(test_report.get('passed', False)).lower()}\n"
                f"Tests run: {test_report.get('tests_run', 0)}, "
                f"failures: {test_report.get('failures', 0)}, "
                f"errors: {test_report.get('errors', 0)}\n"
                f"Output:\n{str(test_report.get('output', ''))[-4000:]}"
            )

    if role is AgentRole.JUDGE:
        for kind, label in [
            ("positive_argument", "Positive Advocate arguments"),
            ("negative_argument", "Negative Advocate arguments"),
        ]:
            argument = _artifact(memory, task_id, kind)
            if argument:
                sections.append(
                    f"{label}:\n" + json.dumps(argument, indent=2)
                )

    context = "\n\n".join(sections)
    if len(context) > MAX_TOTAL_CHARS:
        context = (
            context[:MAX_TOTAL_CHARS]
            + "\n\n[context truncated to budget]"
        )
    return context


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for cost budgeting."""
    return max(1, len(text) // 4)
