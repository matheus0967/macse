"""Developer file tools, confined to the per-task workspace."""

from __future__ import annotations

from pathlib import Path

from .domain import AgentRole
from .security import SecurityError, check_permission, resolve_inside_workspace

MAX_FILES_PER_TASK = 50
MAX_FILE_BYTES = 200_000


def write_files(
    workspace: str | Path, files: list[dict], actor: AgentRole,
    tool: str = "write_code",
) -> list[str]:
    """Write agent-produced files inside ``workspace``.

    Validates everything before writing anything, so a malicious or
    malformed file list cannot leave a half-written workspace.
    """
    check_permission(actor, tool)
    if not isinstance(files, list) or not files:
        raise SecurityError("Developer returned no files")
    if len(files) > MAX_FILES_PER_TASK:
        raise SecurityError(
            f"Too many files: {len(files)} > {MAX_FILES_PER_TASK}"
        )

    prepared: list[tuple[Path, str, str]] = []
    for entry in files:
        if not isinstance(entry, dict):
            raise SecurityError("Each file must be an object with path/content")
        relative = str(entry.get("path", "")).strip()
        content = entry.get("content")
        if not relative or not isinstance(content, str):
            raise SecurityError("Each file needs a path and string content")
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise SecurityError(f"File too large: {relative}")
        target = resolve_inside_workspace(workspace, relative)
        prepared.append((target, relative, content))

    written: list[str] = []
    for target, relative, content in prepared:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(relative)
    return written
