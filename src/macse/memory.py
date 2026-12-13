"""Shared memory: SQLite store with an append-only event log.

Events are never updated or deleted, so any run can be reconstructed:
who did what, in which order, with what result.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .domain import AgentMessage, Task

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    assignee TEXT,
    branch TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    sender TEXT NOT NULL,
    receiver TEXT NOT NULL,
    objective TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT '',
    related_files TEXT NOT NULL DEFAULT '[]',
    problems TEXT NOT NULL DEFAULT '[]',
    next_action TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    producer TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT,
    actor TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


class Memory:
    def __init__(self, db_path: str | Path = "macse.db") -> None:
        # Parallel agents (Phase 6) share one connection; a lock
        # serializes writes so the event log stays consistent.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- events (append-only) -------------------------------------------------
    def _log_event_impl(
        self, actor: str, event_type: str, task_id: str | None = None,
        payload: dict | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO events (task_id, actor, event_type, payload, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                task_id, actor, event_type,
                json.dumps(payload or {}),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()


    # -- thread-safe write wrappers ------------------------------------------
    def log_event(self, *args, **kwargs):
        with self._lock:
            return self._log_event_impl(*args, **kwargs)

    def save_task(self, *args, **kwargs):
        with self._lock:
            return self._save_task_impl(*args, **kwargs)

    def save_message(self, *args, **kwargs):
        # save_message logs an event internally; inline the log write
        # under the same lock acquisition to avoid deadlock.
        with self._lock:
            return self._save_message_impl(*args, **kwargs)

    def save_artifact(self, *args, **kwargs):
        with self._lock:
            return self._save_artifact_impl(*args, **kwargs)

    def _events_impl(self, task_id: str | None = None) -> list[dict]:
        if task_id:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE task_id = ? ORDER BY id", (task_id,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM events ORDER BY id"
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            result.append(item)
        return result

    # -- tasks ----------------------------------------------------------------
    def _save_task_impl(self, task: Task) -> None:
        task.updated_at = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT INTO tasks (id, title, description, status, assignee,"
            " branch, attempts, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(id) DO UPDATE SET title=excluded.title,"
            " description=excluded.description, status=excluded.status,"
            " assignee=excluded.assignee, branch=excluded.branch,"
            " attempts=excluded.attempts, updated_at=excluded.updated_at",
            (
                task.id, task.title, task.description, task.status.value,
                task.assignee.value if task.assignee else None,
                task.branch, task.attempts, task.created_at, task.updated_at,
            ),
        )
        self._conn.commit()

    def _get_task_impl(self, task_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return dict(row) if row else None

    def _list_tasks_impl(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM tasks ORDER BY created_at"
        ).fetchall()
        return [dict(r) for r in rows]

    # -- messages -------------------------------------------------------------
    def _save_message_impl(self, message: AgentMessage) -> None:
        self._conn.execute(
            "INSERT INTO messages (id, task_id, sender, receiver, objective,"
            " result, related_files, problems, next_action, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                message.id, message.task_id, message.sender.value,
                message.receiver.value, message.objective, message.result,
                json.dumps(message.related_files),
                json.dumps(message.problems),
                message.next_action, message.created_at,
            ),
        )
        self._conn.commit()
        self._log_event_impl(
            actor=message.sender.value,
            event_type="message_sent",
            task_id=message.task_id,
            payload={"message_id": message.id, "receiver": message.receiver.value,
                     "objective": message.objective},
        )

    # -- artifacts ------------------------------------------------------------
    def _save_artifact_impl(
        self, task_id: str, kind: str, producer: str, payload: dict
    ) -> None:
        self._conn.execute(
            "INSERT INTO artifacts (task_id, kind, producer, payload, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                task_id, kind, producer, json.dumps(payload),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()
        self._log_event_impl(
            actor=producer, event_type="artifact_saved", task_id=task_id,
            payload={"kind": kind},
        )

    def _get_artifact_impl(self, task_id: str, kind: str) -> dict | None:
        """Latest artifact of a kind (correction cycles append new versions)."""
        row = self._conn.execute(
            "SELECT * FROM artifacts WHERE task_id = ? AND kind = ?"
            " ORDER BY id DESC LIMIT 1",
            (task_id, kind),
        ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["payload"] = json.loads(item["payload"])
        return item

    def _list_artifacts_impl(self, task_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM artifacts WHERE task_id = ? ORDER BY id",
            (task_id,),
        ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            result.append(item)
        return result

    def _messages_for_task_impl(self, task_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE task_id = ? ORDER BY created_at",
            (task_id,),
        ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["related_files"] = json.loads(item["related_files"])
            item["problems"] = json.loads(item["problems"])
            result.append(item)
        return result

    # -- thread-safe read wrappers (shared connection, parallel agents) -----
    def events(self, *args, **kwargs):
        with self._lock:
            return self._events_impl(*args, **kwargs)

    def get_task(self, *args, **kwargs):
        with self._lock:
            return self._get_task_impl(*args, **kwargs)

    def list_tasks(self, *args, **kwargs):
        with self._lock:
            return self._list_tasks_impl(*args, **kwargs)

    def get_artifact(self, *args, **kwargs):
        with self._lock:
            return self._get_artifact_impl(*args, **kwargs)

    def list_artifacts(self, *args, **kwargs):
        with self._lock:
            return self._list_artifacts_impl(*args, **kwargs)

    def messages_for_task(self, *args, **kwargs):
        with self._lock:
            return self._messages_for_task_impl(*args, **kwargs)
