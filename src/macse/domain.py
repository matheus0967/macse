"""Domain model for MACSE. Pure data, no I/O.

Everything agents exchange is typed here so communication is structured
and auditable instead of free-form chat.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id() -> str:
    return str(uuid.uuid4())


class AgentRole(str, Enum):
    PROJECT_MANAGER = "project_manager"
    SOFTWARE_ARCHITECT = "software_architect"
    DEVELOPER = "developer"
    CODE_REVIEWER = "code_reviewer"
    TEST_ENGINEER = "test_engineer"
    POSITIVE_ADVOCATE = "positive_advocate"
    NEGATIVE_ADVOCATE = "negative_advocate"
    JUDGE = "judge"
    HUMAN = "human"
    SYSTEM = "system"


class TaskStatus(str, Enum):
    REQUESTED = "requested"
    PLANNED = "planned"
    DESIGNED = "designed"
    IN_DEVELOPMENT = "in_development"
    IN_REVIEW = "in_review"
    TESTING = "testing"
    DEBATING = "debating"
    JUDGED = "judged"
    PR_PREPARED = "pr_prepared"
    INTEGRATED = "integrated"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    STOPPED = "stopped"


class Decision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVISION = "needs_revision"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Issue:
    """A single finding from review, testing, or debate."""

    title: str
    severity: Severity
    justification: str
    recommended_fix: str = ""
    file: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class Task:
    title: str
    description: str
    id: str = field(default_factory=_id)
    status: TaskStatus = TaskStatus.REQUESTED
    assignee: AgentRole | None = None
    branch: str = ""
    attempts: int = 0
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["status"] = self.status.value
        data["assignee"] = self.assignee.value if self.assignee else None
        return data


@dataclass
class AgentMessage:
    """The structured envelope for all inter-agent communication."""

    task_id: str
    sender: AgentRole
    receiver: AgentRole
    objective: str
    result: str = ""
    related_files: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    next_action: str = ""
    id: str = field(default_factory=_id)
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["sender"] = self.sender.value
        data["receiver"] = self.receiver.value
        return data


@dataclass
class AgentResult:
    """Validated structured output every agent must return."""

    agent: AgentRole
    summary: str
    issues: list[Issue] = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)
    decision: Decision | None = None
    next_action: str = ""

    def to_dict(self) -> dict:
        return {
            "agent": self.agent.value,
            "summary": self.summary,
            "issues": [i.to_dict() for i in self.issues],
            "artifacts": self.artifacts,
            "decision": self.decision.value if self.decision else None,
            "next_action": self.next_action,
        }
