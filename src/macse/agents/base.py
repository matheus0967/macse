"""Base agent abstraction.

Every specialized agent inherits identity, a system prompt, an allowed
tool set, and a strict structured-output contract. Invalid LLM output is
an error that gets logged — it is never silently accepted.
"""

from __future__ import annotations

import json
import time
from abc import ABC

from ..domain import AgentResult, AgentRole, Decision, Issue, Severity
from ..llm import LLMError, LLMProvider
from ..memory import Memory
from ..security import check_permission

OUTPUT_CONTRACT = """
Respond with ONLY a JSON object, no markdown fences, in this exact shape:
{
  "summary": "what you did and concluded",
  "issues": [
    {"title": "...", "severity": "info|low|medium|high|critical",
     "justification": "technical evidence", "recommended_fix": "...",
     "file": "path or empty"}
  ],
  "artifacts": {},
  "decision": null,
  "next_action": "recommended next step"
}
"""


class AgentOutputError(RuntimeError):
    pass


class BaseAgent(ABC):
    role: AgentRole
    name: str
    system_prompt: str

    def __init__(
        self, llm: LLMProvider, memory: Memory,
        max_retries: int = 2, retry_delay: float = 0.5,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def use_tool(self, tool: str) -> None:
        """Raise SecurityError if this role may not use ``tool``."""
        check_permission(self.role, tool)

    def run(self, task_id: str, objective: str, context: str = "") -> AgentResult:
        prompt = f"Objective: {objective}\n\nContext:\n{context or '(none)'}"
        system = self.system_prompt + "\n" + OUTPUT_CONTRACT
        self.memory.log_event(
            actor=self.role.value, event_type="agent_started",
            task_id=task_id, payload={"objective": objective},
        )
        started = time.monotonic()
        response = self._complete_with_retry(task_id, system, prompt)
        try:
            result = self._parse(response.content)
        except AgentOutputError:
            # One repair attempt: show the model its invalid output and
            # ask for valid JSON. Still invalid -> fail loudly.
            self.memory.log_event(
                actor=self.role.value, event_type="agent_output_repair",
                task_id=task_id, payload={"raw": response.content[:500]},
            )
            repair_prompt = (
                "Your previous response was not valid JSON in the required "
                f"shape:\n{response.content[:1000]}\n\n"
                "Respond again with ONLY the JSON object."
            )
            response = self._complete_with_retry(task_id, system, repair_prompt)
            try:
                result = self._parse(response.content)
            except AgentOutputError:
                self.memory.log_event(
                    actor=self.role.value, event_type="agent_output_invalid",
                    task_id=task_id,
                    payload={"raw": response.content[:500]},
                )
                raise
        self.memory.log_event(
            actor=self.role.value, event_type="agent_finished",
            task_id=task_id,
            payload={
                "summary": result.summary,
                "issues": len(result.issues),
                "decision": result.decision.value if result.decision else None,
                "model": response.model,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "duration_ms": round((time.monotonic() - started) * 1000),
            },
        )
        return result

    def _complete_with_retry(self, task_id: str, system: str, prompt: str):
        """Retry transient LLM failures with exponential backoff."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.llm.complete(system, prompt)
            except LLMError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    self.memory.log_event(
                        actor=self.role.value, event_type="llm_retry",
                        task_id=task_id,
                        payload={"attempt": attempt + 1, "error": str(exc)[:300]},
                    )
                    time.sleep(self.retry_delay * (2 ** attempt))
        raise last_error  # type: ignore[misc]

    def _parse(self, content: str) -> AgentResult:
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AgentOutputError(
                f"{self.name} returned non-JSON output: {content[:200]!r}"
            ) from exc
        if not isinstance(data, dict) or not data.get("summary"):
            raise AgentOutputError(
                f"{self.name} output is missing required 'summary'"
            )
        issues = []
        for raw in data.get("issues", []):
            try:
                severity = Severity(str(raw.get("severity", "info")).lower())
            except ValueError:
                severity = Severity.INFO
            issues.append(
                Issue(
                    title=str(raw.get("title", "Untitled issue")),
                    severity=severity,
                    justification=str(raw.get("justification", "")),
                    recommended_fix=str(raw.get("recommended_fix", "")),
                    file=str(raw.get("file", "")),
                )
            )
        decision = None
        if data.get("decision"):
            try:
                decision = Decision(str(data["decision"]).lower())
            except ValueError as exc:
                raise AgentOutputError(
                    f"{self.name} returned unknown decision "
                    f"{data['decision']!r}"
                ) from exc
        return AgentResult(
            agent=self.role,
            summary=str(data["summary"]),
            issues=issues,
            artifacts=data.get("artifacts") or {},
            decision=decision,
            next_action=str(data.get("next_action", "")),
        )
