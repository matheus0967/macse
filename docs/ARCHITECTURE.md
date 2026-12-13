# MACSE Architecture

MACSE (Multi-Agent Collaborative Software Engineering) is a controlled,
evidence-based software development platform. Agents do not freely chat:
they exchange typed messages, every step is persisted, and integration
requires tests, review, debate, and a judge decision.

## Design principles

1. **Deterministic orchestration, probabilistic agents.** The workflow is a
   state machine owned by code, not by an LLM. LLMs reason inside a step;
   they cannot skip review, tests, debate, or judgment.
2. **Structured communication.** Agents exchange `AgentMessage` envelopes
   (task id, sender, receiver, objective, files, result, problems, next
   action), never unstructured conversation alone.
3. **Append-only history.** Every event is written to SQLite before the next
   step runs, so a run can be reconstructed and audited.
4. **Least privilege.** Each agent declares its allowed tools. Only the
   Developer may write files; only the Test Engineer may execute tests;
   no agent may write to `main`.
5. **Provider independence.** Agents depend on the `LLMProvider` port.
   OpenAI, Anthropic, Ollama, or a local model are adapters behind it.
6. **Human gate.** In v1, a Pull Request is prepared automatically but a
   human merges it.

## Why no agent framework (yet)

CrewAI / LangGraph / AutoGen were considered and deliberately not adopted
for the core:

| Option | Advantage | Disadvantage for MACSE |
|---|---|---|
| CrewAI | Fast to prototype role agents | Debate/judge control flow and audit trail would fight the abstraction |
| LangGraph | Explicit graph state machine | Good fit later; adds dependency before the domain model is proven |
| AutoGen | Flexible conversations | Conversation-first, which is exactly what this spec rejects |
| **Custom state machine (chosen)** | Full control, testable, zero lock-in, you learn the internals | More code to write and maintain |

Revisit LangGraph in Phase 6 if parallel execution makes the custom
orchestrator hard to reason about. The domain model does not depend on it.

## Layers (hexagonal / ports and adapters)

```
src/macse/
  domain.py          # Task, AgentMessage, Decision, enums — no I/O
  llm.py             # LLMProvider port + Mock + OpenAI-compatible adapter
  memory.py          # SQLite shared memory + append-only event log
  security.py        # Workspace sandbox, per-agent permission checks
  agents/base.py     # BaseAgent: identity, prompt, tools, structured I/O
  cli.py             # Terminal entry point
  # Later phases:
  # orchestrator.py  # Workflow state machine (Phase 2-3)
  # agents/*.py      # PM, Architect, Developer, Reviewer, Tester,
  #                  # Advocates, Judge (Phase 2-3)
  # git_tools.py     # Branch/commit/PR via subprocess, allowlisted (Phase 4)
  # api/ + web/      # FastAPI + dashboard (Phase 5)
```

## Workflow state machine

```
REQUESTED -> PLANNED -> DESIGNED -> IN_DEVELOPMENT -> IN_REVIEW
  -> TESTING -> DEBATING -> JUDGED
       JUDGED --APPROVED--> PR_PREPARED -> (human merge) -> INTEGRATED
       JUDGED --NEEDS_REVISION--> IN_DEVELOPMENT   (attempts < max)
       JUDGED --REJECTED / NEEDS_HUMAN_REVIEW--> STOPPED
       attempts exhausted -----------------------> NEEDS_HUMAN_REVIEW
```

Guards enforced by code, not prompts:

- `TESTING` failure blocks `DEBATING` approval path; the Judge receives
  failing results and cannot return `APPROVED` when mandatory tests fail
  (validated after the Judge responds).
- Correction loop is capped (`max_attempts`, default 3) to prevent
  infinite agent loops.
- Every transition writes an event with actor, reason, and evidence links.

## Communication envelope

Every inter-agent message is an `AgentMessage`:

```json
{
  "id": "uuid", "task_id": "uuid",
  "sender": "developer", "receiver": "code_reviewer",
  "objective": "Review feature/login implementation",
  "related_files": ["src/auth.py"],
  "result": "Implemented login with hashed passwords",
  "problems": [],
  "next_action": "review",
  "created_at": "2026-12-12T22:14:13-03:00"
}
```

## Shared memory and context budgeting

SQLite tables: `projects`, `tasks`, `messages`, `events`, `artifacts`,
`decisions`. A context builder (Phase 2) assembles per-role context:
the Reviewer gets the diff + requirements, not the whole history; the
Judge gets reports and evidence, not raw agent chatter. This controls
token cost and reduces prompt-injection surface from generated code.

## Security model

- Generated code runs only inside a per-task workspace directory;
  `security.resolve_inside_workspace` rejects path traversal.
- Command execution (Phase 3+) uses an allowlist (`pytest`, `git` subset),
  `shell=False`, timeouts, and no network by default; Docker isolation is
  the Phase 4/6 hardening step for untrusted code.
- Credentials come from environment variables only, are never passed to
  agents, and are redacted from logs.
- `main` is protected: agents work on `feature/*` / `fix/*` branches and
  integration is a PR with mandatory human approval in v1.

## Key risks and mitigations

| Risk | Mitigation |
|---|---|
| LLM returns malformed output | Strict JSON contract in `BaseAgent`; invalid output is an error, never silently accepted |
| Agents agree with each other (sycophancy) | Separate prompts, Negative Advocate must cite evidence, Judge decides on evidence, test gate is code-enforced |
| Infinite correction loops | `max_attempts` cap, then human review |
| Cost explosion | Per-role context, Mock provider for tests, token usage recorded per event (Phase 2) |
| Malicious/buggy generated code | Sandbox path checks, allowlisted commands, timeouts, Docker later |
| Merge conflicts from parallel developers | One branch per task; parallel developers only in Phase 6, after conflict detection exists |

## Phases

1. **Foundation (this phase):** domain model, LLM port + Mock + OpenAI-
   compatible adapter, base agent, SQLite memory/event log, security
   primitives, CLI demo, tests. No API key required to run or test.
2. **Core agents (complete):** PM, Architect, Developer, Reviewer +
   orchestrator state machine, per-role context, artifact store,
   sandboxed workspace file writing.
3. **Testing & decision (complete):** Test Engineer with real subprocess
   test execution, both Advocates, Judge with code-enforced guards,
   capped correction loop with feedback to the Developer.
4. **Git/GitHub (complete):** per-task branches, agent-attributed
   commits with trailers, diff/conflict detection, PR preparation
   with evidence body; push + `gh pr create` behind an explicit flag.
5. **Interface (complete):** zero-dependency stdlib HTTP dashboard +
   JSON API (agents, tasks, debate, decisions, PR status, run requests).
   FastAPI was skipped deliberately: no dependency needed at this scale.
6. **Optimization (complete):** parallel Advocates, context budget,
   LLM retry with backoff + one JSON repair attempt, per-agent cost/
   performance metrics, evaluation harness with 5 benchmark scenarios.
