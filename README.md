# MACSE — Multi-Agent Collaborative Software Engineering

An autonomous software engineering platform where specialized AI agents
collaborate to plan, design, implement, review, test, debate, and judge
software changes — with structured communication, a full audit trail, and
controlled integration through Pull Requests.

> We do not want agents that simply write code. We want agents that
> collaborate, challenge, verify, and justify technical decisions before
> producing a final implementation.

## Agents

| Agent | Responsibility |
|---|---|
| Project Manager | Interprets requests, breaks down tasks, coordinates |
| Software Architect | Technical design before any code is written |
| Developer | Implements on an isolated branch, commits independently |
| Code Reviewer | Independent review: bugs, security, standards, regressions |
| Test Engineer | Writes and runs tests; failing tests block approval |
| Positive Advocate | Argues for approval with technical evidence |
| Negative Advocate | Argues against approval with technical evidence |
| Judge | Final decision: `APPROVED`, `REJECTED`, `NEEDS_REVISION`, or `NEEDS_HUMAN_REVIEW` |

## Status

**All 6 phases complete (v1.0.0).** 8 specialized agents run the full
pipeline — plan, design, develop, review, real test execution,
adversarial debate (Advocates in parallel), evidence-based judgment with
code-enforced guards, capped correction loop — on per-task Git branches
with agent-attributed commits and PR preparation for mandatory human
merge. Includes a black-and-white web dashboard, LLM retry/repair,
per-agent cost and performance metrics, and an evaluation harness.
Zero dependencies: Python standard library only. Runs offline with the
mock provider; connect any OpenAI-compatible API for real reasoning.

Phases 5–6 (dashboard, optimization)
are specified in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

```bash
cd macse
PYTHONPATH=src python -m macse.cli demo     # offline Phase 2 pipeline
PYTHONPATH=src python -m macse.cli run "Build a login feature" --git
# add --push to push the branch and create the GitHub PR (needs origin + gh)
PYTHONPATH=src python -m macse.cli history  # audit trail
PYTHONPATH=src python -m macse.cli dashboard  # http://127.0.0.1:8765
PYTHONPATH=src python -m macse.cli metrics    # cost + agent performance
PYTHONPATH=src python -m macse.cli evaluate   # 5 benchmark scenarios
PYTHONPATH=src python -m unittest discover -s tests -v
```

To use a real model (any OpenAI-compatible endpoint):

```bash
export MACSE_LLM_PROVIDER=openai
export MACSE_LLM_API_KEY=...            # never commit this
export MACSE_LLM_MODEL=gpt-4o-mini      # or a local Ollama model
export MACSE_LLM_BASE_URL=https://api.openai.com/v1
```

## Design highlights

- **Deterministic orchestration:** the workflow is a state machine in code;
  LLMs reason inside steps and cannot skip review, tests, or judgment.
- **Structured messages:** agents exchange typed envelopes (task, sender,
  receiver, objective, files, problems, next action), not free chat.
- **Evidence-based decisions:** the Judge weighs review + test results +
  both advocates; failing mandatory tests cannot be approved.
- **Least privilege:** only the Developer writes code, only the Test
  Engineer runs tests, Advocates/Judge are read-only, `main` is protected
  and merges require human approval.
- **No framework lock-in:** custom orchestrator instead of CrewAI/AutoGen,
  so control flow and auditability stay explicit (rationale in the
  architecture doc).

## Tech stack

Python 3.11+ (standard library only in Phase 1) · SQLite · Git/GitHub
(Phase 4) · FastAPI + dashboard (Phase 5) · Docker isolation (hardening).
