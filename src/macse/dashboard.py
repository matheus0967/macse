"""Phase 5 dashboard: monitor the whole multi-agent process in a browser.

Standard-library HTTP server, zero dependencies. Binds to localhost by
default and has no authentication — it is a local monitoring tool, not a
public service. Do not expose it to a network without adding auth.

API:
    GET  /                  dashboard page
    GET  /api/agents        the 8 agents and their latest activity
    GET  /api/tasks         all tasks
    GET  /api/tasks/<id>    task + messages + events + artifacts
    POST /api/run           {"request": "..."} -> run the pipeline
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .domain import AgentRole
from .llm import provider_from_env
from .memory import Memory
from .orchestrator import Orchestrator

AGENTS = [
    (AgentRole.PROJECT_MANAGER, "Project Manager", "Plans and coordinates"),
    (AgentRole.SOFTWARE_ARCHITECT, "Software Architect", "Designs before code"),
    (AgentRole.DEVELOPER, "Developer", "Implements on a feature branch"),
    (AgentRole.CODE_REVIEWER, "Code Reviewer", "Independent review"),
    (AgentRole.TEST_ENGINEER, "Test Engineer", "Writes and runs tests"),
    (AgentRole.POSITIVE_ADVOCATE, "Positive Advocate", "Defends approval"),
    (AgentRole.NEGATIVE_ADVOCATE, "Negative Advocate", "Challenges approval"),
    (AgentRole.JUDGE, "Judge", "Final evidence-based decision"),
]


def agents_payload(memory: Memory) -> list[dict]:
    events = memory.events()
    latest: dict[str, dict] = {}
    for event in events:
        latest[event["actor"]] = event
    result = []
    for role, name, description in AGENTS:
        event = latest.get(role.value)
        result.append(
            {
                "role": role.value,
                "name": name,
                "description": description,
                "status": event["event_type"] if event else "idle",
                "last_active": event["created_at"] if event else None,
            }
        )
    return result


def task_detail(memory: Memory, task_id: str) -> dict | None:
    task = memory.get_task(task_id)
    if task is None:
        return None
    artifacts: dict[str, dict] = {}
    for artifact in memory.list_artifacts(task_id):
        artifacts[artifact["kind"]] = artifact["payload"]  # latest wins
    return {
        "task": task,
        "messages": memory.messages_for_task(task_id),
        "events": memory.events(task_id),
        "artifacts": artifacts,
    }


def make_handler(db_path: str, workspace: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal clean
            pass

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload) -> None:
            self._send(
                code, json.dumps(payload).encode("utf-8"),
                "application/json",
            )

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            memory = Memory(db_path)
            try:
                if path == "/":
                    self._send(200, PAGE.encode("utf-8"),
                               "text/html; charset=utf-8")
                elif path == "/api/agents":
                    self._json(200, agents_payload(memory))
                elif path == "/api/tasks":
                    self._json(200, memory.list_tasks())
                elif path.startswith("/api/tasks/"):
                    detail = task_detail(memory, path.rsplit("/", 1)[-1])
                    if detail is None:
                        self._json(404, {"error": "task not found"})
                    else:
                        self._json(200, detail)
                else:
                    self._json(404, {"error": "not found"})
            finally:
                memory.close()

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/run":
                self._json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                request = str(payload["request"]).strip()
                if not request:
                    raise ValueError("empty request")
            except (ValueError, KeyError, json.JSONDecodeError):
                self._json(400, {"error": 'expected {"request": "..."}'})
                return
            memory = Memory(db_path)
            try:
                orchestrator = Orchestrator(
                    provider_from_env(), memory, Path(workspace),
                    git_enabled=True,
                )
                report = orchestrator.run(
                    title=request[:80], request=request
                )
            finally:
                memory.close()
            self._json(200, {
                "task_id": report.task_id,
                "status": report.status.value,
                "decision": report.decision.value if report.decision else None,
                "branch": report.branch,
                "error": report.error,
            })

    return Handler


def serve(
    db_path: str = "macse.db",
    workspace: str = "macse-workspace",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(db_path, workspace))
    print(f"MACSE dashboard: http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


def start_in_thread(
    db_path: str, workspace: str, port: int = 0
) -> tuple[ThreadingHTTPServer, int]:
    """For tests and embedding. Returns (server, actual_port)."""
    server = ThreadingHTTPServer(
        ("127.0.0.1", port), make_handler(db_path, workspace)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MACSE — Multi-Agent Collaborative Software Engineering</title>
<style>
  :root { --bg:#0a0a0a; --panel:#141414; --line:#2a2a2a; --text:#f5f5f5;
          --muted:#9a9a9a; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }
  header { padding:28px 32px 8px; }
  h1 { margin:0; font-size:28px; letter-spacing:2px; }
  header p { color:var(--muted); margin:6px 0 0; }
  main { padding:20px 32px 40px; display:grid; gap:20px;
         grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); }
  section { background:var(--panel); border:1px solid var(--line);
            border-radius:12px; padding:18px; }
  section.wide { grid-column:1/-1; }
  h2 { margin:0 0 14px; font-size:15px; letter-spacing:1.5px;
       text-transform:uppercase; color:var(--muted); }
  .agent { display:flex; justify-content:space-between; gap:12px;
           padding:9px 0; border-bottom:1px solid var(--line); }
  .agent:last-child { border-bottom:none; }
  .agent small { color:var(--muted); display:block; }
  .badge { border:1px solid var(--line); border-radius:999px;
           padding:2px 10px; font-size:12px; white-space:nowrap;
           height:fit-content; }
  .task { padding:10px 0; border-bottom:1px solid var(--line);
          cursor:pointer; }
  .task:hover { background:#1b1b1b; }
  .task small { color:var(--muted); }
  form { display:flex; gap:10px; }
  input { flex:1; background:#000; color:var(--text);
          border:1px solid var(--line); border-radius:8px; padding:11px; }
  button { background:var(--text); color:#000; border:none;
           border-radius:8px; padding:11px 18px; font-weight:600;
           cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  pre { background:#000; border:1px solid var(--line); border-radius:8px;
        padding:12px; overflow:auto; font-size:12.5px; line-height:1.5;
        white-space:pre-wrap; word-break:break-word; }
  .muted { color:var(--muted); }
  .row { display:flex; gap:8px; flex-wrap:wrap; margin:8px 0; }
</style>
</head>
<body>
<header>
  <h1>MACSE</h1>
  <p>Multi-Agent Collaborative Software Engineering — agents that
     collaborate, challenge, verify, and justify.</p>
</header>
<main>
  <section class="wide">
    <h2>New request</h2>
    <form id="run-form">
      <input id="request" placeholder="Build a login feature with hashed passwords"
             autocomplete="off">
      <button id="run-btn" type="submit">Run pipeline</button>
    </form>
    <p class="muted" id="run-status"></p>
  </section>
  <section>
    <h2>Agents</h2>
    <div id="agents" class="muted">Loading…</div>
  </section>
  <section>
    <h2>Tasks</h2>
    <div id="tasks" class="muted">Loading…</div>
  </section>
  <section class="wide" id="detail-section" hidden>
    <h2>Task detail</h2>
    <div id="detail"></div>
  </section>
</main>
<script>
const esc = s => String(s ?? "").replace(/[&<>"']/g,
  c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

async function loadAgents() {
  const agents = await (await fetch("/api/agents")).json();
  document.getElementById("agents").innerHTML = agents.map(a => `
    <div class="agent">
      <div><strong>${esc(a.name)}</strong><small>${esc(a.description)}</small></div>
      <span class="badge">${esc(a.status)}</span>
    </div>`).join("");
}

async function loadTasks() {
  const tasks = await (await fetch("/api/tasks")).json();
  const el = document.getElementById("tasks");
  if (!tasks.length) { el.textContent = "No tasks yet. Run a request above."; return; }
  el.innerHTML = tasks.slice().reverse().map(t => `
    <div class="task" onclick="loadDetail('${esc(t.id)}')">
      <strong>${esc(t.title)}</strong><br>
      <small>${esc(t.status)} · attempts ${esc(t.attempts)}` +
      (t.branch ? ` · ${esc(t.branch)}` : "") + `</small>
    </div>`).join("");
}

function block(title, value) {
  if (value === undefined || value === null || value === "") return "";
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  return `<h2 style="margin-top:18px">${esc(title)}</h2><pre>${esc(text)}</pre>`;
}

async function loadDetail(id) {
  const d = await (await fetch("/api/tasks/" + id)).json();
  const a = d.artifacts || {};
  const decision = a.decision || {};
  const tests = a.test_report || {};
  const pr = a.pull_request || {};
  document.getElementById("detail-section").hidden = false;
  document.getElementById("detail").innerHTML = `
    <strong>${esc(d.task.title)}</strong>
    <div class="row">
      <span class="badge">status: ${esc(d.task.status)}</span>
      ${decision.decision ? `<span class="badge">decision: ${esc(decision.decision)}</span>` : ""}
      ${tests.tests_run !== undefined ? `<span class="badge">tests: ${tests.passed ? "PASSED" : "FAILED"} (${esc(tests.tests_run)} run)</span>` : ""}
      ${d.task.branch ? `<span class="badge">${esc(d.task.branch)}</span>` : ""}
      ${pr.branch ? `<span class="badge">PR: ${esc(pr.branch)} → ${esc(pr.base)}${pr.pushed ? " (pushed)" : " (prepared)"}</span>` : ""}
    </div>
    ${block("Judge reasoning", decision.reasoning)}
    ${block("Code review", a.review)}
    ${block("Positive Advocate", a.positive_argument)}
    ${block("Negative Advocate", a.negative_argument)}
    ${block("Test output", tests.output)}
    ${block("Pull Request body", pr.body)}
    ${block("Messages", d.messages.map(m =>
        `${m.sender} → ${m.receiver}: ${m.objective}` +
        (m.result ? `\\n  ${m.result}` : "")).join("\\n"))}
    ${block("Activity history", d.events.map(e =>
        `#${e.id} ${e.actor} · ${e.event_type}`).join("\\n"))}
  `;
  document.getElementById("detail-section")
    .scrollIntoView({behavior:"smooth"});
}

document.getElementById("run-form").addEventListener("submit", async e => {
  e.preventDefault();
  const input = document.getElementById("request");
  const btn = document.getElementById("run-btn");
  const status = document.getElementById("run-status");
  if (!input.value.trim()) return;
  btn.disabled = true;
  status.textContent = "Agents working: plan → design → develop → review → test → debate → judge…";
  try {
    const r = await (await fetch("/api/run", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({request: input.value})
    })).json();
    status.textContent = r.error
      ? "Error: " + r.error
      : `Done: ${r.status}` + (r.decision ? ` · decision ${r.decision}` : "")
        + (r.branch ? ` · ${r.branch}` : "");
    await Promise.all([loadAgents(), loadTasks()]);
    if (r.task_id) loadDetail(r.task_id);
  } catch (err) {
    status.textContent = "Request failed: " + err;
  } finally {
    btn.disabled = false;
  }
});

loadAgents(); loadTasks();
setInterval(() => { loadAgents(); loadTasks(); }, 5000);
</script>
</body>
</html>
"""
