"""Conclave Web Server — FastAPI + SSE streaming frontend integration."""

import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from typing import Dict, List, Optional

from fastapi import Request
from fastapi.exceptions import RequestValidationError
# Load .env before anything else
from dotenv import load_dotenv

project_root = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(project_root, ".env")
if os.path.exists(env_path):
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

sys.path.insert(0, project_root)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agents import AGENT_DISPLAY_NAMES
from src.config import get_dashscope_config, load_project_env, model_name
from src.demo_data import build_demo_result
from src.memory_engine import MemoryEngine
from src.swarm_orchestrator import SwarmOrchestrator

load_project_env()

app = FastAPI(title="Conclave", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Return a streaming error response instead of JSON
    return _error_stream(f"Invalid request: {str(exc)}")


frontend_path = os.path.join(project_root, "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

SCENARIOS = {
    "multi_domain": (
        "Distributed training job (PyTorch FSDP, 8 nodes) fails consistently at epoch 47 "
        "with NCCL timeout errors. Checkpoint sync to Alibaba Cloud OSS begins at 14:00 UTC "
        "and encounters 400-600ms latency spikes during afternoon peak. Rack power budget: 15kW. "
        "Database: PostgreSQL 14 with 200ms p99. The fix last month involved increasing NCCL_TIMEOUT "
        "but that masked the root cause."
    ),
    "infra_only": (
        "Kubernetes cluster autoscaler fails to scale GPU nodes during inference traffic spikes. "
        "No ML pipeline involved. Pure infrastructure scheduling problem."
    ),
    "ml_only": (
        "Model drift detection pipeline produces false positives after weekly data refresh. "
        "No infrastructure issues. Pure ML monitoring problem."
    ),
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class RunRequest(BaseModel):
    scenario: str
    demo: bool = False


class TaskRequest(BaseModel):
    task: str
    demo: bool = False


class ClarifyRequest(BaseModel):
    agent_id: str
    answer: str
    run_id: Optional[str] = None


CLARIFICATION_TIMEOUT_SECONDS = 180
RUN_STATES: Dict[str, "RunSession"] = {}
RUN_STATES_LOCK = threading.Lock()


class ClarificationWaiter:
    def __init__(self, question: str, options: List[str], context: str):
        self.question = question
        self.options = options
        self.context = context
        self.answer: Optional[str] = None
        self.event = threading.Event()
        self.created_at = time.time()


class RunSession:
    def __init__(self, run_id: str, event_queue: queue.Queue):
        self.run_id = run_id
        self.event_queue = event_queue
        self.pending: Dict[str, ClarificationWaiter] = {}
        self.lock = threading.Lock()

    def emit(self, event: Dict) -> None:
        event.setdefault("run_id", self.run_id)
        self.event_queue.put(event)

    def request_clarification(
        self,
        agent_id: str,
        question: str,
        options: List[str],
        context: str,
    ) -> str:
        waiter = ClarificationWaiter(question, options, context)
        with self.lock:
            self.pending[agent_id] = waiter

        self.emit(
            {
                "type": "clarification_needed",
                "agent_id": agent_id,
                "agent": AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                "question": question,
                "options": options,
            }
        )

        answered = waiter.event.wait(CLARIFICATION_TIMEOUT_SECONDS)
        with self.lock:
            self.pending.pop(agent_id, None)

        if answered and waiter.answer:
            return waiter.answer

        self.emit(
            {
                "type": "warning",
                "message": (
                    f"Clarification for {AGENT_DISPLAY_NAMES.get(agent_id, agent_id)} timed out; "
                    "the agent will continue with an explicit unverified assumption."
                ),
            }
        )
        return (
            "No user answer received within 3 minutes. Continue with an explicit, "
            "unverified assumption and label it clearly."
        )

    def provide_clarification(self, agent_id: str, answer: str) -> bool:
        with self.lock:
            waiter = self.pending.get(agent_id)
            if not waiter:
                return False
            waiter.answer = answer.strip()
            waiter.event.set()
            return True


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>Conclave</h1><p>Frontend not found.</p>")


@app.get("/api/scenarios")
async def get_scenarios():
    return {"scenarios": list(SCENARIOS.keys())}


@app.get("/api/config")
async def get_config():
    config = get_dashscope_config()
    return {
        "api_key_configured": config.api_key_configured,
        "base_url": config.base_url,
        "warnings": config.warnings,
        "models": {
            "triage": model_name("CONCLAVE_TRIAGE_MODEL", "qwen3.6-flash"),
            "reasoning": model_name("CONCLAVE_REASONING_MODEL", "qwen-plus"),
            "embedding": model_name("CONCLAVE_EMBEDDING_MODEL", "text-embedding-v4"),
        },
    }


@app.get("/health")
async def health():
    config = get_dashscope_config()
    return {
        "status": "ok",
        "service": "conclave",
        "version": app.version,
        "api_key_configured": config.api_key_configured,
        "qwen_base_url": config.base_url,
    }


@app.get("/api/benchmark")
async def get_benchmark():
    bench_path = os.path.join(project_root, "benchmark_results.json")
    if os.path.exists(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"error": "benchmark_results.json not found"}


def _infer_demo_scenario(task: str) -> str:
    lowered = task.lower()
    has_ml = any(term in lowered for term in ("model", "training", "drift", "loss", "checkpoint", "fsdp", "nccl"))
    has_infra = any(term in lowered for term in ("kubernetes", "autoscaler", "gpu node", "network", "oss", "postgres", "latency"))
    if has_ml and not has_infra:
        return "ml_only"
    if has_infra and not has_ml:
        return "infra_only"
    return "multi_domain"


def _stream_text(agent_id: str, text: str, session: RunSession, delay_seconds: float = 0.0) -> None:
    for chunk in text.split(" "):
        suffix = " " if chunk else ""
        session.emit(
            {
                "type": "agent_thinking",
                "agent_id": agent_id,
                "agent": AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                "chunk": chunk + suffix,
            }
        )
        if delay_seconds:
            time.sleep(delay_seconds)


def _emit_demo_activity(result: Dict, session: RunSession) -> None:
    selected_agents = result.get("selected_agents", [])
    names = ", ".join(AGENT_DISPLAY_NAMES.get(agent_id, agent_id) for agent_id in selected_agents)
    session.emit({"type": "phase", "phase": "System 1", "label": "Fast Triage"})
    session.emit({"type": "agent_switch", "agent_id": "triage", "agent": AGENT_DISPLAY_NAMES["triage"], "action": "classify"})
    session.emit({"type": "phase", "phase": "System 1.5", "label": "Task Routing"})
    session.emit({"type": "agent_switch", "agent_id": "task_router", "agent": AGENT_DISPLAY_NAMES["task_router"], "action": "route"})
    _stream_text(
        "major_general",
        f"Analyzing this: {result.get('routing_rationale', 'routing complete')} I am involving {names}.\n",
        session,
        delay_seconds=0.01,
    )
    session.emit({"type": "phase", "phase": "System 2", "label": "Specialist Deliberation"})
    for agent_id in selected_agents:
        session.emit(
            {
                "type": "agent_switch",
                "agent_id": agent_id,
                "agent": AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                "action": "generate_plan",
            }
        )
        _stream_text(
            agent_id,
            f"{AGENT_DISPLAY_NAMES.get(agent_id, agent_id)} is contributing the synthetic demo findings for this route.\n",
            session,
            delay_seconds=0.005,
        )
    session.emit({"type": "agent_switch", "agent_id": "arbitrator", "agent": AGENT_DISPLAY_NAMES["arbitrator"], "action": "arbitrate"})
    session.emit({"type": "phase", "phase": "System 3", "label": "Deployment & Refinement"})
    session.emit({"type": "agent_switch", "agent_id": "deployment_engineer", "agent": AGENT_DISPLAY_NAMES["deployment_engineer"], "action": "generate_artifacts"})
    session.emit({"type": "agent_switch", "agent_id": "prompt_engineer", "agent": AGENT_DISPLAY_NAMES["prompt_engineer"], "action": "refine_output"})
    _stream_text("major_general", "Here's what the team found. The attributed plan is ready.\n", session, delay_seconds=0.01)


def _strip_markdown_label(value: str) -> str:
    cleaned = re.sub(r"`([^`]+)`", r"\1", value or "")
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"^\s*\d+[\).:-]\s*", "", cleaned).strip()
    return cleaned or "Artifact"


def _infer_artifact_owner(title: str, body: str) -> str:
    owner_match = re.search(r"\*\*([^:*]{2,80}):\*\*", body)
    if owner_match:
        return owner_match.group(1).strip()

    lowered = f"{title}\n{body}".lower()
    if any(
        term in lowered
        for term in (
            "runbook",
            "terraform",
            "helm",
            "rollback",
            "deployment",
            "ci/cd",
            "checkpoint",
            "postgresql",
            "rds",
            "bash",
            "python",
            "hcl",
            "grafana",
            "prometheus",
            "ossutil",
            "fsdp",
        )
    ):
        return AGENT_DISPLAY_NAMES["deployment_engineer"]
    title_lowered = title.lower()
    if any(term in title_lowered for term in ("prompt", "instruction", "template", "editor")):
        return AGENT_DISPLAY_NAMES["prompt_engineer"]
    return "Major General"


def _extract_artifacts_from_plan(plan_text: str) -> List[Dict[str, str]]:
    text = (plan_text or "").strip()
    if not text:
        return []

    headings = []
    lines = text.splitlines()
    offset = 0
    in_fence = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            offset += len(line) + 1
            continue

        match = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if match and not in_fence:
            headings.append(
                {
                    "level": len(match.group(1)),
                    "title": _strip_markdown_label(match.group(2)),
                    "start": offset,
                    "line": line,
                }
            )
        offset += len(line) + 1

    if not headings:
        return [{"title": "Final Plan", "owner": "Major General", "body": text}]

    preferred_level = 2 if any(h["level"] == 2 for h in headings) else min(h["level"] for h in headings)
    selected = [h for h in headings if h["level"] == preferred_level]
    artifacts: List[Dict[str, str]] = []

    for index, heading in enumerate(selected):
        next_start = len(text)
        for candidate in headings:
            if candidate["start"] > heading["start"] and candidate["level"] <= heading["level"]:
                next_start = candidate["start"]
                break
        body = text[heading["start"]:next_start].strip()
        if not body or body == heading["line"]:
            continue
        title = heading["title"]
        artifacts.append(
            {
                "title": title,
                "owner": _infer_artifact_owner(title, body),
                "body": body,
            }
        )
        if len(artifacts) >= 16:
            break

    if not artifacts:
        artifacts.append({"title": "Final Plan", "owner": "Major General", "body": text})
    return artifacts


def _run_report_stream(report: str, demo: bool, scenario_name: Optional[str] = None) -> StreamingResponse:
    run_id = uuid.uuid4().hex
    event_queue = queue.Queue()
    session = RunSession(run_id, event_queue)
    with RUN_STATES_LOCK:
        RUN_STATES[run_id] = session

    def run_in_thread():
        try:
            session.emit({"type": "run_started", "run_id": run_id})
            config = get_dashscope_config()
            if not demo and not config.api_key_configured:
                session.emit({
                    "type": "error",
                    "message": (
                        "DASHSCOPE_API_KEY is not configured. Enable demo mode "
                        "or set a Qwen Cloud API key in .env for live runs."
                    ),
                })
                session.emit({"type": "done"})
                return

            for warning in config.warnings:
                session.emit({"type": "warning", "message": warning})

            memory = MemoryEngine(enable_api=not demo)

            # Memory retrieval
            session.emit({"type": "status", "message": "Loading memory..."})
            relevant = memory.retrieve_relevant(report, top_k=3)
            if relevant:
                for lesson in relevant:
                    session.emit({
                        "type": "memory_injected",
                        "lesson": {
                            "lesson_id": lesson["lesson_id"],
                            "lesson_text": lesson["lesson_text"],
                            "category": lesson["category"],
                            "similarity": lesson.get("similarity_score", 0.0),
                        }
                    })

            if demo:
                demo_scenario = scenario_name or _infer_demo_scenario(report)
                session.emit({"type": "status", "message": f"Running synthetic demo swarm ({demo_scenario})..."})
                result = build_demo_result(demo_scenario, memory_injected=relevant)
                result["input_task"] = report
                _emit_demo_activity(result, session)
            else:
                session.emit({"type": "status", "message": "Running live Qwen Cloud swarm..."})
                orchestrator = SwarmOrchestrator(memory)
                result = orchestrator.run_swarm(
                    report,
                    memory_injected=relevant,
                    event_sink=session.emit,
                    clarification_handler=session.request_clarification,
                )
            result.setdefault("plan", result.get("final_plan", ""))
            result.setdefault("trace", result.get("session_trace", []))
            result.setdefault("arbitration_scores", {})
            result.setdefault("memory_injected", relevant)
            result.setdefault("debate_lock", result.get("debate_triggered", False))
            result.setdefault(
                "artifacts",
                _extract_artifacts_from_plan(
                    result.get("deployment_artifacts") or result.get("final_plan") or result.get("plan", "")
                ),
            )

            # Final result
            session.emit({"type": "result", "data": result})
            session.emit({"type": "done"})

        except Exception as exc:
            session.emit({"type": "error", "message": str(exc)})
            session.emit({"type": "done"})
        finally:
            with RUN_STATES_LOCK:
                RUN_STATES.pop(run_id, None)

    thread = threading.Thread(target=run_in_thread, daemon=True)
    thread.start()

    def event_stream():
        while True:
            try:
                event = event_queue.get(timeout=1)
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") == "done":
                    break
            except queue.Empty:
                yield f"data: {json.dumps({'type': 'heartbeat', 'run_id': run_id})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
    )


def _error_stream(message: str) -> StreamingResponse:
    def event_stream():
        yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/task")
async def run_task(req: TaskRequest):
    task = req.task.strip()
    if not task:
        return _error_stream("Task cannot be empty.")
    return _run_report_stream(task, req.demo)


@app.post("/api/run")
async def run_scenario(req: RunRequest):
    scenario = req.scenario
    if scenario not in SCENARIOS:
        return _error_stream(f"Unknown scenario: {scenario}")
    return _run_report_stream(SCENARIOS[scenario], req.demo, scenario_name=scenario)


@app.post("/api/clarify")
async def clarify(req: ClarifyRequest):
    answer = req.answer.strip()
    if not answer:
        return {"ok": False, "error": "Clarification answer cannot be empty."}

    session: Optional[RunSession] = None
    with RUN_STATES_LOCK:
        if req.run_id:
            session = RUN_STATES.get(req.run_id)
        else:
            for candidate in RUN_STATES.values():
                with candidate.lock:
                    if req.agent_id in candidate.pending:
                        session = candidate
                        break

    if not session:
        return {"ok": False, "error": "No active run is waiting for that clarification."}

    if not session.provide_clarification(req.agent_id, answer):
        return {"ok": False, "error": "That agent is not waiting for clarification."}
    session.emit(
        {
            "type": "status",
            "message": f"Clarification received for {AGENT_DISPLAY_NAMES.get(req.agent_id, req.agent_id)}.",
        }
    )
    return {"ok": True, "run_id": session.run_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
