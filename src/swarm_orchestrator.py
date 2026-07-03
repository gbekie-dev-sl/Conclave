"""Conclave v2 orchestration: System 1 -> System 1.5 -> System 2 -> System 3."""

import json
import re
import time
import logging
import threading
import numpy as np
from typing import Callable, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.agents import (
    AGENT_DISPLAY_NAMES,
    ALWAYS_SELECTED_AGENT_IDS,
    SPECIALIST_AGENT_IDS,
    create_agent,
)
from src.config import model_name
from src.core_engine import ArbitratorOutput, SwarmAgent, TaskRouterOutput, TriageOutput
from src.memory_engine import MemoryEngine

logger = logging.getLogger(__name__)

TRIAGE_MODEL = model_name("CONCLAVE_TRIAGE_MODEL", "qwen3.6-flash")
REASONING_MODEL = model_name("CONCLAVE_REASONING_MODEL", "qwen-plus")

EventSink = Optional[Callable[[Dict], None]]
ClarificationHandler = Optional[Callable[[str, str, List[str], str], str]]


def compute_text_similarity(text1: str, text2: str, memory_engine: MemoryEngine) -> float:
    """Cosine similarity between two text embeddings."""
    emb1 = memory_engine._embed_single(text1)
    emb2 = memory_engine._embed_single(text2)
    if emb1 is None or emb2 is None:
        return 1.0
    v1 = np.array(emb1, dtype=np.float32)
    v2 = np.array(emb2, dtype=np.float32)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 1.0
    return float(np.dot(v1, v2) / (n1 * n2))


def _ordered_unique(values: List[str]) -> List[str]:
    seen = set()
    output = []
    for value in values:
        if value not in seen:
            output.append(value)
            seen.add(value)
    return output


def _fallback_selected_from_triage(triage_content: Dict) -> List[str]:
    routing = triage_content.get("routing_decision", "none")
    selected: List[str] = []
    if routing in ("ml_engineer", "both"):
        selected.append("ml_engineer")
    if routing in ("infrastructure_analyst", "both"):
        selected.append("infrastructure_analyst")
    return selected + ALWAYS_SELECTED_AGENT_IDS


class SwarmOrchestrator:
    """Runtime engine for the enterprise Conclave cognitive architecture."""

    def __init__(self, memory_engine: MemoryEngine):
        self.memory_engine = memory_engine
        self.session_trace: List[Dict] = []

        self.triage_agent = SwarmAgent(
            name=AGENT_DISPLAY_NAMES["triage"],
            instructions=(
                "You are the Conclave Triage Agent (System 1: Fast Triage). "
                "Classify incoming operational reports quickly and decide whether "
                "specialized reasoning is needed.\n\n"
                "Output MUST be a JSON object with fields:\n"
                '- routing_decision (string): one of "ml_engineer", "infrastructure_analyst", "both", "none"\n'
                "- confidence_score (float): 0.0 to 1.0\n"
                "- reasoning (string): 1-2 sentences"
            ),
            tools=[],
            model=TRIAGE_MODEL,
            memory_engine=memory_engine,
            memory_injection=True,
        )
        self.task_router = create_agent("task_router", memory_engine, True)
        self.major_general = SwarmAgent(
            name="Major General",
            instructions=(
                "You are Major General, Conclave's orchestration persona and "
                "single point of contact with the user. Be concise, operational, "
                "and traceable. When resolving clarification requests, answer "
                "only from explicit context already provided. Never invent "
                "numbers, logs, capacities, prices, or environment details.\n\n"
                "For clarification resolution, output ONLY JSON with fields:\n"
                '- can_answer (boolean)\n'
                '- answer (string)\n'
                '- reasoning (string)'
            ),
            tools=[],
            model=REASONING_MODEL,
            memory_engine=memory_engine,
            memory_injection=True,
        )
        self.specialists = {
            agent_id: create_agent(agent_id, memory_engine, True)
            for agent_id in SPECIALIST_AGENT_IDS
        }
        self.deployment_engineer = create_agent("deployment_engineer", memory_engine, True)
        self.prompt_engineer = create_agent("prompt_engineer", memory_engine, True)

        self.arbitrator = SwarmAgent(
            name=AGENT_DISPLAY_NAMES["arbitrator"],
            instructions=(
                "You are a Consensus Arbitrator. You receive plans from multiple "
                "specialists and produce a single merged, actionable plan.\n\n"
                "Your merged_plan MUST begin with exactly one cognitive-path line:\n"
                "[System 2 Deliberation - N specialists engaged: Name, Name]\n\n"
                "Your job:\n"
                "1. Identify conflicts or gaps between the plans\n"
                "2. Explain how conflicts were resolved\n"
                "3. Produce a final merged markdown plan that is comprehensive and coherent\n"
                "4. Score the merged plan on coverage, feasibility, and risk_awareness (0-1)\n\n"
                "For each recommendation in your merged plan, prefix it with the contributing "
                "agent's name in bold, e.g.:\n\n"
                "**Performance Profiler:** Bottleneck identified at the OSS upload step - "
                "recommend async checkpointing with CPU offload.\n\n"
                "**Risk/Security Analyst:** This change increases blast radius on rollback - "
                "mitigation: keep the synchronous path as a feature-flagged fallback.\n\n"
                "If multiple agents agree on the same point, list all contributing agents. "
                "Never merge two agents' distinct reasoning into one unattributed line.\n\n"
                "Output a JSON object with fields:\n"
                '- merged_plan (string): the final merged plan in markdown\n'
                '- conflicts_detected (boolean)\n'
                '- conflict_resolution (string): explanation of how conflicts were resolved\n'
                '- scores (object): { "coverage": float, "feasibility": float, "risk_awareness": float }'
            ),
            tools=[],
            model=REASONING_MODEL,
            memory_engine=memory_engine,
            memory_injection=False,
        )

    def _timestamp(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _emit(self, event_sink: EventSink, event: Dict) -> None:
        if not event_sink:
            return
        event.setdefault("timestamp", self._timestamp())
        event_sink(event)

    def _chunk_callback(self, agent_id: str, event_sink: EventSink) -> Callable[[str], None]:
        def callback(chunk: str) -> None:
            self._emit(
                event_sink,
                {
                    "type": "agent_thinking",
                    "agent_id": agent_id,
                    "agent": AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                    "chunk": chunk,
                },
            )

        return callback

    def _stream_text(self, agent_id: str, text: str, event_sink: EventSink) -> None:
        if not text:
            return
        for chunk in re.findall(r"\S+\s*", text):
            self._emit(
                event_sink,
                {
                    "type": "agent_thinking",
                    "agent_id": agent_id,
                    "agent": AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                    "chunk": chunk,
                },
            )

    def _emit_agent_switch(self, event_sink: EventSink, agent_id: str, action: str, agent: str = "") -> None:
        self._emit(
            event_sink,
            {
                "type": "agent_switch",
                "agent_id": agent_id,
                "agent": agent or AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                "action": action,
            },
        )

    def _log_phase(self, phase: str, label: str, event_sink: EventSink = None) -> None:
        self.session_trace.append(
            {
                "timestamp": self._timestamp(),
                "agent": "Major General",
                "agent_id": "phase",
                "action": "phase",
                "details": {"phase": phase, "label": label},
            }
        )
        self._emit(
            event_sink,
            {
                "type": "phase",
                "phase": phase,
                "label": label,
            },
        )

    def _log_step(
        self,
        agent_id: str,
        action: str,
        details: Dict,
        agent_name: Optional[str] = None,
    ) -> None:
        self.session_trace.append(
            {
                "timestamp": self._timestamp(),
                "agent": agent_name or AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                "agent_id": agent_id,
                "action": action,
                "details": details,
            }
        )

    def _routing_summary(self, router_content: Dict, selected_agents: List[str]) -> str:
        names = self._specialist_names(selected_agents)
        rationale = router_content.get("routing_rationale") or "the task spans multiple operational concerns"
        complexity = router_content.get("complexity") or "unknown"
        return (
            f"Analyzing this: {rationale} I am involving {names}. "
            f"Routing complexity is {complexity}."
        )

    def _wrap_up_summary(self, selected_agents: List[str]) -> str:
        names = self._specialist_names(selected_agents)
        return (
            f"Here's what the team found. {names} contributed the specialist findings; "
            "I am consolidating them into the attributed final plan now."
        )

    def _extract_clarification_request(self, content: str) -> Optional[Dict]:
        if not content:
            return None
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
            text = re.sub(r"```$", "", text).strip()

        match = re.search(r"CLARIFICATION_NEEDED\s*:\s*(\{.*\})", text, flags=re.DOTALL)
        raw_json = match.group(1).strip() if match else text

        try:
            parsed = json.loads(raw_json)
        except Exception:
            return None

        if parsed.get("type") not in (None, "clarification_needed"):
            return None
        question = str(parsed.get("question", "")).strip()
        if not question:
            return None
        options = parsed.get("options") or ["I'll type it"]
        if not isinstance(options, list):
            options = ["I'll type it"]
        options = [str(option) for option in options if str(option).strip()]
        if not options:
            options = ["I'll type it"]
        return {"question": question, "options": options[:6]}

    def _attempt_major_general_answer(
        self,
        agent_id: str,
        question: str,
        options: List[str],
        context: str,
        event_sink: EventSink,
    ) -> Optional[str]:
        prompt = (
            "A specialist needs clarification before continuing.\n\n"
            f"Specialist: {AGENT_DISPLAY_NAMES.get(agent_id, agent_id)}\n"
            f"Question: {question}\n"
            f"Options: {json.dumps(options)}\n\n"
            "Context already available:\n"
            f"{context}\n\n"
            "Answer only if the exact answer is explicit in the context. If the answer "
            "requires inference, a guess, vendor lookup, or a new number, set can_answer to false."
        )
        result = self.major_general.run_json_stream(prompt, task_context=context)
        content = result.get("content", {})
        if result.get("error") or not isinstance(content, dict):
            return None
        if content.get("can_answer") and str(content.get("answer", "")).strip():
            answer = str(content["answer"]).strip()
            self._stream_text(
                "major_general",
                f"I can answer {AGENT_DISPLAY_NAMES.get(agent_id, agent_id)} from the task context: {answer}\n",
                event_sink,
            )
            return answer
        return None

    def _resolve_clarification(
        self,
        agent_id: str,
        request: Dict,
        report: str,
        completed_plans: Dict[str, Dict],
        event_sink: EventSink,
        clarification_handler: ClarificationHandler,
    ) -> str:
        question = request["question"]
        options = request["options"]
        completed_context = "\n\n".join(
            f"{AGENT_DISPLAY_NAMES.get(plan_agent_id, plan_agent_id)}:\n{plan.get('content', '')}"
            for plan_agent_id, plan in completed_plans.items()
        )
        context = f"Original task:\n{report}\n\nCompleted findings so far:\n{completed_context or '[none yet]'}"
        answer = self._attempt_major_general_answer(agent_id, question, options, context, event_sink)
        if answer:
            return answer

        self._stream_text(
            "major_general",
            f"{AGENT_DISPLAY_NAMES.get(agent_id, agent_id)} needs one clarification before proceeding: {question}\n",
            event_sink,
        )
        if clarification_handler:
            answer = clarification_handler(agent_id, question, options, context)
            self._stream_text(
                "major_general",
                f"Received clarification for {AGENT_DISPLAY_NAMES.get(agent_id, agent_id)}; resuming that thread.\n",
                event_sink,
            )
            return answer
        return (
            "No clarification channel is available. Continue with an explicit, unverified "
            "assumption and label it clearly."
        )

    def _normalize_selected_agents(self, selected_agents: List[str]) -> List[str]:
        allowed = set(SPECIALIST_AGENT_IDS)
        selected = [agent_id for agent_id in selected_agents if agent_id in allowed]
        selected.extend(ALWAYS_SELECTED_AGENT_IDS)
        return _ordered_unique(selected)

    def _specialist_names(self, selected_agents: List[str]) -> str:
        return ", ".join(AGENT_DISPLAY_NAMES.get(agent_id, agent_id) for agent_id in selected_agents)

    def _fallback_plan_header(self, selected_agents: List[str]) -> str:
        return (
            f"[System 2 Deliberation - {len(selected_agents)} specialists engaged: "
            f"{self._specialist_names(selected_agents)}]"
        )

    def run_swarm(
        self,
        report: str,
        memory_injected: Optional[List[Dict]] = None,
        event_sink: EventSink = None,
        clarification_handler: ClarificationHandler = None,
    ) -> Dict:
        self.session_trace = []
        start_time = time.time()

        self._log_phase("System 1", "Fast Triage", event_sink)
        logger.info("System 1: Triage classification")
        self._emit_agent_switch(event_sink, "triage", "classify")
        triage_result = self.triage_agent.run_json_stream(
            user_message=report,
            task_context=report,
            pydantic_model=TriageOutput,
        )
        self._log_step("triage", "classify", triage_result)
        triage_content = triage_result.get("content", {})

        self._log_phase("System 1.5", "Task Routing", event_sink)
        router_prompt = (
            "Operational report:\n"
            f"{report}\n\n"
            "Triage output:\n"
            f"{json.dumps(triage_content, indent=2)}\n\n"
            "Select the System 2 specialists that should engage."
        )
        self._emit_agent_switch(event_sink, "task_router", "route")
        router_result = self.task_router.run_json_stream(
            user_message=router_prompt,
            task_context=report,
            pydantic_model=TaskRouterOutput,
        )
        self._log_step("task_router", "route", router_result)

        if router_result.get("error"):
            selected_agents = self._normalize_selected_agents(_fallback_selected_from_triage(triage_content))
        else:
            selected_agents = self._normalize_selected_agents(
                router_result.get("content", {}).get("selected_agents", [])
            )

        if not selected_agents:
            selected_agents = self._normalize_selected_agents(_fallback_selected_from_triage(triage_content))

        self._stream_text(
            "major_general",
            self._routing_summary(router_result.get("content", {}), selected_agents) + "\n",
            event_sink,
        )

        self._log_phase("System 2", "Specialist Deliberation", event_sink)
        plans: Dict[str, Dict] = {}
        plans_lock = threading.Lock()

        def run_agent(agent_id: str, agent: SwarmAgent) -> Dict:
            self._emit_agent_switch(event_sink, agent_id, "generate_plan")
            result = agent.run_stream(
                report,
                task_context=report,
                chunk_callback=self._chunk_callback(agent_id, event_sink),
            )
            clarification = self._extract_clarification_request(result.get("content", ""))
            if clarification:
                with plans_lock:
                    completed_snapshot = dict(plans)
                answer = self._resolve_clarification(
                    agent_id,
                    clarification,
                    report,
                    completed_snapshot,
                    event_sink,
                    clarification_handler,
                )
                conversation = [
                    {"role": "assistant", "content": result.get("content", "")},
                    {
                        "role": "user",
                        "content": (
                            f"Clarification answer: {answer}\n\n"
                            "Continue from the paused point. Produce your remediation plan. "
                            "If the answer is a timeout fallback, label the assumption explicitly."
                        ),
                    },
                ]
                result = agent.run_stream(
                    "Continue with the remediation plan using the clarification answer.",
                    task_context=report,
                    conversation=conversation,
                    chunk_callback=self._chunk_callback(agent_id, event_sink),
                )
                result["clarification_answer"] = answer
                result["clarification_request"] = clarification
            return result

        max_workers = max(1, len(selected_agents))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_agent = {
                executor.submit(run_agent, agent_id, self.specialists[agent_id]): agent_id
                for agent_id in selected_agents
                if agent_id in self.specialists
            }
            for fut in as_completed(future_to_agent):
                agent_id = future_to_agent[fut]
                try:
                    plan = fut.result()
                except Exception as exc:
                    plan = {
                        "agent": AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                        "content": f"[ERROR: {exc}]",
                        "latency_seconds": 0.0,
                        "error": str(exc),
                    }
                with plans_lock:
                    plans[agent_id] = plan
                self._log_step(
                    agent_id,
                    "generate_plan",
                    plan,
                    agent_name=plan.get("agent") or AGENT_DISPLAY_NAMES.get(agent_id, agent_id),
                )

        debate_triggered = False
        if "ml_engineer" in plans and "infrastructure_analyst" in plans:
            ml_text = plans["ml_engineer"].get("content", "")
            infra_text = plans["infrastructure_analyst"].get("content", "")
            similarity = compute_text_similarity(ml_text, infra_text, self.memory_engine)
            dissimilarity = 1.0 - similarity
            if dissimilarity > 0.3:
                logger.info("Debate Lock triggered (dissimilarity=%.2f)", dissimilarity)
                debate_triggered = True
                self._emit_agent_switch(event_sink, "ml_engineer", "rebuttal")
                ml_rebuttal = self.specialists["ml_engineer"].run_stream(
                    user_message=(
                        f"Another specialist produced this plan:\n\n{infra_text}\n\n"
                        "Identify exactly ONE fatal flaw or unstated assumption in their plan. "
                        "Then revise your own plan to address it. Output the revised plan."
                    ),
                    task_context=report,
                    chunk_callback=self._chunk_callback("ml_engineer", event_sink),
                )
                self._emit_agent_switch(event_sink, "infrastructure_analyst", "rebuttal")
                infra_rebuttal = self.specialists["infrastructure_analyst"].run_stream(
                    user_message=(
                        f"Another specialist produced this plan:\n\n{ml_text}\n\n"
                        "Identify exactly ONE fatal flaw or unstated assumption in their plan. "
                        "Then revise your own plan to address it. Output the revised plan."
                    ),
                    task_context=report,
                    chunk_callback=self._chunk_callback("infrastructure_analyst", event_sink),
                )
                self._log_step("ml_engineer", "rebuttal", ml_rebuttal)
                self._log_step("infrastructure_analyst", "rebuttal", infra_rebuttal)
                plans["ml_engineer"] = ml_rebuttal
                plans["infrastructure_analyst"] = infra_rebuttal

        arbitrator_input = (
            f"Original report:\n{report}\n\n"
            f"Selected specialists ({len(selected_agents)}): {self._specialist_names(selected_agents)}\n\n"
        )
        for agent_id, plan in plans.items():
            arbitrator_input += (
                f"## Plan from {AGENT_DISPLAY_NAMES.get(agent_id, agent_id)}:\n"
                f"{plan.get('content', '')}\n\n"
            )
        arbitrator_input += (
            "Merge these into one coherent plan. Include the required cognitive-path header "
            "as the first line of merged_plan. Preserve bold per-agent attribution on every recommendation."
        )

        self._emit_agent_switch(event_sink, "arbitrator", "arbitrate")
        arb_result = self.arbitrator.run_json_stream(
            user_message=arbitrator_input,
            task_context=report,
            pydantic_model=ArbitratorOutput,
        )
        self._log_step("arbitrator", "arbitrate", arb_result)

        merged_plan = arb_result.get("content", {}).get("merged_plan", "")
        if not merged_plan:
            merged_plan = self._fallback_plan_header(selected_agents) + "\n\n" + "\n\n---\n\n".join(
                plan.get("content", "") for plan in plans.values()
            )
        elif not merged_plan.lstrip().startswith("[System 2 Deliberation"):
            merged_plan = self._fallback_plan_header(selected_agents) + "\n\n" + merged_plan

        self._log_phase("System 3", "Deployment & Refinement", event_sink)
        self._emit_agent_switch(event_sink, "deployment_engineer", "generate_artifacts")
        deployment_result = self.deployment_engineer.run_stream(
            user_message=(
                "Finalized remediation plan:\n\n"
                f"{merged_plan}\n\n"
                "Convert this into deployment-ready artifacts only. Preserve every bold "
                "agent attribution prefix from the plan so ownership remains traceable."
            ),
            task_context=report,
            chunk_callback=self._chunk_callback("deployment_engineer", event_sink),
        )
        self._log_step("deployment_engineer", "generate_artifacts", deployment_result)
        deployment_artifacts = deployment_result.get("content") or merged_plan

        self._emit_agent_switch(event_sink, "prompt_engineer", "refine_output")
        prompt_result = self.prompt_engineer.run_stream(
            user_message=(
                "Deployment artifacts to refine:\n\n"
                f"{deployment_artifacts}\n\n"
                "Return the refined production-ready artifacts. Preserve every bold "
                "agent attribution prefix exactly."
            ),
            task_context=report,
            chunk_callback=self._chunk_callback("prompt_engineer", event_sink),
        )
        self._log_step("prompt_engineer", "refine_output", prompt_result)
        final_plan = prompt_result.get("content") or deployment_artifacts

        self._stream_text("major_general", self._wrap_up_summary(selected_agents) + "\n", event_sink)

        agents_used = [
            "triage",
            "task_router",
            *selected_agents,
            "arbitrator",
            "deployment_engineer",
            "prompt_engineer",
        ]

        return {
            "plan": final_plan,
            "agents_used": agents_used,
            "selected_agents": selected_agents,
            "routing_rationale": router_result.get("content", {}).get("routing_rationale", ""),
            "routing_complexity": router_result.get("content", {}).get("complexity", ""),
            "trace": self.session_trace,
            "arbitration_scores": arb_result.get("content", {}).get("scores", {}),
            "memory_injected": memory_injected or [],
            "debate_lock": debate_triggered,
            "arbitrated_plan": merged_plan,
            "deployment_artifacts": deployment_artifacts,
            "final_plan": final_plan,
            "session_trace": self.session_trace,
            "total_latency": time.time() - start_time,
            "debate_triggered": debate_triggered,
        }

    def execute_self_learning_loop(self, session_result: Dict) -> Optional[str]:
        """Extract a lesson from the completed session and persist it."""
        trace_text = json.dumps(self.session_trace, indent=2)
        final_plan = session_result.get("final_plan", "")
        scenario = session_result.get("scenario", "unknown")

        prompt = (
            "You are a Meta-Cognitive Reflector. Review the session trace and final plan. "
            "Extract ONE key operational or architectural lesson that would improve future "
            "handling of similar problems.\n\n"
            f"Session Trace:\n{trace_text}\n\n"
            f"Final Plan:\n{final_plan}\n\n"
            "Output ONLY a JSON object with:\n"
            '- lesson_id: auto-generated string\n'
            '- lesson_text: concise, actionable lesson (1-2 sentences)\n'
            '- category: one of "architecture", "operational", "performance"\n'
            '- confidence_score: float 0-1 indicating how universal this lesson is'
        )

        reflector = SwarmAgent(
            name="Meta-Cognitive Reflector",
            instructions="You are a meta-cognitive reflection agent. Distill session outcomes into concise, actionable lessons.",
            tools=[],
            model=REASONING_MODEL,
            memory_engine=None,
            memory_injection=False,
        )

        result = reflector.run_json(prompt, pydantic_model=None)
        if "error" in result:
            logger.error("Self-learning loop failed: %s", result["error"])
            return None

        lesson_data = result.get("content", {})
        if not isinstance(lesson_data, dict) or "lesson_text" not in lesson_data:
            logger.error("Self-learning loop produced invalid lesson structure")
            return None

        lesson_id = self.memory_engine.add_lesson(
            lesson_text=lesson_data.get("lesson_text", ""),
            category=lesson_data.get("category", "operational"),
            confidence_score=lesson_data.get("confidence_score", 0.5),
            source_scenario=scenario,
        )
        logger.info("Self-learning loop added lesson %s", lesson_id)
        return lesson_id
