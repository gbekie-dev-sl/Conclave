"""Conclave: SwarmAgent primitives, handoff routing, and resilient LLM calling."""

import os
import json
import time
import logging
from typing import Callable, List, Dict, Optional, Any
from openai import OpenAI
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv
from src.config import get_dashscope_config, load_project_env

# ---------------------------------------------------------------------------
# Explicitly load .env from project root before anything else
# ---------------------------------------------------------------------------
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env_path = load_project_env()

from src.memory_engine import MemoryEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic output guards
# ---------------------------------------------------------------------------
class TriageOutput(BaseModel):
    routing_decision: str
    confidence_score: float
    reasoning: str


class PlanOutput(BaseModel):
    plan: str
    reasoning: str


class ArbitratorOutput(BaseModel):
    merged_plan: str
    conflicts_detected: bool
    conflict_resolution: str
    scores: Dict[str, float]


class TaskRouterOutput(BaseModel):
    selected_agents: List[str]
    routing_rationale: str
    complexity: str


class ReflectionOutput(BaseModel):
    lesson_id: str
    lesson_text: str
    category: str
    confidence_score: float


ChunkCallback = Optional[Callable[[str], None]]


# ---------------------------------------------------------------------------
# SwarmAgent
# ---------------------------------------------------------------------------
class SwarmAgent:
    """Generic agent archetype with memory injection and resilient API calling."""

    def __init__(
        self,
        name: str,
        instructions: str,
        tools: list,
        model: str = "qwen-plus",
        memory_engine: Optional[MemoryEngine] = None,
        memory_injection: bool = True,
    ):
        self.name = name
        self.instructions = instructions
        self.tools = tools
        self.model = model
        self.memory_engine = memory_engine
        self.memory_injection = memory_injection

        config = get_dashscope_config()
        for warning in config.warnings:
            logger.warning(warning)
        self.client = (
            OpenAI(api_key=config.api_key, base_url=config.base_url)
            if config.api_key
            else None
        )

    # -- internal helpers ----------------------------------------------------

    def _build_system_prompt(self, task_context: str = "") -> str:
        system = self.instructions
        if self.memory_injection and self.memory_engine and task_context:
            relevant = self.memory_engine.retrieve_relevant(task_context, top_k=3)
            if relevant:
                memory_block = self.memory_engine.format_for_prompt(relevant)
                system = f"{system}\n\n{memory_block}"
        return system

    def _call_with_retry(
        self,
        messages: List[Dict],
        tools: Optional[List] = None,
        response_format: Optional[Dict] = None,
        max_retries: int = 3,
    ) -> Any:
        if not self.client:
            raise RuntimeError("OpenAI client not initialized. Check DASHSCOPE_API_KEY.")

        for attempt in range(max_retries):
            try:
                kwargs = {"model": self.model, "messages": messages}
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                if response_format:
                    kwargs["response_format"] = response_format
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                if attempt == max_retries - 1:
                    logger.error("API call exhausted after %d attempts: %s", max_retries, exc)
                    raise
                wait = 2 ** attempt
                logger.warning(
                    "API call failed (attempt %d), retrying in %ds: %s", attempt + 1, wait, exc
                )
                time.sleep(wait)

    def _call_stream_with_retry(
        self,
        messages: List[Dict],
        tools: Optional[List] = None,
        response_format: Optional[Dict] = None,
        chunk_callback: ChunkCallback = None,
        max_retries: int = 3,
    ) -> str:
        if not self.client:
            raise RuntimeError("OpenAI client not initialized. Check DASHSCOPE_API_KEY.")

        for attempt in range(max_retries):
            chunks: List[str] = []
            emitted = False
            try:
                kwargs = {"model": self.model, "messages": messages, "stream": True}
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                if response_format:
                    kwargs["response_format"] = response_format

                stream = self.client.chat.completions.create(**kwargs)
                for part in stream:
                    if not getattr(part, "choices", None):
                        continue
                    delta = getattr(part.choices[0], "delta", None)
                    content = getattr(delta, "content", None)
                    if content is None and isinstance(delta, dict):
                        content = delta.get("content")
                    if not content:
                        continue
                    emitted = True
                    chunks.append(content)
                    if chunk_callback:
                        chunk_callback(content)
                return "".join(chunks)
            except Exception as exc:
                if attempt == max_retries - 1:
                    logger.error("Streaming API call exhausted after %d attempts: %s", max_retries, exc)
                    raise
                wait = 2 ** attempt
                logger.warning(
                    "Streaming API call failed (attempt %d), retrying in %ds: %s",
                    attempt + 1,
                    wait,
                    exc,
                )
                if emitted and chunk_callback:
                    chunk_callback("\n[stream interrupted; retrying]\n")
                time.sleep(wait)

    # -- public interfaces ---------------------------------------------------

    def run(
        self,
        user_message: str,
        task_context: str = "",
        conversation: Optional[List[Dict]] = None,
    ) -> Dict:
        system = self._build_system_prompt(task_context)
        messages = [{"role": "system", "content": system}]
        if conversation:
            messages.extend(conversation)
        messages.append({"role": "user", "content": user_message})

        start = time.time()
        try:
            resp = self._call_with_retry(
                messages, tools=self.tools if self.tools else None
            )
            latency = time.time() - start
            return {
                "agent": self.name,
                "latency_seconds": latency,
                "content": resp.choices[0].message.content,
                "tool_calls": resp.choices[0].message.tool_calls,
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        except Exception as exc:
            return {
                "agent": self.name,
                "latency_seconds": time.time() - start,
                "content": f"[ERROR: {exc}]",
                "tool_calls": None,
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "error": str(exc),
            }

    def run_stream(
        self,
        user_message: str,
        task_context: str = "",
        conversation: Optional[List[Dict]] = None,
        chunk_callback: ChunkCallback = None,
    ) -> Dict:
        system = self._build_system_prompt(task_context)
        messages = [{"role": "system", "content": system}]
        if conversation:
            messages.extend(conversation)
        messages.append({"role": "user", "content": user_message})

        start = time.time()
        try:
            content = self._call_stream_with_retry(
                messages,
                tools=self.tools if self.tools else None,
                chunk_callback=chunk_callback,
            )
            latency = time.time() - start
            return {
                "agent": self.name,
                "latency_seconds": latency,
                "content": content,
                "tool_calls": None,
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        except Exception as exc:
            return {
                "agent": self.name,
                "latency_seconds": time.time() - start,
                "content": f"[ERROR: {exc}]",
                "tool_calls": None,
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "error": str(exc),
            }

    def run_json(
        self,
        user_message: str,
        task_context: str = "",
        pydantic_model: Optional[type] = None,
    ) -> Dict:
        system = self._build_system_prompt(task_context)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]

        start = time.time()
        raw_content = None

        try:
            resp = self._call_with_retry(
                messages, response_format={"type": "json_object"}
            )
            raw_content = resp.choices[0].message.content
            parsed = json.loads(raw_content)
            if pydantic_model:
                parsed_model = pydantic_model(**parsed)
                parsed = (
                    parsed_model.model_dump()
                    if hasattr(parsed_model, "model_dump")
                    else parsed_model.dict()
                )
            return {
                "agent": self.name,
                "latency_seconds": time.time() - start,
                "content": parsed,
                "raw": raw_content,
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        except json.JSONDecodeError as exc:
            logger.warning("JSON parse failed, retrying with stricter prompt: %s", exc)
            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That was not valid JSON. Output ONLY a valid JSON object, "
                        "no markdown, no prose, no code blocks."
                    ),
                }
            )
            try:
                resp = self._call_with_retry(
                    messages, response_format={"type": "json_object"}
                )
                raw_content = resp.choices[0].message.content
                parsed = json.loads(raw_content)
                if pydantic_model:
                    parsed_model = pydantic_model(**parsed)
                    parsed = (
                        parsed_model.model_dump()
                        if hasattr(parsed_model, "model_dump")
                        else parsed_model.dict()
                    )
                return {
                    "agent": self.name,
                    "latency_seconds": time.time() - start,
                    "content": parsed,
                    "raw": raw_content,
                    "model": self.model,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            except Exception as exc2:
                return {
                    "agent": self.name,
                    "latency_seconds": time.time() - start,
                    "content": {},
                    "raw": raw_content,
                    "error": str(exc2),
                    "model": self.model,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
        except Exception as exc:
            return {
                "agent": self.name,
                "latency_seconds": time.time() - start,
                "content": {},
                "raw": raw_content,
                "error": str(exc),
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

    def run_json_stream(
        self,
        user_message: str,
        task_context: str = "",
        pydantic_model: Optional[type] = None,
        chunk_callback: ChunkCallback = None,
    ) -> Dict:
        system = self._build_system_prompt(task_context)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]

        start = time.time()
        raw_content = None

        try:
            raw_content = self._call_stream_with_retry(
                messages,
                response_format={"type": "json_object"},
                chunk_callback=chunk_callback,
            )
            parsed = json.loads(raw_content)
            if pydantic_model:
                parsed_model = pydantic_model(**parsed)
                parsed = (
                    parsed_model.model_dump()
                    if hasattr(parsed_model, "model_dump")
                    else parsed_model.dict()
                )
            return {
                "agent": self.name,
                "latency_seconds": time.time() - start,
                "content": parsed,
                "raw": raw_content,
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        except json.JSONDecodeError as exc:
            logger.warning("Streaming JSON parse failed, retrying with stricter prompt: %s", exc)
            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That was not valid JSON. Output ONLY a valid JSON object, "
                        "no markdown, no prose, no code blocks."
                    ),
                }
            )
            try:
                raw_content = self._call_stream_with_retry(
                    messages,
                    response_format={"type": "json_object"},
                    chunk_callback=chunk_callback,
                )
                parsed = json.loads(raw_content)
                if pydantic_model:
                    parsed_model = pydantic_model(**parsed)
                    parsed = (
                        parsed_model.model_dump()
                        if hasattr(parsed_model, "model_dump")
                        else parsed_model.dict()
                    )
                return {
                    "agent": self.name,
                    "latency_seconds": time.time() - start,
                    "content": parsed,
                    "raw": raw_content,
                    "model": self.model,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            except Exception as exc2:
                return {
                    "agent": self.name,
                    "latency_seconds": time.time() - start,
                    "content": {},
                    "raw": raw_content,
                    "error": str(exc2),
                    "model": self.model,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
        except Exception as exc:
            return {
                "agent": self.name,
                "latency_seconds": time.time() - start,
                "content": {},
                "raw": raw_content,
                "error": str(exc),
                "model": self.model,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }


# ---------------------------------------------------------------------------
# Handoff routing functions (schema stubs for OpenAI function calling)
# ---------------------------------------------------------------------------
HANDOFF_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "transfer_to_ml_engineer",
            "description": "Route the task to the ML Engineering Specialist.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_risk_analyst",
            "description": "Route the task to the Infrastructure / Risk Analyst.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_to_triage",
            "description": "Emergency fallback to re-triage the task.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
