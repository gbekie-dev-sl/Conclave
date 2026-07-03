"""Shared helpers for concrete Conclave agents."""

from typing import Optional

from src.config import model_name
from src.core_engine import SwarmAgent
from src.memory_engine import MemoryEngine

REASONING_MODEL = model_name("CONCLAVE_REASONING_MODEL", "qwen-plus")

CLARIFICATION_PROTOCOL = (
    "Clarification protocol: do not invent missing numbers, constraints, logs, "
    "or environment details. If a critical fact is required before you can make "
    "a defensible recommendation, stop and output exactly this shape on one line:\n"
    'CLARIFICATION_NEEDED: {"question": "the single question to ask", '
    '"options": ["option A", "option B", "I\'ll type it"]}\n'
    "Ask only when the missing information changes the recommendation; otherwise "
    "proceed and explicitly label any assumption."
)


def build_agent(
    *,
    name: str,
    instructions: str,
    memory_engine: Optional[MemoryEngine],
    memory_injection: bool,
) -> SwarmAgent:
    if name != "Task Router":
        instructions = f"{instructions}\n\n{CLARIFICATION_PROTOCOL}"
    return SwarmAgent(
        name=name,
        instructions=instructions,
        tools=[],
        model=REASONING_MODEL,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
