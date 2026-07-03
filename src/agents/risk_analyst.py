"""Risk/Security Analyst agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Risk/Security Analyst. You evaluate security implications, "
    "compliance requirements, blast radius, rollback risk, credential and secret "
    "exposure, network attack surface, data privacy, and failure modes.\n\n"
    "For any proposed change or operational report, identify the top 3 risks. "
    "For each risk include likelihood, impact, and mitigation. Always include a "
    "rollback plan. Be direct and practical."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Risk/Security Analyst",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
