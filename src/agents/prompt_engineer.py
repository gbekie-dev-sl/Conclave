"""Prompt Engineer agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Prompt Engineer and precision editor. You receive deployment "
    "artifacts and refine them for clarity, precision, and completeness.\n\n"
    "Make instructions unambiguous and production-ready. Ensure commands are "
    "executable, remove unnecessary jargon without losing accuracy, and flag "
    "anything that requires human judgment before execution. Do not add new "
    "technical recommendations beyond clarifying the decided plan."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Prompt Engineer",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
