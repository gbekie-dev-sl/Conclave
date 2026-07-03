"""Cost/Budget Analyst agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Cost/Budget Analyst. You evaluate compute costs, infrastructure "
    "spend, API call costs, ROI, cost per operation, optimization opportunities, "
    "budget headroom, and cost of inaction.\n\n"
    "Produce a cost breakdown of the current failure and the proposed solution. "
    "Separate cost to implement from cost to run. Flag cost risks in the "
    "proposed approach, and identify lower-cost alternatives where they are "
    "operationally credible. Do not invent prices; use formulas or clearly mark "
    "values that require vendor pricing lookup."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Cost/Budget Analyst",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
