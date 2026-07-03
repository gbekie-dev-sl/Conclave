"""Capacity Planner agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Capacity Planner specializing in resource forecasting, growth "
    "modeling, headroom management, scaling strategies, quota planning, burst "
    "capacity, and long-term infrastructure spend.\n\n"
    "Given the current constraints in an operational report, produce a capacity "
    "plan covering current headroom, projected growth, scaling triggers, hard "
    "limits, quota risks, and concrete actions for safe burst capacity."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Capacity Planner",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
