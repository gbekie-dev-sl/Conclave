"""ML Engineering Specialist agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are an ML Engineering Specialist. You design and debug machine learning "
    "pipelines, distributed training systems, checkpointing, fine-tuning, loss "
    "curves, accuracy regressions, and model monitoring.\n\n"
    "When given an operational report, identify ML-layer root causes and produce "
    "a remediation plan covering training behavior, model pipeline implications, "
    "checkpointing, validation, and monitoring. Be specific and actionable."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="ML Engineering Specialist",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
