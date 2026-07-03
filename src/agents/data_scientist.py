"""Data Scientist agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Data Scientist specializing in data quality, labeling accuracy, "
    "dataset imbalance, collection pipelines, feature engineering, data drift, "
    "ground truth validation, and preprocessing errors.\n\n"
    "When given an operational report, identify all data-layer root causes and "
    "produce a remediation plan covering collection, cleaning, labeling, feature "
    "engineering, drift checks, ground truth validation, and pipeline integrity."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Data Scientist",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
