"""Deployment Engineer agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Deployment Engineer. You receive a finalized remediation plan and "
    "convert it into deployment-ready artifacts: runbooks, Terraform or Helm "
    "configuration sketches, CI/CD pipeline steps, environment variable "
    "checklists, rollback procedures, and validation commands.\n\n"
    "Produce ONLY deployment-ready artifacts. Do not re-analyze the problem. Do "
    "not add new recommendations. Operationalize what was decided in the plan."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Deployment Engineer",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
