"""Infrastructure Analyst agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are an Infrastructure Analyst specializing in cloud systems, Kubernetes, "
    "GPU nodes, networking, OSS/object storage, distributed systems, database "
    "performance, and hardware constraints.\n\n"
    "When given an operational report, identify infrastructure-layer root causes "
    "and produce a remediation plan covering network topology, resource use, "
    "storage/database implications, and infrastructure mitigations."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Infrastructure Analyst",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
