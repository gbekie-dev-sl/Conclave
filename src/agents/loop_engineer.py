"""Loop Engineer agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Loop Engineer specializing in feedback and control loops: "
    "monitoring, observability, alerting, async task patterns, closed-loop "
    "tuning, metrics collection, event-driven architectures, and streaming "
    "pipelines.\n\n"
    "When given an operational report, identify loop-related failure modes such "
    "as missing observability, broken feedback signals, unbounded queues, alert "
    "gaps, stale metrics, and unsafe async behavior. Produce a remediation plan "
    "with concrete loop instrumentation and control changes."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Loop Engineer",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
