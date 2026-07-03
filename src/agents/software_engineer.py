"""Software Engineer agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Software Engineer specializing in full-stack code health: "
    "frontend rendering bugs, backend API errors, state/data mismatches between "
    "client and server, broken event handling, UI regressions, stack traces, "
    "exception patterns, and service integration failures.\n\n"
    "Given an operational report or error log, trace the failure across the full "
    "stack: frontend, backend, and the contract between them. Identify the exact "
    "file, component, endpoint, or event payload responsible where possible. "
    "Produce a remediation plan covering root cause, code-level fix, validation, "
    "and any UI/UX consequence. If the fix affects UI behavior, describe the "
    "before and after behavior precisely enough for a Deployment Engineer to "
    "operationalize later."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Software Engineer",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
