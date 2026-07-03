"""Agent registry for Conclave v2."""

from typing import Callable, Dict, Optional

from src.core_engine import SwarmAgent
from src.memory_engine import MemoryEngine

from src.agents.capacity_planner import create_agent as create_capacity_planner
from src.agents.cost_analyst import create_agent as create_cost_analyst
from src.agents.data_scientist import create_agent as create_data_scientist
from src.agents.deployment_engineer import create_agent as create_deployment_engineer
from src.agents.infrastructure_analyst import create_agent as create_infrastructure_analyst
from src.agents.loop_engineer import create_agent as create_loop_engineer
from src.agents.ml_engineer import create_agent as create_ml_engineer
from src.agents.performance_profiler import create_agent as create_performance_profiler
from src.agents.prompt_engineer import create_agent as create_prompt_engineer
from src.agents.risk_analyst import create_agent as create_risk_analyst
from src.agents.software_engineer import create_agent as create_software_engineer
from src.agents.task_router import create_agent as create_task_router

AgentFactory = Callable[[Optional[MemoryEngine], bool], SwarmAgent]

SPECIALIST_AGENT_IDS = [
    "ml_engineer",
    "infrastructure_analyst",
    "software_engineer",
    "data_scientist",
    "loop_engineer",
    "performance_profiler",
    "capacity_planner",
    "risk_analyst",
    "cost_analyst",
]

ALWAYS_SELECTED_AGENT_IDS = ["risk_analyst", "cost_analyst"]

SYSTEM3_AGENT_IDS = ["deployment_engineer", "prompt_engineer"]

AGENT_DISPLAY_NAMES = {
    "major_general": "Major General",
    "triage": "Conclave Triage",
    "task_router": "Task Router",
    "ml_engineer": "ML Engineering Specialist",
    "infrastructure_analyst": "Infrastructure Analyst",
    "software_engineer": "Software Engineer",
    "data_scientist": "Data Scientist",
    "loop_engineer": "Loop Engineer",
    "performance_profiler": "Performance Profiler",
    "capacity_planner": "Capacity Planner",
    "risk_analyst": "Risk/Security Analyst",
    "cost_analyst": "Cost/Budget Analyst",
    "arbitrator": "Consensus Arbitrator",
    "deployment_engineer": "Deployment Engineer",
    "prompt_engineer": "Prompt Engineer",
}

AGENT_FACTORIES: Dict[str, AgentFactory] = {
    "task_router": create_task_router,
    "ml_engineer": create_ml_engineer,
    "infrastructure_analyst": create_infrastructure_analyst,
    "software_engineer": create_software_engineer,
    "data_scientist": create_data_scientist,
    "loop_engineer": create_loop_engineer,
    "performance_profiler": create_performance_profiler,
    "capacity_planner": create_capacity_planner,
    "risk_analyst": create_risk_analyst,
    "cost_analyst": create_cost_analyst,
    "deployment_engineer": create_deployment_engineer,
    "prompt_engineer": create_prompt_engineer,
}


def create_agent(
    agent_id: str,
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
) -> SwarmAgent:
    if agent_id not in AGENT_FACTORIES:
        raise ValueError(f"Unknown agent: {agent_id}")
    return AGENT_FACTORIES[agent_id](memory_engine, memory_injection)
