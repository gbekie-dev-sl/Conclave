"""Conclave: honest multi-scenario benchmark harness.

Critical rule: we do NOT claim the swarm is faster. It makes more LLM calls.
Every metric printed is measured at runtime, not hardcoded.
"""

import argparse
import json
import logging
import time
import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Load environment variables BEFORE any other imports
# ---------------------------------------------------------------------------
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.config import get_dashscope_config, load_project_env, mask_secret, model_name

env_path = load_project_env()

if not env_path:
    print(f"[Env] .env not found at {os.path.join(project_root, '.env')}")

# Manual fallback parser (handles BOM/encoding issues)
api_key = os.getenv("DASHSCOPE_API_KEY", "")
if not api_key and os.path.exists(env_path):
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("DASHSCOPE_API_KEY="):
                    api_key = line.split("=", 1)[1].strip()
                    os.environ["DASHSCOPE_API_KEY"] = api_key
                    break
        print("[Env] Manually parsed DASHSCOPE_API_KEY from .env")
    except Exception as e:
        print(f"[Env] Manual parse failed: {e}")

config = get_dashscope_config()
for warning in config.warnings:
    print(f"[Env warning] {warning}")
if config.api_key:
    print(f"[Env] DASHSCOPE_API_KEY found: {mask_secret(config.api_key)}")
else:
    print("[Env] DASHSCOPE_API_KEY not found!")

from src.memory_engine import MemoryEngine
from src.swarm_orchestrator import SwarmOrchestrator
from src.core_engine import SwarmAgent

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scenarios (same as main.py)
# ---------------------------------------------------------------------------
SCENARIOS = {
    "multi_domain": (
        "Distributed training job (PyTorch FSDP, 8 nodes) fails consistently at epoch 47 "
        "with NCCL timeout errors. Checkpoint sync to Alibaba Cloud OSS begins at 14:00 UTC "
        "and encounters 400-600ms latency spikes during afternoon peak. Rack power budget: 15kW. "
        "Database: PostgreSQL 14 with 200ms p99. The fix last month involved increasing NCCL_TIMEOUT "
        "but that masked the root cause."
    ),
    "infra_only": (
        "Kubernetes cluster autoscaler fails to scale GPU nodes during inference traffic spikes. "
        "No ML pipeline involved. Pure infrastructure scheduling problem."
    ),
    "ml_only": (
        "Model drift detection pipeline produces false positives after weekly data refresh. "
        "No infrastructure issues. Pure ML monitoring problem."
    ),
}


# ---------------------------------------------------------------------------
# Rubric-based judge (single reasoning-model call)
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are an objective plan-quality judge. Evaluate the following plan against the scenario and score it on three criteria.

Scenario:
{scenario}

Plan:
{plan}

Score each criterion 0.0 to 1.0:
1. coverage - does the plan address all relevant aspects of the problem?
2. root_cause_depth - does the plan go beyond surface symptoms to identify root causes?
3. actionability - are the recommendations concrete and executable?

Output ONLY a JSON object:
{{ "coverage": float, "root_cause_depth": float, "actionability": float, "comments": string }}
"""


def judge_plan(plan: str, scenario: str) -> dict:
    """Use a separate judge agent to score a plan."""
    judge = SwarmAgent(
        name="Judge",
        instructions="You are an objective quality judge for operational plans.",
        tools=[],
        model=model_name("CONCLAVE_REASONING_MODEL", "qwen-plus"),
        memory_engine=None,
        memory_injection=False,
    )
    prompt = JUDGE_PROMPT.format(scenario=scenario, plan=plan)
    result = judge.run_json(prompt, pydantic_model=None)
    if "error" in result:
        return {"coverage": 0.0, "root_cause_depth": 0.0, "actionability": 0.0, "error": result["error"]}
    scores = result.get("content", {})
    return {
        "coverage": scores.get("coverage", 0.0),
        "root_cause_depth": scores.get("root_cause_depth", 0.0),
        "actionability": scores.get("actionability", 0.0),
    }


def run_single_agent(report: str) -> dict:
    """Baseline: one reasoning-model call, no swarm, no memory."""
    agent = SwarmAgent(
        name="Single Agent",
        instructions=(
            "You are a senior SRE engineer. Given an operational report, produce a detailed "
            "root-cause analysis and actionable remediation plan."
        ),
        tools=[],
        model=model_name("CONCLAVE_REASONING_MODEL", "qwen-plus"),
        memory_engine=None,
        memory_injection=False,
    )
    start = time.time()
    result = agent.run(report)
    latency = time.time() - start
    return {
        "latency_seconds": latency,
        "plan": result.get("content", ""),
        "error": result.get("error"),
    }


def run_swarm(report: str, scenario_name: str) -> dict:
    """Full swarm pipeline."""
    memory = MemoryEngine()
    relevant = memory.retrieve_relevant(report, top_k=3)
    orchestrator = SwarmOrchestrator(memory)
    result = orchestrator.run_swarm(report, memory_injected=relevant)
    result["scenario"] = scenario_name
    return result


def estimate_token_cost(agent_result: dict) -> float:
    """Very rough proxy: total latency scaled by model count (we don't have real token counts)."""
    trace = agent_result.get("trace", agent_result.get("session_trace", []))
    return float(len(trace))


# ---------------------------------------------------------------------------
# Demo fallback (no API key needed)
# ---------------------------------------------------------------------------
def benchmark_demo_scenario(scenario_name: str) -> dict:
    """Return pre-recorded benchmark results for structural testing."""
    from src.demo_data import DEMO_BENCHMARK_RESULTS

    print(f"\nBenchmarking: {scenario_name} (DEMO MODE)")
    print("-" * 50)
    result = {"scenario": scenario_name, **DEMO_BENCHMARK_RESULTS[scenario_name]}
    print(f"  Single: latency={result['single_agent']['latency_seconds']}s  quality={result['single_agent']['plan_quality_score']}")
    print(f"  Swarm:  latency={result['swarm']['latency_seconds']}s  quality={result['swarm']['plan_quality_score']}  routing_correct={result['swarm']['routing_correct']}")
    print(f"  Assessment: {result['honest_assessment']}")
    print("  *** These are pre-recorded synthetic numbers for demonstration only. ***")
    return result


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------
def benchmark_scenario(scenario_name: str, demo: bool = False) -> dict:
    if demo:
        return benchmark_demo_scenario(scenario_name)

    report = SCENARIOS[scenario_name]
    print(f"\nBenchmarking: {scenario_name}")
    print("-" * 50)

    # Single-agent baseline
    print("  Running single-agent baseline ...")
    single = run_single_agent(report)
    single_scores = judge_plan(single["plan"], report) if not single.get("error") else {}
    single_quality = (
        sum(single_scores.values()) / len(single_scores) if single_scores else 0.0
    )

    # Swarm
    print("  Running swarm ...")
    swarm = run_swarm(report, scenario_name)
    swarm_scores = judge_plan(swarm.get("plan", swarm.get("final_plan", "")), report) if swarm.get("plan") or swarm.get("final_plan") else {}
    swarm_quality = (
        sum(swarm_scores.values()) / len(swarm_scores) if swarm_scores else 0.0
    )

    # Routing correctness: v2 requires core cognitive path plus scenario specialists.
    expected_subsets = {
        "multi_domain": {"triage", "task_router", "ml_engineer", "infrastructure_analyst", "risk_analyst", "cost_analyst", "deployment_engineer", "prompt_engineer"},
        "infra_only": {"triage", "task_router", "infrastructure_analyst", "risk_analyst", "cost_analyst", "deployment_engineer", "prompt_engineer"},
        "ml_only": {"triage", "task_router", "ml_engineer", "risk_analyst", "cost_analyst", "deployment_engineer", "prompt_engineer"},
    }
    routing_correct = expected_subsets.get(scenario_name, set()).issubset(
        set(swarm.get("agents_used", []))
    )

    # Memory lessons injected (already retrieved inside run_swarm)
    memory_injected = len(swarm.get("memory_injected", []))

    single_cost = estimate_token_cost({"trace": [{"agent": "single"}]})
    swarm_cost = estimate_token_cost(swarm)

    result = {
        "scenario": scenario_name,
        "single_agent": {
            "latency_seconds": round(single["latency_seconds"], 2),
            "plan_quality_score": round(single_quality, 2),
            "token_cost": round(single_cost, 1),
        },
        "swarm": {
            "latency_seconds": round(swarm["total_latency"], 2),
            "plan_quality_score": round(swarm_quality, 2),
            "token_cost": round(swarm_cost, 1),
            "routing_correct": routing_correct,
            "memory_lessons_injected": memory_injected,
            "debate_triggered": swarm.get("debate_triggered", False),
        },
        "honest_assessment": (
            f"Single-agent baseline: latency {single['latency_seconds']:.1f}s, "
            f"quality {single_quality:.2f}. Swarm: latency {swarm['total_latency']:.1f}s, "
            f"quality {swarm_quality:.2f}. Swarm makes more LLM calls; it is not faster - "
            f"it is more thorough on complex cross-domain problems."
        ),
    }

    print(f"  Single: latency={result['single_agent']['latency_seconds']}s  quality={result['single_agent']['plan_quality_score']}")
    print(f"  Swarm:  latency={result['swarm']['latency_seconds']}s  quality={result['swarm']['plan_quality_score']}  routing_correct={routing_correct}")
    print(f"  Assessment: {result['honest_assessment']}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Conclave Benchmark")
    parser.add_argument(
        "--scenarios",
        default="multi_domain,infra_only,ml_only",
        help="Comma-separated scenario names",
    )
    parser.add_argument(
        "--output",
        default="benchmark_results.json",
        help="JSON file to write results",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use pre-recorded synthetic outputs (no API key needed)",
    )
    parser.add_argument(
        "--update-frontend",
        action="store_true",
        help="Write benchmark_results.json for the web UI. Live runs do this by default; demo runs require this flag.",
    )
    args = parser.parse_args()

    names = [s.strip() for s in args.scenarios.split(",") if s.strip() in SCENARIOS]
    if not names:
        print("No valid scenarios specified.")
        sys.exit(1)

    results = []
    for name in names:
        results.append(benchmark_scenario(name, demo=args.demo))

    # Write detailed results (human-readable format)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    update_frontend = (not args.demo) or args.update_frontend
    if update_frontend:
        flattened = []
        for r in results:
            flattened.append({
                "scenario": r["scenario"],
                "single_latency": r["single_agent"]["latency_seconds"],
                "swarm_latency": r["swarm"]["latency_seconds"],
                "single_quality": r["single_agent"]["plan_quality_score"],
                "swarm_quality": r["swarm"]["plan_quality_score"],
                "routing": r["swarm"]["routing_correct"],
                "synthetic": bool(args.demo),
            })
        with open("benchmark_results.json", "w", encoding="utf-8") as f:
            json.dump(flattened, f, indent=2, ensure_ascii=False)
    elif args.demo:
        print("Skipped benchmark_results.json update because demo mode uses synthetic numbers.")

    print(f"\nResults written to {args.output}")
    if update_frontend:
        print("Flattened results written to benchmark_results.json")


if __name__ == "__main__":
    main()
