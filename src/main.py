"""Conclave: driver script with three scenarios, memory injection, and demo fallback."""

import argparse
import logging
import sys
import os
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Load environment variables BEFORE any other imports
# ---------------------------------------------------------------------------
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.config import get_dashscope_config, load_project_env, mask_secret

env_path = load_project_env()

if env_path:
    print(f"[Env] Loaded .env from {env_path}")
else:
    print(f"[Env] .env not found at {os.path.join(project_root, '.env')}")

# Manual fallback parser (handles BOM/encoding issues that python-dotenv misses)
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

# Diagnostic: check if API key is present (masked for security)
config = get_dashscope_config()
for warning in config.warnings:
    print(f"[Env warning] {warning}")
if config.api_key:
    print(f"[Env] DASHSCOPE_API_KEY found: {mask_secret(config.api_key)}")
else:
    print("[Env] DASHSCOPE_API_KEY not found!")

from src.memory_engine import MemoryEngine
from src.swarm_orchestrator import SwarmOrchestrator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scenarios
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
# Helpers
# ---------------------------------------------------------------------------
def print_banner():
    print("=" * 70)
    print("  CONCLAVE - Autonomous Multi-Agent Cognitive Swarm")
    print("  Persistent Self-Learning Memory Engine")
    print("=" * 70)
    print()


def print_section(title: str):
    print(f"\n{'-' * 70}")
    print(f"  {title}")
    print(f"{'-' * 70}\n")


def _build_demo_result(scenario_name: str) -> dict:
    """Construct a synthetic swarm result from demo data for structural testing."""
    from src.demo_data import build_demo_result

    return build_demo_result(scenario_name)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
def run_scenario(scenario_name: str, verbose: bool = False, demo: bool = False) -> dict:
    report = SCENARIOS[scenario_name]

    print_section(f"SCENARIO: {scenario_name}")
    print(f"Report:\n{report}\n")

    if demo:
        print("*** DEMO MODE: Using pre-recorded synthetic outputs. No API calls are made. ***\n")

    # Initialise memory (bootstraps from seed on first run)
    memory = MemoryEngine(enable_api=not demo)
    print(f"Memory active: {len(memory.lessons)} lessons loaded.")

    # Show memory injection for all scenarios
    relevant = memory.retrieve_relevant(report, top_k=3)
    if relevant:
        print("\n[Memory Injection - lessons retrieved for this query]")
        for lesson in relevant:
            print(f"  * [{lesson['lesson_id']}] {lesson['lesson_text']}")
            print(f"    (similarity: {lesson['similarity_score']:.3f})")
        print()
    else:
        print("\n[Memory Injection] No relevant lessons retrieved (embeddings unavailable?).\n")

    if demo:
        result = _build_demo_result(scenario_name)
    else:
        # Run swarm with memory injection
        orchestrator = SwarmOrchestrator(memory)
        result = orchestrator.run_swarm(report, memory_injected=relevant)

    # Print results
    print(f"Agents used: {result['agents_used']}")
    print(f"Debate Lock triggered: {result['debate_triggered']}")
    print(f"Arbitration scores: {result.get('arbitration_scores', {})}")
    print(f"Total latency: {result['total_latency']:.2f}s")

    if verbose:
        print("\n--- Session Trace ---")
        for step in result["session_trace"]:
            print(f"  [{step['timestamp']}] {step['agent']} | {step['action']}")

    print("\n--- FINAL MERGED PLAN ---\n")
    print(result.get("final_plan", result.get("plan", "")))

    # Self-learning loop
    print_section("Self-Learning Loop")
    result["scenario"] = scenario_name

    if demo:
        from src.demo_data import get_demo_scenario

        demo_reflection = get_demo_scenario(scenario_name)["reflection"]
        lesson_id = memory.add_lesson(
            lesson_text=demo_reflection["lesson_text"],
            category=demo_reflection["category"],
            confidence_score=demo_reflection["confidence_score"],
            source_scenario=scenario_name,
        )
        print(f"[DEMO] Lesson persisted: {lesson_id}")
    else:
        orchestrator = SwarmOrchestrator(memory)
        lesson_id = orchestrator.execute_self_learning_loop(result)
        if lesson_id:
            print(f"Lesson persisted: {lesson_id}")
        else:
            print("No lesson extracted (reflector failed or API unavailable).")

    print(f"\nMemory now holds {len(memory.lessons)} lessons.")
    return result


def main():
    parser = argparse.ArgumentParser(description="Conclave - Multi-Agent Cognitive Swarm")
    parser.add_argument(
        "--scenario",
        choices=["multi_domain", "infra_only", "ml_only", "all"],
        default="multi_domain",
        help="Which scenario to run (default: multi_domain)",
    )
    parser.add_argument("--verbose", action="store_true", help="Print session trace")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use pre-recorded synthetic outputs (no API key needed)",
    )
    args = parser.parse_args()
    if args.demo:
        logging.getLogger().setLevel(logging.WARNING)

    print_banner()

    if args.scenario == "all":
        for name in SCENARIOS:
            run_scenario(name, verbose=args.verbose, demo=args.demo)
            print("\n" + "=" * 70 + "\n")
    else:
        run_scenario(args.scenario, verbose=args.verbose, demo=args.demo)

    print("\nConclave run complete.")


if __name__ == "__main__":
    main()
