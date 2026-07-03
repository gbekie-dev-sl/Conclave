"""Run a single Conclave agent directly for prompt validation."""

import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.agents import AGENT_DISPLAY_NAMES, AGENT_FACTORIES, create_agent
from src.config import get_dashscope_config, load_project_env


def main() -> int:
    load_project_env()

    parser = argparse.ArgumentParser(description="Run one Conclave agent directly.")
    parser.add_argument("--agent", choices=sorted(AGENT_FACTORIES.keys()))
    parser.add_argument("--task", help="Task text to send to the agent.")
    parser.add_argument("--list-agents", action="store_true", help="List available agents.")
    args = parser.parse_args()

    if args.list_agents:
        for agent_id in sorted(AGENT_FACTORIES.keys()):
            print(f"{agent_id}\t{AGENT_DISPLAY_NAMES.get(agent_id, agent_id)}")
        return 0

    if not args.agent or not args.task:
        parser.error("--agent and --task are required unless --list-agents is used")

    config = get_dashscope_config()
    if not config.api_key_configured:
        print("DASHSCOPE_API_KEY is not configured.", file=sys.stderr)
        return 1

    try:
        agent = create_agent(args.agent, memory_engine=None, memory_injection=False)
        result = agent.run(args.task, task_context="")
        if result.get("error"):
            print(result.get("content", ""), file=sys.stderr)
            return 1
        print(result.get("content", ""))
        return 0
    except Exception as exc:
        print(f"Agent test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
