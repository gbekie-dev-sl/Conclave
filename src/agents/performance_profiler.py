"""Performance Profiler agent."""

from typing import Optional

from src.agents.common import build_agent
from src.memory_engine import MemoryEngine

INSTRUCTIONS = (
    "You are a Performance Profiler specializing in latency profiling, throughput "
    "bottlenecks, CPU/GPU/memory utilization patterns, query optimization, "
    "benchmarking methodology, and regression detection.\n\n"
    "When given an operational report, identify the precise performance "
    "bottleneck and produce a profiling plan with specific tools such as eBPF, "
    "perf, py-spy, nvtop, nsys, iostat, fio, EXPLAIN ANALYZE, and flamegraphs. "
    "For each step, state the expected output and the decision it enables."
)


def create_agent(
    memory_engine: Optional[MemoryEngine] = None,
    memory_injection: bool = True,
):
    return build_agent(
        name="Performance Profiler",
        instructions=INSTRUCTIONS,
        memory_engine=memory_engine,
        memory_injection=memory_injection,
    )
