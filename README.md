# Conclave: Autonomous Multi-Agent Cognitive Swarm

**Tracks:** Agent Society (primary) · MemoryAgent (secondary)  
**Qwen Cloud Hackathon Submission**

> **The Problem:** Your distributed training job (PyTorch FSDP, 8 nodes) fails consistently at epoch 47 with NCCL timeout errors. Checkpoint sync to Alibaba Cloud OSS begins at 14:00 UTC and hits 400-600ms latency spikes during afternoon peak. Your team increased `NCCL_TIMEOUT` last month — it masked the root cause. Now you're back at square one with a 15kW rack power budget and a PostgreSQL database running at 200ms p99.
>
> **Conclave** ingests unstructured operational reports like this, routes them through a multi-agent cognitive swarm, and produces a merged, actionable remediation plan. After every session, it extracts one lesson and persists it to a local semantic memory — so the next time you see a similar problem, the swarm already knows what to look for.

---

## Cognitive Architecture

Conclave v2 uses a three-tier cognitive architecture modeled on how expert teams actually respond to incidents:

- **System 1: Fast Triage** — a fast classifier reads the report, identifies the broad intent, and produces a compact routing signal.
- **System 1.5: Task Routing** — a router selects the right specialists for the case. Risk/Security and Cost/Budget are always included.
- **System 2: Parallel Deliberation** — selected specialists reason in parallel across ML, infrastructure, data, loops, performance, capacity, risk, and cost.
- **System 3: Execution** — a Deployment Engineer turns the decision into runbooks and commands, then a Prompt Engineer refines the artifacts so a junior engineer can execute them.

This matters because real production remediation is not a single answer from a single persona. It is fast triage, deliberate cross-functional analysis, and then disciplined operationalization.

---

## Measured Results (Live Runs, 2026-06-29)

| Scenario | Single Latency | Single Quality | Swarm Latency | Swarm Quality | Routing Correct | Memory Injected |
|---|---|---|---|---|---|---|
| `multi_domain` | 36.34s | 0.98 | 93.89s | 0.98 | ✅ | 3 |
| `infra_only` | 38.77s | 0.98 | 96.18s | 0.95 | ✅ | 3 |
| `ml_only` | 27.56s | 0.95 | 73.14s | 0.98 | ✅ | 3 |

**Honest assessment:** The swarm is **2.5–2.6x slower** than a single-agent baseline. It makes more LLM calls. But on cross-domain problems, the quality is comparable or better, and on single-domain problems, correct routing avoids wasted specialist calls. The swarm is not faster — it is more thorough. These numbers are measured, not forecasted.

---

## What Conclave Does

1. **Triage Agent (System 1 — Fast)**  
   Uses `qwen3.6-flash` by default to classify incoming reports in a single function call. Decides whether the problem is ML-only, infrastructure-only, or cross-domain, and routes accordingly.

2. **Task Router (System 1.5 — Routing)**  
   Selects the dynamic specialist pool. Risk/Security Analyst and Cost/Budget Analyst are always engaged.

3. **Specialist Swarm (System 2 — Slow)**  
   ML Engineer, Infrastructure Analyst, Data Scientist, Loop Engineer, Performance Profiler, Capacity Planner, Risk/Security Analyst, and Cost/Budget Analyst can reason in parallel on `qwen-plus` by default.

4. **Debate Lock Protocol (Innovation)**  
   If the two specialists produce plans with >0.3 cosine dissimilarity, they enter a structured rebuttal round: each critiques the other's plan for one fatal flaw, then revises. The arbitrator scores revised plans and selects a winner or synthesizes a hybrid. This is adversarial refinement, not simple voting.

5. **Consensus Arbitrator**  
   Merges plans into a single coherent markdown deliverable, with conflict resolution notes, rubric scores, and a cognitive-path header showing which specialists engaged.

6. **Deployment and Prompt Engineers (System 3 — Execute)**  
   Convert the arbitrated plan into deployment-ready artifacts, then refine the output for clarity, executable commands, rollback steps, and validation.

7. **Persistent Self-Learning Memory**  
   After every session, a meta-cognitive reflector extracts one actionable lesson. The lesson is embedded via `text-embedding-v4` and stored in a pure-numpy index. Future sessions retrieve the top-3 most semantically relevant lessons and inject them into every agent's system prompt — even after the original conversation has aged out of context.

8. **Forgetting & Archiving**  
   Lessons with confidence < 0.3 or older than 10 sessions are archived to `session_memory_archive.json`, keeping the active index lean.

---

## Quick Start

### Option A — Live Run (requires API key)

```bash
# 1. Install dependencies
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env
# Edit .env and set your DashScope API key.
# Token Plan keys must use the Token Plan base URL shown in .env.example.

# 3. Run primary scenario (multi-domain, with memory injection visible)
.venv/bin/python src/main.py --scenario multi_domain --verbose

# 4. Run all scenarios
.venv/bin/python src/main.py --scenario all

# 5. Honest benchmark (measured at runtime, never pre-baked)
.venv/bin/python src/benchmark.py --scenarios multi_domain,infra_only,ml_only --output results.json
```

### Option B — Demo Mode (no API key needed)

If you don't have a DashScope key yet, use `--demo` to run the full pipeline with pre-recorded synthetic outputs. This exercises every module (triage, routing, Debate Lock, arbitrator, memory injection, self-learning) without any live API calls.

```bash
# Demo all scenarios
.venv/bin/python src/main.py --scenario all --demo

# Demo benchmark with pre-recorded numbers
.venv/bin/python src/benchmark.py --scenarios multi_domain,infra_only,ml_only --output /tmp/conclave-demo-results.json --demo
```

**Important:** Demo outputs are clearly labeled as synthetic. They are for structural testing and UI rehearsal only. Demo benchmark runs no longer overwrite `benchmark_results.json` unless `--update-frontend` is explicitly passed.

### Option C — Web UI (requires API key + server deps)

```bash
# Install server dependencies
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-server.txt

# Start the FastAPI server
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000 --reload

# Open http://localhost:8000 in your browser
```

The web UI provides a visual Council Ring, real-time event streaming, memory injection panel, and rendered final plan — no terminal reading required. The Demo checkbox runs synthetic structural output; unchecked runs use the configured Qwen Cloud API key.

Health and config endpoints for deployment proof:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/config
```

### Option D — Docker

```bash
cp .env.example .env
# Edit .env with your Qwen Cloud key.
docker compose up -d --build
curl http://localhost:8000/health
```

---

## Architecture

```
conclave/
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── DEPLOYMENT.md
├── LICENSE
├── requirements.txt
├── requirements-server.txt    # FastAPI + uvicorn + sse-starlette
├── server.py                   # FastAPI web server with SSE streaming
├── benchmark_results.json      # Flattened benchmark output for /api/benchmark
├── session_memory.json          # Active lessons + metadata
├── session_memory_index.npy     # Stacked embedding matrix (row i ↔ lesson i)
├── seed_memory.json             # Pre-seeded lessons for demo visibility
├── README.md
├── ARCHITECTURE.md              # Deep design docs
├── PROGRESS.md                  # Running build log
└── src/
│   ├── core_engine.py           # SwarmAgent, handoff routing, retry/backoff
│   ├── swarm_orchestrator.py    # Triage → parallel specialists → Debate Lock → arbitrator
│   ├── memory_engine.py         # numpy vector store, cosine retrieval, forgetting
│   ├── main.py                  # Driver + 3 scenarios
│   ├── benchmark.py             # Honest single-agent vs. swarm measurement
│   └── demo_data.py             # Pre-recorded outputs for demo without API key
└── frontend/
    └── index.html               # Web UI with Council Ring, SSE streaming, markdown plan
```

---

## Hackathon Submission Requirements Covered

The `Qwen Cloud Proof of Deployment` document requires a functional public repo, open-source license, architecture documentation, written summary, short demo, and proof that the backend runs on Alibaba Cloud.

- Public/open-source readiness: `LICENSE`, source files, and reproducible setup commands are included.
- Architecture: `ARCHITECTURE.md` documents agents, memory, Debate Lock, and resilience.
- Written summary: this README explains features, scenarios, and measured trade-offs.
- Demo readiness: CLI demo mode and web Demo checkbox work without API calls and are labeled synthetic.
- Alibaba Cloud deployment proof: `DEPLOYMENT.md`, `Dockerfile`, `docker-compose.yml`, and `/health` support ECS/SAS screenshots.
- Qwen Cloud API correctness: `.env.example` documents pay-as-you-go vs. Token Plan base URLs, and runtime warnings catch common mismatches.

---

## Key Design Principles

- **No invented numbers.** Every metric in `benchmark.py` is measured at runtime.
- **No unverifiable performance claims.** We do not claim "sub-200ms" or "O(1)" retrieval. The numpy scan is O(n·d) — effectively instant at hackathon scale, but honestly described.
- **Real embeddings only.** Lesson vectors come from `text-embedding-v4`. Chat models never output synthetic vectors.
- **Resilience first.** Every API call uses exponential backoff (3 retries: 1s/2s/4s). On exhaustion, the system degrades gracefully rather than crashing.
- **Zero external vector DB.** No Pinecone, Chroma, or LangChain. Pure Python + numpy.

---

## Scenarios

| Scenario | Domains | Expected Routing |
|---|---|---|
| `multi_domain` | ML + Infrastructure | Both specialists + Debate Lock |
| `infra_only` | Infrastructure only | Infrastructure Analyst only |
| `ml_only` | ML only | ML Engineer only |

The `multi_domain` scenario is pre-seeded with a lesson about "NCCL timeout masking" so memory retrieval is visible on the very first run.

---

## License

MIT
