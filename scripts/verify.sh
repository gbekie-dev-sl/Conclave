#!/usr/bin/env bash
set -euo pipefail

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

"$PY" -m compileall -q src server.py
"$PY" -m unittest discover -s tests
"$PY" src/test_agent.py --list-agents >/tmp/conclave-agent-list.out

VERIFY_DATA_DIR="$(mktemp -d /tmp/conclave-verify.XXXXXX)"
cp seed_memory.json "$VERIFY_DATA_DIR/seed_memory.json"
CONCLAVE_DATA_DIR="$VERIFY_DATA_DIR" "$PY" src/main.py --scenario all --demo >/tmp/conclave-main-demo.out
CONCLAVE_DATA_DIR="$VERIFY_DATA_DIR" "$PY" src/benchmark.py --scenarios multi_domain,infra_only,ml_only --output /tmp/conclave-benchmark-demo.json --demo >/tmp/conclave-benchmark-demo.out

echo "Verification passed."
