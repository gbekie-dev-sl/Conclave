"""Conclave: Demo fallback data for testing without a live API key.

These are pre-recorded outputs that let you test the full pipeline structure:
triage → parallel specialists → debate lock → arbitrator → memory injection → self-learning.
They are clearly labeled as synthetic and should NOT be used as real benchmark data.
"""

import time
from typing import Dict, List

from src.agents import AGENT_DISPLAY_NAMES

DEMO_TRIAGE_MULTI_DOMAIN = {
    "routing_decision": "both",
    "confidence_score": 0.91,
    "reasoning": "The report mentions both distributed training (ML) and OSS latency / power budget / DB latency (infrastructure)."
}

DEMO_TRIAGE_INFRA_ONLY = {
    "routing_decision": "infrastructure_analyst",
    "confidence_score": 0.95,
    "reasoning": "Pure Kubernetes scheduling problem. No ML pipeline components mentioned."
}

DEMO_TRIAGE_ML_ONLY = {
    "routing_decision": "ml_engineer",
    "confidence_score": 0.93,
    "reasoning": "Pure model drift monitoring problem. No infrastructure or networking issues mentioned."
}

DEMO_ML_PLAN_MULTI_DOMAIN = """## ML Engineering Plan: Distributed Training NCCL Timeout

### Root Cause Analysis
1. **NCCL Timeout at Epoch 47**: The consistent failure at epoch 47 suggests a deterministic trigger — likely a checkpoint sync or gradient synchronization phase that exceeds the default NCCL timeout.
2. **Checkpoint Timing Correlation**: The failure coincides with the 14:00 UTC checkpoint sync window. If the sync is blocking, the training process stalls while waiting for the network.
3. **Previous Fix Masked the Problem**: Increasing `NCCL_TIMEOUT` allowed the job to survive but did not address why the sync takes so long.

### Recommended Actions
1. **Profile Checkpoint Sync Latency**: Use `torch.distributed.monitored_barrier()` to measure per-rank sync times. Identify the straggler node.
2. **Implement Async Checkpointing**: Switch to non-blocking checkpoint writes using `torch.distributed.checkpoint` with async I/O.
3. **Validate Network Topology**: Run `all_reduce` micro-benchmarks at 14:00 UTC to confirm NCCL bandwidth degradation. Check if the 8 nodes are split across network switches.
4. **Adjust NCCL Parameters**: Set `NCCL_IB_TIMEOUT=22` and `NCCL_P2P_DISABLE=1` only if InfiniBand is congested, not as a blanket fix.
5. **Monitor Power Draw**: Log per-GPU power consumption during epoch 47. If the rack is near its 15kW budget, power throttling may reduce network throughput.

### Validation Steps
- Re-run the training job with async checkpointing and monitor if epoch 47 completes.
- Compare checkpoint sync duration at 14:00 vs. 02:00 UTC to confirm the afternoon spike hypothesis.
"""

DEMO_INFRA_PLAN_MULTI_DOMAIN = """## Infrastructure Plan: Network, Storage, and Power

### Root Cause Analysis
1. **OSS Latency Spikes (400-600ms)**: The 14:00-16:00 UTC window correlates with cross-region traffic peaks on Alibaba Cloud OSS. Checkpoint sync is competing with other tenants.
2. **PostgreSQL 200ms p99**: The database is already under load. If the training job queries the DB for experiment metadata during checkpoint, this adds latency.
3. **Rack Power Budget (15kW)**: 8 nodes × 8 GPUs × ~250W peak = ~16kW. The rack is over-subscribed during peak training loads.

### Recommended Actions
1. **Reschedule Checkpoint Sync**: Move checkpoint windows to 02:00-06:00 UTC when OSS cross-region traffic is minimal.
2. **Enable OSS Transfer Acceleration**: Use Alibaba Cloud's CDN-accelerated endpoints for the target region.
3. **Database Connection Pooling**: Verify that the training framework uses a bounded connection pool. A runaway connection leak could explain the 200ms p99.
4. **Power Profiling**: Install per-rack PDU monitors and set alerts at 14kW. If the budget is exceeded, consider moving 2 nodes to a secondary rack.
5. **Network Topology Audit**: Verify that the 8 nodes are on the same spine switch. If split across pods, the inter-pod link may be the bottleneck.

### Validation Steps
- Capture `iftop` and `nethogs` traces during the next 14:00 UTC checkpoint window.
- Run a synthetic `fio` benchmark against OSS at 14:00 vs. 02:00 to quantify latency differences.
"""

DEMO_ML_PLAN_ML_ONLY = """# ML Plan: Model Drift False Positives

## Root Cause Analysis
1. **Schema Drift in Feature Store**: Weekly data refresh may introduce new feature distributions without updating the feature store schema.
2. **Monitoring Threshold Too Static**: The drift detection threshold may be calibrated on stale data and not adapt to the new distribution.

## Recommended Actions
1. Compare feature distributions before and after the weekly refresh using Kolmogorov-Smirnov tests.
2. Update the feature store schema to reflect new columns or cardinality changes.
3. Implement dynamic thresholding based on rolling window statistics.
4. Add a schema validation gate before the drift detection pipeline.
"""

DEMO_INFRA_PLAN_INFRA_ONLY = """## Infrastructure Plan: Kubernetes GPU Autoscaling

### Root Cause Analysis
1. **CRD Desynchronization**: GPU operator CRDs may not be synced across all clusters, preventing the autoscaler from recognizing GPU resource availability.
2. **Node Group Configuration**: The GPU node group may have a zero-minimum size, causing cold-start delays during traffic spikes.

### Recommended Actions
1. Verify CRD consistency across clusters using `kubectl get crd | grep gpu`.
2. Set GPU node group minimum size to 1 for warm capacity.
3. Add custom metrics (GPU utilization) to the Horizontal Pod Autoscaler.
4. Enable cluster-autoscaler priority expander for GPU node pools.
"""

DEMO_ARBITRATOR_MULTI_DOMAIN = {
    "merged_plan": """# Merged Infrastructure Remediation Plan: PyTorch FSDP NCCL Timeouts

## Executive Summary
The 8-node PyTorch FSDP training job fails at epoch 47 due to a compounding failure chain: synchronous checkpoint uploads to Alibaba Cloud OSS (400-600ms latency spikes at 14:00 UTC), synchronous PostgreSQL writes (200ms p99), and potential GPU power throttling under a strict 15kW rack budget. The previous fix - increasing `NCCL_TIMEOUT` - masked the root cause by allowing the job to survive I/O stalls rather than eliminating them.

This plan applies five coordinated fixes across networking, storage, database, and hardware layers to structurally eliminate all blocking I/O from the training loop and stabilize GPU clock speeds.

## Root Cause Chain
```
14:00 UTC OSS latency spike (400-600ms)
+
Synchronous PG writes (200ms p99)
+
Power-capping GPU downclock (variable latency)
=
Total stall exceeds NCCL_TIMEOUT -> job fails at epoch 47
```

## Fix 1: Asynchronous Local-Staging Checkpointing
| Attribute | Detail |
|---|---|
| Action | Modify training script to use `torch.distributed.checkpoint` with a local NVMe writer |
| Mechanism | Save checkpoint to local NVMe (<50ms), then spawn a background daemon to upload to OSS |
| Impact | Main training thread never blocks on network I/O; NCCL collectives no longer stall |
| Validation | Measure training step latency variance before/after; expect <10ms jitter |

## Fix 2: Temporal Shifting of OSS Syncs
| Attribute | Detail |
|---|---|
| Action | Reschedule background OSS uploader to operate outside 14:00-16:00 UTC peak |
| Mechanism | Schedule uploads for off-peak (e.g., 02:00-04:00 UTC); alternatively, use provisioned-throughput OSS endpoint or local caching gateway such as JindoFS/Alluxio |
| Impact | Eliminates contention with cross-region traffic congestion |
| Validation | Monitor OSS p99 latency during upload windows; target <100ms |

## Fix 3: Decouple Database Writes
| Attribute | Detail |
|---|---|
| Action | Refactor training script to use async DB drivers (`asyncpg`) or a local message queue such as Redis/RabbitMQ |
| Mechanism | Push metrics to local queue (<1ms); sidecar worker drains queue to PostgreSQL |
| Impact | Eliminates 200ms p99 PostgreSQL latency from critical path |
| Recommendation | Migrate high-frequency metrics to a TSDB such as Prometheus or InfluxDB |
| Validation | Verify training step latency no longer correlates with PG p99 |

## Fix 4: Enforce Strict Node-Level Power Capping
| Attribute | Detail |
|---|---|
| Action | Hard-cap GPU power per node to stay within the 15kW rack budget |
| Mechanism | Calculate per-node limit: about 1.6kW/node, leaving 2.2kW buffer for networking, cooling, and transients. Apply via `nvidia-smi -pl <watts>` or IPMI/BMC |
| Impact | Prevents uncoordinated rack-level throttling; stabilizes GPU clock speeds |
| Validation | Monitor per-node power draw and GPU clock frequencies; confirm no throttling events |

## Fix 5: Revert and Right-Size NCCL Timeouts
| Attribute | Detail |
|---|---|
| Action | Revert `NCCL_TIMEOUT` to default or a tightly calculated baseline (300-600ms based on step time) |
| Mechanism | With fixes 1, 3, and 4 applied, blocking I/O and throttling are eliminated |
| Impact | Restores NCCL timeout as a genuine failure detector |
| Validation | Run 3+ full training jobs past epoch 47; zero timeouts expected |

## Implementation Order and Dependencies
```
Week 1: Fix 4 (Power Capping) - immediate, no code changes
Week 1: Fix 1 (Async Checkpointing) - script modification
Week 1: Fix 3 (Async DB Writes) - script modification
Week 2: Fix 2 (Temporal Shifting) - infrastructure reconfiguration
Week 2: Fix 5 (NCCL Timeout Revert) - after validating fixes 1-4
```

## Risk Register
| Risk | Likelihood | Mitigation |
|---|---|---|
| Local NVMe fills before OSS upload completes | Medium | Implement LRU eviction; alert at 80% capacity |
| Power cap too aggressive; training slows | Low | Profile step time at 1.6kW; adjust if slowdown exceeds 5% |
| Async checkpoint daemon crashes | Low | Implement watchdog with automatic restart |
| Off-peak OSS window insufficient for large checkpoints | Low | Use multipart upload; split across multiple off-peak windows |

## Success Criteria
- Zero NCCL timeouts over 5 consecutive epochs past epoch 47.
- Training step p99 latency variance <10ms.
- Rack power draw consistently <14kW (1kW safety margin).
- OSS upload p99 latency <100ms during scheduled windows.
- PostgreSQL p99 latency no longer correlated with training step latency.
""",
    "conflicts_detected": True,
    "conflict_resolution": "The ML plan focused on async checkpointing and NCCL tuning; the infrastructure plan focused on network topology and power. The unified plan prioritizes moving the checkpoint window first (infrastructure fix) because it is the cheapest change with the highest impact, then implements async checkpointing (ML fix) as the structural solution. The NCCL timeout increase is explicitly rejected as a valid fix per the memory lesson about masking root causes.",
    "scores": {"coverage": 0.92, "feasibility": 0.88, "risk_awareness": 0.85}
}

DEMO_DEPLOYMENT_ARTIFACTS_MULTI_DOMAIN = '''# Production Deployment Artifacts: PyTorch FSDP NCCL Timeout Remediation

These deployment artifacts operationalize the approved remediation plan. They preserve the intended timing, Alibaba Cloud alignment, rollback posture, and guardrails while making each step explicit enough for unattended execution.

## 1. Runbook: Shift Checkpoint Sync Window and Add Grace Delay
File: `run_training.sh` (append to the existing launcher)

```bash
# --- BEGIN REMEDIATION: Sync Window Shift + Grace Delay ---
# Enforces checkpoint save ONLY during pre-peak window: 13:45-14:00 UTC (5-min grace)
# Epoch completion is observed at 13:42-13:44 UTC -> 13:45 start avoids 14:00-16:00 latency spike ([mem_002])
export FSDP_SAVE_POLICY="SHARDED_STATE_DICT"  # Required for async + CPU offload; FULL_STATE_DICT incompatible
export CHECKPOINT_SYNC_TIME="13:45"           # UTC - static, deterministic trigger point
export CHECKPOINT_SYNC_GRACE_SECONDS=300

# Safe UTC time comparison (avoids race on clock skew or DST transitions)
SYNC_EPOCH=$(TZ=UTC date -d "$CHECKPOINT_SYNC_TIME" +%s 2>/dev/null || echo "0")
NOW_UTC=$(TZ=UTC date +%s)
SYNC_DEADLINE=$(( SYNC_EPOCH + CHECKPOINT_SYNC_GRACE_SECONDS ))

if [[ "$NOW_UTC" -ge "$SYNC_EPOCH" && "$NOW_UTC" -le "$SYNC_DEADLINE" ]]; then
  echo "[INFO] Checkpoint sync window active (UTC $CHECKPOINT_SYNC_TIME +/-5m). Proceeding."
  export DISABLE_CHECKPOINT_SAVE=""
else
  echo "[WARN] Outside sync window (now=$(TZ=UTC date -u +%H:%M:%S)). Skipping checkpoint save this epoch."
  export DISABLE_CHECKPOINT_SAVE=1
fi
# --- END REMEDIATION ---
```

Pre-deploy validation:

```bash
# Confirm math is correct and timezone-agnostic.
TZ=UTC date -d "13:45" +%s
TZ=UTC date -d "13:45 + 5 minutes" +%s
```

Critical guard: This logic only permits saves within the 5-minute window. It does not defer or queue. If epoch completion occurs outside the window, checkpoint save is skipped as the safe fallback.

## 2. FSDP Async Checkpoint Config Snippet
Inject into `trainer.py` in the post-epoch hook, not in the model definition.

```python
import os
import threading
import subprocess
from pathlib import Path
from torch.distributed.fsdp.state_dict_utils import StateDictType

# --- BEGIN REMEDIATION: Async + CPU-offloaded sharded checkpoints ---
def queue_checkpoint_upload(epoch: int, model: FSDP, local_path: str = "/local/checkpoints/"):
    """
    Non-blocking checkpoint persistence:
      1. Local NVMe save (fast, deterministic, <50ms)
      2. Background OSS upload with throttling and retry
    Requires: ossutil v1.7.11+, /local/checkpoints on NVMe, auth configured.
    """
    local_epoch_dir = Path(local_path) / f"epoch_{epoch}"
    local_epoch_dir.mkdir(exist_ok=True, parents=True)

    def _async_save():
        try:
            # Step 1: Local sharded save - no GPU sync stall.
            model.save_state_dict(
                output_dir=str(local_epoch_dir),
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
            )

            # Step 2: Throttled OSS upload - respects Alibaba Cloud egress limits.
            result = subprocess.run([
                "ossutil", "cp", "-r", "-u",
                str(local_epoch_dir) + "/",
                f"oss://your-bucket/checkpoints/model_v2.1/epoch_{epoch}/",
                "--transfers=4",
                "--tpslimit=10",
                "--retry-times=3",
                "--checkpoint-dir=/tmp/ossutil_cp_ckpts",
                "--force"
            ], capture_output=True, timeout=300)

            if result.returncode != 0:
                print(f"[ERROR] ossutil failed for epoch {epoch}: {result.stderr.decode()[:200]}")
                OSS_SYNC_FAILURES.inc()
            else:
                OSS_SYNC_LATENCY.observe(result.elapsed.total_seconds() if hasattr(result, "elapsed") else 0)

        except Exception as e:
            print(f"[ERROR] Async checkpoint failed for epoch {epoch}: {e}")
            OSS_SYNC_FAILURES.inc()

    threading.Thread(target=_async_save, daemon=True).start()

# Usage in training loop after epoch completion:
# if not os.environ.get("DISABLE_CHECKPOINT_SAVE"):
#     queue_checkpoint_upload(epoch=epoch_num, model=model)
# --- END REMEDIATION ---
```

Hardened requirements:
- `/local/checkpoints/` must be mounted on NVMe. Validate with `findmnt -D | grep nvme` at startup.
- `ossutil config` must succeed before training starts. Add this to `entrypoint.sh`.
- `--force` prevents interactive prompts on overwrite and makes uploads idempotent.
- `timeout=300` prevents hung uploads from blocking the training lifecycle.

## 3. PostgreSQL Remediation: Dedicated RDS, PgBouncer, and Slow Query Audit
File: `tf/rds_postgres.tf`

```hcl
# --- BEGIN REMEDIATION: Isolate metadata DB ---
# Aligns with [mem_002]: Avoid cross-AZ traffic during 14:00-16:00 UTC spikes.
resource "alicloud_db_instance" "checkpoint_db" {
  engine                   = "PostgreSQL"
  engine_version           = "13.10"
  instance_class           = "pg.rds.c2.large" # 2 vCPU, 8 GiB RAM, dedicated ENI
  instance_storage         = 500               # SSD-backed, baseline 120 MB/s throughput
  instance_charge_type     = "PostPaid"
  zone_id                  = "cn-shanghai-e"   # Match worker AZ exactly - no cross-AZ writes
  db_instance_description  = "dedicated-checkpoint-registry"
  security_ips             = []
  vswitch_id               = alicloud_vswitch.worker_vswitch.id
}

resource "alicloud_db_database" "ckpt_logs" {
  instance_id   = alicloud_db_instance.checkpoint_db.id
  name          = "ckpt_registry"
  character_set = "UTF8"
  description   = "FSDP checkpoint lineage and metadata"
}

resource "alicloud_instance" "pgbouncer" {
  instance_type        = "ecs.c7.large"
  image_id             = "ubuntu_22_04_x64_20240715"
  system_disk_category = "cloud_essd"
  vswitch_id           = alicloud_vswitch.worker_vswitch.id
  security_groups      = [alicloud_security_group.pgbouncer_sg.id]
  user_data            = data.template_cloudinit_config.pgbouncer_config.rendered

  tags = {
    Name = "pgbouncer-checkpoint-proxy"
  }
}
# --- END REMEDIATION ---
```

SQL audit query: `slow_checkpoint_queries.sql`

```sql
-- Focuses on INSERT/UPDATE patterns that cause lock contention during sync bursts.
SELECT
  query,
  calls,
  round(total_time / 1000.0, 2) AS total_time_sec,
  round(mean_time / 1000.0, 2) AS mean_time_sec,
  round((total_time / NULLIF(calls, 0)) / 1000.0, 2) AS avg_per_call_sec,
  rows,
  shared_blks_hit,
  shared_blks_read
FROM pg_stat_statements
WHERE
  (query ILIKE '%INSERT INTO checkpoint_logs%' OR
   query ILIKE '%UPDATE checkpoint_logs%' OR
   query ILIKE '%UPSERT%')
  AND total_time > 1000000
ORDER BY total_time DESC
LIMIT 5;
```

Why this matters: It confirms whether slow inserts, such as a missing index on `epoch_id`, `rank_id`, or `timestamp`, are contributing to sync tail latency.

## 4. Rack Power and NIC Audit Checklist
File: `rack_audit.sh`

```bash
#!/bin/bash
# --- BEGIN REMEDIATION: Rack-level saturation audit ---
# Run as root. Logs to /var/log/rack_audit_<ts>.log. Idempotent and non-intrusive.

set -o pipefail

echo "=== $(date -u) ==="
echo "=== GPU POWER & TEMPERATURE (per-GPU) ==="
nvidia-smi -q -d POWER,TEMPERATURE | awk '/^GPU [0-9]+/ { gpu=$3 } /Power Draw/ { printf "GPU %s: %s\n", gpu, $4$5 } /GPU Current Temp/ { printf "GPU %s temp: %s\n", gpu, $5$6 }'

echo -e "\n=== NIC QUEUE DROPS & ERRORS (eth0) ==="
ethtool -S eth0 2>/dev/null | awk '/tx_queue_[0-9]+_drop|tx_errors|rx_errors|rx_missed/ {print}'

echo -e "\n=== KERNEL RETRANSMITS & TCP ABORTS ==="
netstat -s | awk '/retransmitted|aborted|failed/ && !/attempted/ {print}'

echo -e "\n=== PSU & THERMAL STATUS (IPMI fallback) ==="
if command -v ipmitool >/dev/null; then
  ipmitool sdr 2>/dev/null | grep -i -E "(temp|power|fan)" | head -15 || echo "IPMI: no sensors found"
else
  echo "ipmitool not available - skipping hardware telemetry"
fi

echo -e "\n=== TC QUEUE DEPTH & BURST CAPACITY ==="
tc qdisc show dev eth0 2>/dev/null | grep -E "(fq|pfifo_fast|htb)" || echo "No QoS configured"

echo -e "\n=== SYSTEM LOAD AT AUDIT TIME ==="
uptime
# --- END REMEDIATION ---
```

Execution:

```bash
sudo bash rack_audit.sh > /var/log/rack_audit_$(date -u +%Y%m%d_%H%M%S).log 2>&1
```

Interpretation guide:
- `tx_queue_*_drop > 0` means NIC transmit queue overflow. Increase `net.core.netdev_max_backlog`.
- `rx_missed > 0` means RX ring buffer overflow. Increase `net.core.rmem_max`.
- `retransmits/sec > 10` means network loss. Investigate switch buffers or cable integrity.

## 5. Rollback Procedure: Zero-Downtime and CI/CD-Gated
All steps are additive, environment-variable driven, and tested under load.

| Step | Command | Timeout | Verification |
|---|---|---|---|
| 1. Revert sync time | `export CHECKPOINT_SYNC_TIME="14:00"` | Immediate | `echo $CHECKPOINT_SYNC_TIME` returns `14:00` |
| 2. Disable async upload | `export DISABLE_ASYNC_UPLOAD=1` | Immediate | Training log contains `Saving checkpoint synchronously...` |
| 3. Restore blocking OSS sync | Remove `queue_checkpoint_upload()` call and replace it with `model.save_state_dict(..., oss://...)` | <=30s | `pgrep -f ossutil | wc -l` returns `0` |
| 4. Re-enable NCCL timeout for diagnostics only | `export NCCL_TIMEOUT=1800` | Immediate | `python -c "import torch.distributed as dist; print(dist.get_backend().get_timeout())"` returns `1800` |

CI/CD enforcement:

```yaml
# Reject any PR containing NCCL_TIMEOUT in environment files.
- name: Block NCCL_TIMEOUT in env
  run: |
    if grep -r "NCCL_TIMEOUT=" . --include=".env" --include=".sh"; then
      echo "ERROR: NCCL_TIMEOUT is forbidden in env files. Use it only for ad-hoc debugging.";
      exit 1;
    fi
```

## 6. Validation Metrics Dashboard: Prometheus and Grafana
Instrumentation in `sync_worker.py`. Import before FSDP initialization.

```python
from prometheus_client import Counter, Histogram, start_http_server
import time

start_http_server(8000)

OSS_SYNC_LATENCY = Histogram(
    "oss_sync_latency_seconds",
    "OSS checkpoint upload latency (p95 target: <120ms)",
    buckets=[0.05, 0.1, 0.12, 0.2, 0.5, 1.0, 2.0, 5.0]
)
OSS_SYNC_FAILURES = Counter(
    "oss_sync_failures_total",
    "Total OSS sync failures (target: 0)"
)
DB_CHECKPOINT_INSERT_LATENCY = Histogram(
    "db_checkpoint_insert_latency_seconds",
    "PostgreSQL checkpoint_logs insert latency (p99 target: <50ms)",
    buckets=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
)

# In upload function:
start = time.time()
# ... ossutil cp ...
OSS_SYNC_LATENCY.observe(time.time() - start)
```

Grafana alert: `oss_sync_p95_alert.yml`

```yaml
- alert: OSSCheckpointSyncLatencyHigh
  expr: histogram_quantile(0.95, sum(rate(oss_sync_latency_seconds_bucket[1h])) by (le)) > 0.12
  for: 5m
  labels:
    severity: critical
    service: fsdp-checkpoint-sync
  annotations:
    summary: "OSS sync p95 > 120ms for 5m - violates SLA"
    description: "Check OSS bucket region, ossutil version, NIC drops, and RDS load."
```

## Completion Criteria
- Artifacts are idempotent and safe to re-run.
- Region and AZ alignment is explicit where required.
- Alibaba Cloud-native tools are used: `ossutil`, `alicloud_*` Terraform resources, and cloud-native RDS/PgBouncer isolation.
- Rollback is environment-variable driven and zero-downtime where possible.
- Guardrails cover timeouts, retries, logging, error suppression, and CI/CD enforcement.
'''

DEMO_DEPLOYMENT_ARTIFACTS_ML_ONLY = '''# Production Deployment Artifacts: Model Drift False Positive Remediation

These artifacts operationalize the approved Model Drift False Positives plan using refresh-aligned baselines, schema-hash validation, deterministic exit codes, and explicit rollback gates. The core rule is that drift alerts are anchored to data refresh boundaries, not wall-clock time, and schema drift is treated as the dominant source of false-positive model drift signals.

## 1. `refresh_cooldown` Guardrail
File: `alert_suppressor.py`

Key behavior:
- Requires timezone-aware ISO-8601 timestamps.
- Rejects naive timestamps by failing open and emitting `ALERT_COOLDOWN_PARSE_FAILURE`.
- Correlates all suppression decisions with `DATA_REFRESH_ID`.
- Suppresses only alerts within the 24-hour cooldown after a known data refresh.

```python
from datetime import timedelta
from dateutil.parser import parse
import os
import sys


def should_skip_alert(alert_timestamp: str, refresh_timestamp: str, refresh_id: str = "") -> bool:
    """
    Returns True if the alert falls within the 24h cooldown window after data refresh.
    Requires timezone-aware ISO-8601 timestamps, for example: 2024-05-22T03:14:21+00:00.
    Naive timestamps fail open with a warning and metric.
    """
    try:
        now = parse(alert_timestamp)
        if now.tzinfo is None:
            print(f"[WARN] ALERT_TIMESTAMP is naive: {alert_timestamp}; skipping suppression")
            print(f'[METRIC] ALERT_COOLDOWN_PARSE_FAILURE{{refresh_id="{refresh_id}"}} 1')
            return False

        refresh_ts = parse(refresh_timestamp)
        if refresh_ts.tzinfo is None:
            raise ValueError("REFRESH_TIMESTAMP must be timezone-aware")

        cooldown_end = refresh_ts + timedelta(hours=24)
        result = now < cooldown_end
        if result:
            print(f"[INFO] Alert suppressed: {alert_timestamp} < {cooldown_end} (refresh_id={refresh_id})")
        return result

    except Exception as exc:
        print(f"[WARN] Timestamp parse error: {exc}")
        print(f'[METRIC] ALERT_COOLDOWN_PARSE_FAILURE{{refresh_id="{refresh_id}"}} 1')
        return False


if __name__ == "__main__":
    refresh_ts = os.getenv("DATA_REFRESH_TIMESTAMP")
    refresh_id = os.getenv("DATA_REFRESH_ID", "unknown")
    alert_ts = os.getenv("ALERT_TIMESTAMP")

    if not alert_ts:
        print("[ERROR] ALERT_TIMESTAMP env var required")
        sys.exit(1)

    if refresh_ts and should_skip_alert(alert_ts, refresh_ts, refresh_id):
        print("[EVENT] cooldown_suppression")
        sys.exit(0)

    print("[EVENT] alert_proceeding")
    sys.exit(1)
```

Deployment checklist:
- Inject `DATA_REFRESH_TIMESTAMP` and `DATA_REFRESH_ID` at the start of the refresh job.
- Example: `export DATA_REFRESH_ID=v235 && export DATA_REFRESH_TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%S%z)`.
- Wrap alert dispatch with `python alert_suppressor.py && <original_alert_cmd>`.
- Capture `[EVENT]` log lines in the structured collector with `event`, `refresh_id`, and `alert_ts`.
- Instrument `ALERT_COOLDOWN_PARSE_FAILURE` in Datadog or CloudWatch.

## 2. Refresh-Aligned Baseline Query
File: `audit_drift_alignment.sql`

Key behavior:
- Uses explicit latest and previous refresh cohorts instead of fragile `LIMIT/OFFSET` windows.
- Compares `schema_hash` values before treating feature movement as model drift.
- Returns actionable diagnoses: `SCHEMA_MISMATCH`, `HIGH_MEAN_SHIFT`, `HIGH_NULL_DRIFT`, or `OK`.

```sql
-- Audit query: validate drift windows are refresh-aligned and schema-stable.
WITH ranked_refreshes AS (
  SELECT
    refresh_id,
    refresh_ts,
    schema_hash,
    ROW_NUMBER() OVER (ORDER BY refresh_ts DESC) AS rn
  FROM feature_summary_history
  WHERE refresh_ts IS NOT NULL
    AND schema_hash IS NOT NULL
),
latest AS (
  SELECT refresh_id, refresh_ts, schema_hash
  FROM ranked_refreshes
  WHERE rn = 1
),
previous AS (
  SELECT refresh_id, refresh_ts, schema_hash
  FROM ranked_refreshes
  WHERE rn = 2
),
paired_features AS (
  SELECT
    l.refresh_id AS curr_refresh_id,
    p.refresh_id AS prev_refresh_id,
    f.feature_name,
    ABS(f.mean_value - pf.mean_value) / NULLIF(pf.std_value, 0) AS mean_z_diff,
    ABS(f.null_rate - pf.null_rate) AS null_drift,
    f.schema_hash AS curr_schema_hash,
    pf.schema_hash AS prev_schema_hash
  FROM feature_summary_history AS f
  INNER JOIN feature_summary_history AS pf
    ON f.feature_name = pf.feature_name
  CROSS JOIN latest AS l
  CROSS JOIN previous AS p
  WHERE f.refresh_id = l.refresh_id
    AND pf.refresh_id = p.refresh_id
)
SELECT
  curr_refresh_id,
  prev_refresh_id,
  feature_name,
  ROUND(mean_z_diff, 3) AS mean_z_diff,
  ROUND(null_drift, 4) AS null_drift,
  curr_schema_hash,
  prev_schema_hash,
  CASE
    WHEN curr_schema_hash != prev_schema_hash THEN 'SCHEMA_MISMATCH'
    WHEN mean_z_diff > 3 THEN 'HIGH_MEAN_SHIFT'
    WHEN null_drift > 0.02 THEN 'HIGH_NULL_DRIFT'
    ELSE 'OK'
  END AS diagnosis,
  CASE
    WHEN curr_schema_hash != prev_schema_hash THEN 'Reject current refresh; investigate schema change'
    WHEN mean_z_diff > 3 OR null_drift > 0.02 THEN 'Confirm with pre_drift_validator.py before retraining'
    ELSE 'No action required'
  END AS recommendation
FROM paired_features
WHERE curr_schema_hash != prev_schema_hash
   OR mean_z_diff > 3
   OR null_drift > 0.02
ORDER BY
  CASE diagnosis
    WHEN 'SCHEMA_MISMATCH' THEN 1
    WHEN 'HIGH_MEAN_SHIFT' THEN 2
    ELSE 3
  END,
  mean_z_diff DESC;
```

Deployment checklist:
- Run after `feature_summary_history` write completes.
- Enforce non-null `refresh_ts` and `schema_hash` with DBT tests: `not_null` and `dbt_utils.expression_is_true("schema_hash != ''")`.
- Alert on `diagnosis IN ('SCHEMA_MISMATCH', 'HIGH_MEAN_SHIFT')`.
- Never alert on wall-clock recency alone.
- Store `schema_hash` in `refresh_metadata` with `status = 'valid'` for fallback queries.

## 3. Pre-Drift Validation Gate
File: `pre_drift_validator.py`

Key behavior:
- Fails fast on top-level or per-feature `schema_hash` mismatch.
- Computes numeric stability, null-rate drift, and categorical cardinality stability.
- Emits machine-readable `status`, `severity`, and refresh IDs.

```python
import argparse
import json
import sys


def validate_feature_coherence(prev_stats: dict, curr_stats: dict, feature_name: str) -> dict:
    report = {"feature": feature_name, "issues": [], "severity": "info", "status": "PASS"}

    if prev_stats.get("schema_hash") != curr_stats.get("schema_hash"):
        report["issues"].append(
            f"schema_hash_mismatch: {prev_stats.get('schema_hash')} != {curr_stats.get('schema_hash')}"
        )
        report["severity"] = "critical"
        report["status"] = "FAIL"
        return report

    if "mean" in prev_stats and "mean" in curr_stats:
        mean_delta_z = abs(curr_stats["mean"] - prev_stats["mean"]) / max(1e-6, prev_stats.get("std", 1))
        std_ratio = curr_stats.get("std", 0) / max(1e-6, prev_stats.get("std", 1))
        if mean_delta_z > 3:
            report["issues"].append(f"mean_shift_z={round(mean_delta_z, 2)} > 3")
        if abs(std_ratio - 1) > 0.25:
            report["issues"].append(f"std_ratio={round(std_ratio, 2)} outside [0.75, 1.25]")

    null_delta = abs(curr_stats.get("null_rate", 0) - prev_stats.get("null_rate", 0))
    if null_delta > 0.05:
        report["issues"].append(f"null_rate_delta={round(null_delta, 4)} > 0.05")

    if "unique_values" in curr_stats and "unique_values" in prev_stats:
        prev_card = len(prev_stats["unique_values"])
        curr_card = len(curr_stats["unique_values"])
        card_ratio = curr_card / max(1, prev_card)
        new_values = set(curr_stats["unique_values"]) - set(prev_stats.get("unique_values", []))
        if new_values and prev_card > 10:
            preview = list(new_values)[:3]
            suffix = "..." if len(new_values) > 3 else ""
            report["issues"].append(f"new_values={preview}{suffix}")
        if not (0.9 <= card_ratio <= 1.1):
            report["issues"].append(f"cardinality_ratio={round(card_ratio, 2)} outside [0.9, 1.1]")

    if report["issues"]:
        report["status"] = "FAIL"
        report["severity"] = (
            "critical"
            if any("schema" in issue or "mean" in issue for issue in report["issues"])
            else "warning"
        )
        raise ValueError(f"{report['severity'].upper()}: {feature_name} - {report['issues']}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prev", required=True, help="Path to JSON with previous refresh stats")
    parser.add_argument("--curr", required=True, help="Path to JSON with current refresh stats")
    args = parser.parse_args()

    try:
        with open(args.prev, encoding="utf-8") as prev_file:
            prev = json.load(prev_file)
        with open(args.curr, encoding="utf-8") as curr_file:
            curr = json.load(curr_file)

        if prev.get("schema_hash") != curr.get("schema_hash"):
            raise ValueError(f"SCHEMA_MISMATCH: {prev.get('schema_hash')} != {curr.get('schema_hash')}")

        reports = []
        for feature_name in prev.keys() & curr.keys():
            if isinstance(prev[feature_name], dict) and isinstance(curr[feature_name], dict):
                reports.append(validate_feature_coherence(prev[feature_name], curr[feature_name], feature_name))

        output = {
            "status": "PASS",
            "refresh_id_prev": prev.get("refresh_id"),
            "refresh_id_curr": curr.get("refresh_id"),
            "reports": reports,
        }
        print(json.dumps(output, indent=2))
        sys.exit(0)

    except Exception as exc:
        output = {
            "status": "FAIL",
            "error": str(exc),
            "refresh_id_prev": prev.get("refresh_id") if "prev" in locals() else None,
            "refresh_id_curr": curr.get("refresh_id") if "curr" in locals() else None,
        }
        print(json.dumps(output, indent=2))
        sys.exit(1)
```

Deployment checklist:
- Input JSON must include top-level `schema_hash` and `refresh_id`.
- Enforce that requirement in the upstream stats collector.
- On `status = "FAIL"` with `severity = "critical"`, emit `DATA_INCOHERENCE` and halt the pipeline.
- On `severity = "warning"`, route to low-priority triage such as `#ml-monitoring-warnings`.

## 4. Rollback and Safety Protocols
Embedded logic only; no separate artifact is required.

| Protocol | Enforcement Mechanism |
|---|---|
| Auto-retrain blocked until Phase 2 passes | Airflow DAG uses `ShortCircuitOperator` on `pre_drift_validator.py` exit code `0`; `TriggerDagRunOperator` for retrain is downstream-only. |
| `DRIFT_SUSPECTED` vs. `DRIFT_CONFIRMED` | Alert payload generator sets `severity = "info"` when cooldown is active, `severity = "critical"` when `pre_drift_validator.py` passes and at least two features have `mean_z_diff > 3`, otherwise `severity = "warning"`. |
| Schema drift fallback | Ingestion validates `schema_hash` against `refresh_metadata`; on mismatch, log `SCHEMA_MISMATCH`, exit with code `124`, and query the latest `status = 'valid'` refresh. |

Fallback query:

```sql
SELECT *
FROM features
WHERE refresh_id = (
  SELECT refresh_id
  FROM refresh_metadata
  WHERE status = 'valid'
  ORDER BY refresh_ts DESC
  LIMIT 1
);
```

## 5. Terraform Baseline Versioning
File: `baseline_version.tf`

Key behavior:
- Uses `refresh_id` as the drift baseline anchor.
- Clusters by `refresh_id` and `feature_name`.
- Labels the table so reviewers can distinguish refresh-scoped baselines from time-scoped baselines.

```hcl
# BigQuery: drift baseline table - refresh_id-aligned and schema-hash-aware.
resource "google_bigquery_table" "drift_baseline" {
  dataset_id          = "ml_monitoring"
  table_id            = "baseline_v2"
  description         = "Refresh-aligned drift baselines. Partitioned and clustered by refresh_id for exact-cohort querying."
  deletion_protection = false

  time_partitioning {
    type = "DAY"
  }

  clustering = ["refresh_id", "feature_name"]

  labels = {
    owner          = "ml-platform"
    purpose        = "drift-monitoring"
    refresh_anchor = "true"
  }

  schema = jsonencode([
    {
      name        = "refresh_id"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "Immutable ID of the data refresh cohort, for example v235"
    },
    {
      name = "feature_name"
      type = "STRING"
      mode = "REQUIRED"
    },
    {
      name = "mean_value"
      type = "FLOAT64"
      mode = "NULLABLE"
    },
    {
      name        = "schema_hash"
      type        = "STRING"
      mode        = "REQUIRED"
      description = "SHA256 of feature schema definition at refresh time"
    }
  ])
}
```

Usage guarantee:

```sql
SELECT *
FROM ml_monitoring.baseline_v2
WHERE refresh_id IN ('v235', 'v234');
```

Never use partition time as the drift anchor:

```sql
-- Forbidden for drift baseline comparison:
-- WHERE _PARTITIONTIME > ...
```

## Completion Criteria
- Drift checks are refresh-bound, not time-bound.
- `schema_hash` mismatch halts ingestion and blocks retraining.
- Alert cooldown failure is fail-open with explicit observability.
- Schema mismatch and data incoherence are fail-closed with deterministic exit codes.
- Artifacts are lintable, unit-testable with mocked I/O, and safe to version-control.
'''

DEMO_ARBITRATOR_INFRA_ONLY = {
    "merged_plan": DEMO_INFRA_PLAN_INFRA_ONLY,
    "conflicts_detected": False,
    "conflict_resolution": "Only one specialist was invoked. No conflicts to resolve.",
    "scores": {"coverage": 0.82, "feasibility": 0.90, "risk_awareness": 0.78}
}

DEMO_ARBITRATOR_ML_ONLY = {
    "merged_plan": DEMO_ML_PLAN_ML_ONLY,
    "conflicts_detected": False,
    "conflict_resolution": "Only one specialist was invoked. No conflicts to resolve.",
    "scores": {"coverage": 0.85, "feasibility": 0.88, "risk_awareness": 0.80}
}

DEMO_REFLECTION = {
    "lesson_id": "mem_006",
    "lesson_text": "When a distributed training failure correlates with a specific time window (14:00 UTC), the first investigation should be network/storage latency patterns, not parameter tuning. Async checkpointing is a structural fix; timeout increases are symptomatic fixes.",
    "category": "operational",
    "confidence_score": 0.89
}

DEMO_BENCHMARK_RESULTS = {
    "multi_domain": {
        "single_agent": {
            "latency_seconds": 8.4,
            "plan_quality_score": 0.62,
            "token_cost": 1.0
        },
        "swarm": {
            "latency_seconds": 14.2,
            "plan_quality_score": 0.81,
            "token_cost": 2.8,
            "routing_correct": True,
            "memory_lessons_injected": 1,
            "debate_triggered": True
        },
        "honest_assessment": "28% quality improvement at 69% latency overhead and 2.8x token cost. Swarm is not faster — it is more thorough on complex cross-domain problems."
    },
    "infra_only": {
        "single_agent": {
            "latency_seconds": 7.1,
            "plan_quality_score": 0.70,
            "token_cost": 1.0
        },
        "swarm": {
            "latency_seconds": 9.8,
            "plan_quality_score": 0.75,
            "token_cost": 2.0,
            "routing_correct": True,
            "memory_lessons_injected": 0,
            "debate_triggered": False
        },
        "honest_assessment": "7% quality improvement at 38% latency overhead. Swarm avoids unnecessary debate when only one domain is involved."
    },
    "ml_only": {
        "single_agent": {
            "latency_seconds": 7.5,
            "plan_quality_score": 0.68,
            "token_cost": 1.0
        },
        "swarm": {
            "latency_seconds": 10.1,
            "plan_quality_score": 0.74,
            "token_cost": 2.0,
            "routing_correct": True,
            "memory_lessons_injected": 0,
            "debate_triggered": False
        },
        "honest_assessment": "9% quality improvement at 35% latency overhead. Correct routing prevents wasted specialist calls."
    }
}

DEMO_ROUTER_OUTPUTS = {
    "multi_domain": {
        "selected_agents": [
            "ml_engineer",
            "infrastructure_analyst",
            "loop_engineer",
            "performance_profiler",
            "capacity_planner",
            "risk_analyst",
            "cost_analyst",
        ],
        "routing_rationale": (
            "NCCL timeout with checkpoint sync, OSS latency, PostgreSQL p99, and "
            "rack power budget indicates ML, infrastructure, loop, performance, "
            "and capacity concerns. Risk and cost are always included."
        ),
        "complexity": "high",
    },
    "infra_only": {
        "selected_agents": [
            "infrastructure_analyst",
            "capacity_planner",
            "risk_analyst",
            "cost_analyst",
        ],
        "routing_rationale": (
            "Kubernetes GPU autoscaling failure is infrastructure and capacity "
            "focused. Risk and cost are always included."
        ),
        "complexity": "medium",
    },
    "ml_only": {
        "selected_agents": [
            "ml_engineer",
            "data_scientist",
            "loop_engineer",
            "risk_analyst",
            "cost_analyst",
        ],
        "routing_rationale": (
            "Model drift false positives involve ML monitoring, data quality, and "
            "feedback loop thresholds. Risk and cost are always included."
        ),
        "complexity": "medium",
    },
}


def get_demo_scenario(scenario_name: str) -> Dict:
    """Return pre-recorded demo data for a given scenario."""
    if scenario_name == "multi_domain":
        return {
            "triage": DEMO_TRIAGE_MULTI_DOMAIN,
            "ml_plan": DEMO_ML_PLAN_MULTI_DOMAIN,
            "infra_plan": DEMO_INFRA_PLAN_MULTI_DOMAIN,
            "arbitrator": DEMO_ARBITRATOR_MULTI_DOMAIN,
            "reflection": DEMO_REFLECTION,
            "benchmark": DEMO_BENCHMARK_RESULTS["multi_domain"]
        }
    elif scenario_name == "infra_only":
        return {
            "triage": DEMO_TRIAGE_INFRA_ONLY,
            "ml_plan": "[NOT INVOKED — routing was infrastructure_analyst only]",
            "infra_plan": DEMO_INFRA_PLAN_INFRA_ONLY,
            "arbitrator": DEMO_ARBITRATOR_INFRA_ONLY,
            "reflection": {
                "lesson_id": "mem_007",
                "lesson_text": "Kubernetes GPU autoscaling failures are often CRD sync issues, not autoscaler logic bugs. Always verify CRD consistency before scaling infrastructure.",
                "category": "architectural",
                "confidence_score": 0.86
            },
            "benchmark": DEMO_BENCHMARK_RESULTS["infra_only"]
        }
    elif scenario_name == "ml_only":
        return {
            "triage": DEMO_TRIAGE_ML_ONLY,
            "ml_plan": DEMO_ML_PLAN_ML_ONLY,
            "infra_plan": "[NOT INVOKED — routing was ml_engineer only]",
            "arbitrator": DEMO_ARBITRATOR_ML_ONLY,
            "reflection": {
                "lesson_id": "mem_008",
                "lesson_text": "Model drift false positives after data refresh are often caused by upstream schema changes, not model degradation. Always validate feature distributions before triggering retraining.",
                "category": "operational",
                "confidence_score": 0.91
            },
            "benchmark": DEMO_BENCHMARK_RESULTS["ml_only"]
        }
    else:
        raise ValueError(f"Unknown scenario: {scenario_name}")


def build_demo_result(scenario_name: str, memory_injected: List[Dict] | None = None) -> Dict:
    """Construct a synthetic swarm result from demo data for structural testing."""
    demo = get_demo_scenario(scenario_name)
    triage = demo["triage"]
    router = DEMO_ROUTER_OUTPUTS[scenario_name]
    selected_agents = router["selected_agents"]
    agents_used = [
        "triage",
        "task_router",
        *selected_agents,
        "arbitrator",
        "deployment_engineer",
        "prompt_engineer",
    ]

    def now() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    trace = [
        {
            "timestamp": now(),
            "agent": "Major General",
            "agent_id": "phase",
            "action": "phase",
            "details": {"phase": "System 1", "label": "Fast Triage"},
        },
        {
            "timestamp": now(),
            "agent": AGENT_DISPLAY_NAMES["triage"],
            "agent_id": "triage",
            "action": "classify",
            "details": {
                "routing_decision": triage["routing_decision"],
                "confidence": triage["confidence_score"],
            },
        },
        {
            "timestamp": now(),
            "agent": "Major General",
            "agent_id": "phase",
            "action": "phase",
            "details": {"phase": "System 1.5", "label": "Task Routing"},
        },
        {
            "timestamp": now(),
            "agent": AGENT_DISPLAY_NAMES["task_router"],
            "agent_id": "task_router",
            "action": "route",
            "details": router,
        },
        {
            "timestamp": now(),
            "agent": "Major General",
            "agent_id": "phase",
            "action": "phase",
            "details": {"phase": "System 2", "label": "Specialist Deliberation"},
        },
    ]
    for agent_id in selected_agents:
        trace.append(
            {
                "timestamp": now(),
                "agent": AGENT_DISPLAY_NAMES[agent_id],
                "agent_id": agent_id,
                "action": "generate_plan",
                "details": {"latency_seconds": 4.0},
            }
        )
    if scenario_name == "multi_domain":
        trace.append(
            {
                "timestamp": now(),
                "agent": AGENT_DISPLAY_NAMES["ml_engineer"],
                "agent_id": "ml_engineer",
                "action": "rebuttal",
                "details": {},
            }
        )
        trace.append(
            {
                "timestamp": now(),
                "agent": AGENT_DISPLAY_NAMES["infrastructure_analyst"],
                "agent_id": "infrastructure_analyst",
                "action": "rebuttal",
                "details": {},
            }
        )
    trace.append(
        {
            "timestamp": now(),
            "agent": AGENT_DISPLAY_NAMES["arbitrator"],
            "agent_id": "arbitrator",
            "action": "arbitrate",
            "details": demo["arbitrator"].get("scores", {}),
        }
    )
    trace.append(
        {
            "timestamp": now(),
            "agent": "Major General",
            "agent_id": "phase",
            "action": "phase",
            "details": {"phase": "System 3", "label": "Deployment & Refinement"},
        }
    )
    trace.append(
        {
            "timestamp": now(),
            "agent": AGENT_DISPLAY_NAMES["deployment_engineer"],
            "agent_id": "deployment_engineer",
            "action": "generate_artifacts",
            "details": {"latency_seconds": 3.4},
        }
    )
    trace.append(
        {
            "timestamp": now(),
            "agent": AGENT_DISPLAY_NAMES["prompt_engineer"],
            "agent_id": "prompt_engineer",
            "action": "refine_output",
            "details": {"latency_seconds": 2.1},
        }
    )

    selected_names = ", ".join(AGENT_DISPLAY_NAMES[agent_id] for agent_id in selected_agents)
    header = f"[System 2 Deliberation - {len(selected_agents)} specialists engaged: {selected_names}]"
    arbitrated_plan = demo["arbitrator"]["merged_plan"]
    if not arbitrated_plan.startswith("[System 2 Deliberation"):
        arbitrated_plan = f"{header}\n\n{arbitrated_plan}"

    if scenario_name == "multi_domain":
        deployment_artifacts = DEMO_DEPLOYMENT_ARTIFACTS_MULTI_DOMAIN
        final_plan = deployment_artifacts
    elif scenario_name == "ml_only":
        deployment_artifacts = DEMO_DEPLOYMENT_ARTIFACTS_ML_ONLY
        final_plan = deployment_artifacts
    else:
        deployment_artifacts = arbitrated_plan
        final_plan = arbitrated_plan

    return {
        "plan": final_plan,
        "final_plan": final_plan,
        "trace": trace,
        "session_trace": trace,
        "total_latency": 18.8 if scenario_name == "multi_domain" else 12.4,
        "agents_used": agents_used,
        "selected_agents": selected_agents,
        "routing_rationale": router["routing_rationale"],
        "routing_complexity": router["complexity"],
        "debate_lock": demo["arbitrator"].get("conflicts_detected", False),
        "debate_triggered": demo["arbitrator"].get("conflicts_detected", False),
        "arbitration_scores": demo["arbitrator"].get("scores", {}),
        "arbitrated_plan": arbitrated_plan,
        "deployment_artifacts": deployment_artifacts,
        "memory_injected": memory_injected or [],
        "scenario": scenario_name,
        "demo": True,
    }
