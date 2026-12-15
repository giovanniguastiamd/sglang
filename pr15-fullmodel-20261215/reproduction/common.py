"""CPU-only contract helpers for PR-15 preparation and result validation."""
import hashlib
import json
import math
import subprocess
from pathlib import Path

CHANGED = [
    "benchmark/kernels/bench_hc_fused_schedule.py",
    "python/sglang/kernels/ops/gemm/hc_fused_flydsl.py",
    "test/registered/kernels/ops/gemm/test_hc_fused_flydsl.py",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def validate_plan(plan):
    for field in ("base_sha", "public_head", "public_parent", "model_revision"):
        if len(plan[field]) != 40 or any(c not in "0123456789abcdef" for c in plan[field]):
            raise ValueError(f"Invalid pinned revision: {field}")
    if plan["order"] != ["A", "B", "B", "A"] or plan["rounds"] < 3:
        raise ValueError("The protocol requires at least three ABBA blocks")
    batches = plan["batch_sizes"]
    if len(set(batches)) != len(batches) or not {64, 80, 96, 112} <= set(batches):
        raise ValueError("Missing or duplicated primary batches")
    if min(batches) < 1 or plan["output_len"] < 2:
        raise ValueError("Invalid workload")
    capacity = max(batches) * (plan["input_len"] + plan["output_len"])
    if capacity > plan["max_total_tokens"] or max(batches) > plan["max_running_requests"]:
        raise ValueError("Configured cache/request budget cannot hold the largest case")
    if plan["cuda_graph_config"]["decode"]["backend"] != "full":
        raise ValueError("Decode graphs must be enabled")
    if plan["case_warmups"] < 1 or plan["case_repeats"] < 3:
        raise ValueError("Warmup/repetition contract not met")
    return plan


def selected(rows, k, rank, ni, dtype, provided):
    if (k, rank, ni, dtype) != (10240, 320, 4, "torch.bfloat16"):
        return [False, False]
    return [rows == 64 and provided, rows in (80, 112)]


def check_checkout(checkout, arm, manifest):
    # This contract works for clean git-archive exports and does not rely on a
    # writable git index or platform-specific newline filters.
    checkout = Path(checkout).resolve()
    for name, expected in manifest["source_hashes"][arm].items():
        if digest(checkout / name) != expected:
            raise ValueError(f"Source drift in {arm}: {name}")
    return checkout


def finite_positive(value):
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0
