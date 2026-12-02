"""Why normalization-folded INT8 image models run faster than the external ones on the NPU.

The matrix run of 2026-11-27 (and every later NPU int8 vs int8_folded
comparison) shows ``*_int8_folded`` consistently *faster* than ``*_int8`` at
batch 1, even though the folded graph has more nodes (the mean-pad ``Concat``
pair the fold inserts before the first convolution, plus its Q/DQ pairs).
Regenerates the op-level evidence ``docs/npu.md`` ("Why the folded INT8
models are faster on the NPU") cites and writes it to
``docs/findings/npu_fold_speed.json``. Nothing under ``models/`` is changed.

Steps (QNN HTP, strict mode, burst):

1. For the chosen model (default MobileNetV2), create a session for the
   external and the folded INT8 batch-1 file with the QNN EP profiler at
   ``profiling_level=detailed`` and run a warm-up plus a timed batch of
   inferences on each, with a fixed input.
2. Parse the per-op ``NODE`` rows (HTP cycles) out of each profile. An
   identifier looks like ``/conv1/Conv_token_1:OpId_26 (cycles)``; the
   ``_token_N`` and ``:OpId_M`` parts are HTP-internal and differ between the
   two graphs (the folded graph's extra ``Concat`` pair shifts every later
   op id), so cycles are summed by the ONNX node name alone
   (:func:`logical_op_name`, :func:`aggregate_by_logical_op`).
3. Diff the two aggregates (:func:`diff_op_cycles`): the shared backbone
   nodes by name, plus whatever is unique to one side (the folded graph's
   padding ops; a dead op the external graph's padded convolution needed and
   the folded one does not, if any).

Latencies and HTP cycle counts vary between sessions; everything else
(which ops exist, which node the time differences land on) is structural
and reproducible.

Usage:
    python scripts/investigate_fold_speed.py [--model NAME] [--runs N] [--output FILE]
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from common.model_registry import MODELS_DIR, relative_path  # noqa: E402
from common.qnn_log import parse_qnn_profile_csv  # noqa: E402

OUTPUT = REPO_ROOT / "docs" / "findings" / "npu_fold_speed.json"
FINDINGS_VERSION = "1.0.0"
DEFAULT_MODEL = "mobilenetv2"
VARIANTS = ("int8", "int8_folded")
WARMUP, RUNS = 20, 50

# An HTP NODE profile identifier is "<node name>[_token_N]:OpId_M (cycles)";
# the node name itself may contain ":" (none observed) but never "_token_<digits>:OpId_".
_IDENTIFIER_RE = re.compile(r"^(?P<name>.*?)(?:_token_\d+)?:OpId_\d+ \(cycles\)$")


def logical_op_name(identifier: str) -> str:
    """The ONNX node name inside an HTP profile identifier, without the token/OpId suffix.

    ``"/conv1/Conv_token_1:OpId_26 (cycles)"`` -> ``"/conv1/Conv"``. An
    identifier that does not match the pattern (e.g. ``"Input OpId_2
    (cycles)"``, which the profiler emits with no colon) is returned as is.
    """
    m = _IDENTIFIER_RE.match(identifier)
    return m.group("name") if m else identifier


def aggregate_by_logical_op(op_cycles: dict[str, float]) -> dict[str, float]:
    """Sum HTP cycles of every profile identifier onto its logical op name.

    One ONNX node can become several HTP ops (several ``_token_N`` entries);
    summing gives the total cost attributed to that node.
    """
    out: dict[str, float] = {}
    for identifier, cycles in op_cycles.items():
        name = logical_op_name(identifier)
        out[name] = out.get(name, 0.0) + cycles
    return out


def diff_op_cycles(a: dict[str, float], b: dict[str, float]) -> list[dict[str, Any]]:
    """Per logical op: cycles in ``a``, in ``b``, and the difference (b - a).

    Rows present in only one side get ``None`` for the other and no delta.
    Sorted by |delta| descending (rows unique to one side last, by their own
    cycle count descending).
    """
    rows = []
    for name in sorted(set(a) | set(b)):
        ca, cb = a.get(name), b.get(name)
        delta = (cb - ca) if (ca is not None and cb is not None) else None
        rows.append({"op": name, "cycles_a": ca, "cycles_b": cb, "delta": delta})
    rows.sort(key=lambda r: abs(r["delta"]) if r["delta"] is not None
              else max(r["cycles_a"] or 0, r["cycles_b"] or 0), reverse=True)
    return rows


def log(message: str) -> None:
    print(message, flush=True)


def profile_variant(npu, model_path: Path, csv_path: Path, runs: int) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    from common.ort_qnn import htp_backend_path, qnn_npu_session_options

    csv_path.unlink(missing_ok=True)
    options = {"backend_path": str(htp_backend_path()), "htp_performance_mode": "burst",
               "profiling_level": "detailed", "profiling_file_path": str(csv_path)}
    so = qnn_npu_session_options(npu, options, strict=True)
    session = ort.InferenceSession(str(model_path), sess_options=so)
    input_meta = session.get_inputs()[0]
    rng = np.random.default_rng(20261202)
    feed = {input_meta.name: rng.random(input_meta.shape, dtype=np.float32)}
    for _ in range(WARMUP):
        session.run(None, feed)
    start = time.perf_counter()
    for _ in range(runs):
        session.run(None, feed)
    wall_ms_per_run = (time.perf_counter() - start) * 1000 / runs
    session = None
    gc.collect()

    profile = parse_qnn_profile_csv(csv_path.read_text(encoding="utf-8", errors="replace"))
    by_op = aggregate_by_logical_op(profile["op_cycles_median"])
    return {
        "wall_clock_ms_per_run": wall_ms_per_run,
        "accelerator_execute_us": profile["accelerator_execute_us"],
        "rpc_execute_us": profile["rpc_execute_us"],
        "qnn_execute_us": profile["qnn_execute_us"],
        "inferences_in_profile": profile["inferences"],
        "op_count": len(by_op),
        "cycles_total": sum(by_op.values()),
        "by_op": by_op,
    }


def investigate(model: str, runs: int, work_dir: Path) -> dict[str, Any]:
    from common.ort_qnn import list_devices, power_state, qnn_versions, register_qnn, select_qnn_npu

    import onnxruntime as ort

    register_qnn()
    npu = select_qnn_npu(list_devices())
    work_dir.mkdir(parents=True, exist_ok=True)

    variants: dict[str, Any] = {}
    for variant in VARIANTS:
        path = MODELS_DIR / relative_path(model, variant, 1)
        log(f"{model} {variant}: {runs} runs, detailed QNN profiling")
        csv_path = work_dir / f"{model}_{variant}_b1.csv"
        variants[variant] = {"file": path.name, "size_bytes": path.stat().st_size,
                              **profile_variant(npu, path, csv_path, runs)}

    ext, fold = variants["int8"], variants["int8_folded"]
    diff = diff_op_cycles(ext["by_op"], fold["by_op"])
    return {
        "findings_version": FINDINGS_VERSION,
        "description": f"Why {model} int8_folded is faster than int8 on the NPU (QNN HTP); "
                       "written by scripts/investigate_fold_speed.py",
        "environment": {"onnxruntime": ort.__version__, **qnn_versions(),
                         "power": power_state()},
        "model": model,
        "runs": runs,
        "variants": {k: {key: v for key, v in val.items() if key != "by_op"}
                     for k, val in variants.items()},
        "cycles_total_delta": fold["cycles_total"] - ext["cycles_total"],
        "op_cycle_diff_top20": diff[:20],
        "ops_only_in_external": [r["op"] for r in diff if r["cycles_b"] is None],
        "ops_only_in_folded": [r["op"] for r in diff if r["cycles_a"] is None],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model name (default: mobilenetv2)")
    parser.add_argument("--runs", type=int, default=RUNS, help=f"timed runs per variant (default: {RUNS})")
    parser.add_argument("--work-dir", type=Path, default=None,
                         help="where profile CSVs go (default: a temp directory)")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                         help="findings JSON (default: docs/findings/npu_fold_speed.json)")
    args = parser.parse_args(argv)

    from common.platform_guard import NonNativeInterpreterError, require_native_arm64

    try:
        require_native_arm64()
    except NonNativeInterpreterError as exc:
        print(exc, file=sys.stderr)
        return 2

    started = time.monotonic()
    if args.work_dir is not None:
        findings = investigate(args.model, args.runs, args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="edgebench-fold-speed-") as tmp:
            findings = investigate(args.model, args.runs, Path(tmp))
    findings["duration_s"] = round(time.monotonic() - started, 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(findings, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
