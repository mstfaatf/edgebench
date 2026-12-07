"""Build the dashboard's static JSON datasets from the published results.

Inputs (nothing else is read):

- benchmarks/results/published/latency/: the published latency results, their
  latency CSVs, provenance.json and the two suite manifests
  (scripts/publish_suites.py);
- benchmarks/results/published/accuracy/: the ImageNetV2 accuracy results and
  the autoencoder's anomaly-detection results;
- docs/findings/npu_finalization_external.json: the engine runs of the
  external-normalization INT8 files at batch 8 with and without graph
  finalization mode 1 (an earlier run set, not part of the published results),
  shown next to the published folded runs in the finalization dataset.

Output: one JSON file per dataset in dashboard/data/ (``--output``), each
checked against its schema in schemas/site-data/. The output is deterministic:
keys sorted, rows in a fixed order, every float rounded to ``DIGITS`` decimal
places, and no timestamps other than those recorded in the data. Building twice
gives byte-identical files. Datasets and the meaning of every field:
docs/site-data.md.

Every latency figure aggregates the 3 published attempts (repetitions) of a
configuration: the per-attempt value is the result's pooled statistic over all
its measured iterations (3 trials x 100 iterations), and the dataset reports the
median of the 3 attempts, with the min and max across attempts.

Platform-independent: needs pandas and jsonschema, runs anywhere.

Usage:
    python scripts/build_site_data.py [--output DIR] [--check]

--check builds into a temporary directory and fails (exit 1) if any file
differs from the one in the output directory (the committed data is current).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import jsonschema
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.model_registry import IMPORTED_MODELS, MODELS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = REPO_ROOT / "benchmarks" / "results" / "published"
LATENCY_DIR = PUBLISHED / "latency"
ACCURACY_DIR = PUBLISHED / "accuracy"
DEFAULT_OUTPUT = REPO_ROOT / "dashboard" / "data"
SCHEMA_DIR = REPO_ROOT / "schemas" / "site-data"
FINALIZATION_EXTERNAL = REPO_ROOT / "docs" / "findings" / "npu_finalization_external.json"

# Schema version of each dataset (schemas/site-data/<dataset>.v<version>.schema.json).
# A dataset's version changes only when its own shape changes.
DATASET_VERSIONS = {
    "headline": "1.1.0",
    "batch": "1.4.0",
    "finalization": "1.3.0",
    "init": "1.2.0",
    "accuracy": "1.2.0",
    "accuracy_vs_speed": "1.1.0",
    "variants": "1.2.0",
    "sustained": "1.3.0",
    "spikes": "1.3.0",
    "meta": "1.2.0",
}
# Version of the measurement method the published numbers follow
# (docs/methodology.md). Bumped when a change makes new numbers incomparable
# with older ones.
METHODOLOGY_VERSION = "1.0.0"
DIGITS = 4

CELLS = ("cpu_fp32", "cpu_int8", "npu_int8", "npu_fp16")
MODEL_ORDER = ("mobilenetv2", "resnet18", "efficientnet_lite0", "conv1d_autoencoder")
DISPLAY_NAMES = {**{k: v.display_name for k, v in MODELS.items()},
                 **{k: v.display_name for k, v in IMPORTED_MODELS.items()}}
CELL_NAMES = {"cpu_fp32": "CPU FP32", "cpu_int8": "CPU INT8", "npu_int8": "NPU INT8",
              "npu_fp16": "NPU FP16"}
# The models whose speedups the headline summarizes as a range.
IMAGE_CLASSIFICATION_MODELS = tuple(m for m in MODEL_ORDER if m in MODELS)
SPEEDUPS = (("npu_int8_vs_cpu_fp32", "npu_int8", "cpu_fp32"),
            ("npu_int8_vs_cpu_int8", "npu_int8", "cpu_int8"),
            ("npu_fp16_vs_cpu_fp32", "npu_fp16", "cpu_fp32"))
AE_INT8_NOTE = (
    "The INT8 model detects anomalies better than FP32 because its input range, fixed by "
    "calibration on anomaly-free training data, clips out-of-range points: the clipping acts "
    "as a range check. It is not a better model; FP32 reconstructs the input more faithfully "
    "(docs/autoencoder.md).")


# ---------------------------------------------------------------- reading


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def nearest_rank(values: list[float], p: float) -> float:
    """Nearest-rank percentile, as the engine computes it (docs/results-schema.md)."""
    ordered = sorted(values)
    rank = max(1, math.ceil(p * len(ordered) / 100))
    return ordered[rank - 1]


def cell_of(configuration: dict[str, Any]) -> str:
    return f"{configuration['provider']}_{configuration['compute_precision']}"


def normalization_of(model: str, variant: str) -> str:
    """'folded' or 'external' for the image models, 'single' for the autoencoder."""
    if model in IMPORTED_MODELS:
        return "single"
    return "folded" if variant.endswith("_folded") else "external"


def attempt_record(conf: dict[str, Any], attempt: dict[str, Any], doc: dict[str, Any],
                   latencies: list[float]) -> dict[str, Any]:
    """One row of the attempts table: a published result reduced to what the site needs."""
    c = conf["configuration"]
    stats = doc["timing"]["aggregate"]["stats"]
    if nearest_rank(latencies, 50) != stats["p50_ms"]:
        raise ValueError(f"{attempt['result']}: p50 of latencies.csv differs from the result")
    spikes = doc["timing"]["aggregate"]["spikes"]
    pp = doc["timing"].get("profiled_pass")
    init = doc["timing"]["session_init"]["summary"]
    codes = {w["code"] for w in doc["warnings"]}
    notes = {n["code"] for n in doc.get("notes", [])}

    def init_value(key: str, part: str) -> float | None:
        return init[key][part] if init.get(key) else None

    return {
        "configuration": conf["name"],
        "configuration_id": conf["configuration_id"],
        "set": conf["set"],
        "model": c["model"],
        "batch": c["batch"],
        "cell": cell_of(c),
        "variant": c["variant"],
        "normalization": normalization_of(c["model"], c["variant"]),
        "finalization": c["htp_graph_finalization_mode"] or "default",
        "suite": attempt["suite"],
        "repetition": attempt["repetition"],
        "attempt": attempt["attempt"],
        "started_utc": doc["timestamp_utc"],
        "edgebench_commit": doc["tool"]["git_commit"],
        "iterations": stats["count"],
        "p50_ms": stats["p50_ms"],
        "p90_ms": nearest_rank(latencies, 90),
        "p95_ms": stats["p95_ms"],
        "p99_ms": stats["p99_ms"],
        "mean_ms": stats["mean_ms"],
        "min_ms": stats["min_ms"],
        "max_ms": stats["max_ms"],
        "accelerator_ms": pp["accelerator_ms"]["median_ms"] if pp and pp.get("enabled") else None,
        "batch_not_equivalent": "batch_not_equivalent" in codes,
        "batch_rounding_only": "batch_rounding_only" in notes,
        "spike_rate": spikes["rate"],
        "spike_count": spikes["count"],
        "spike_mean_shift_ratio": spikes["mean_shift_ratio"],
        "mean_without_spikes_ms": spikes["mean_without_spikes_ms"],
        "spikes_high": spikes["high"],
        "init_cold_ms": init_value("cold_ms", "median_ms"),
        "init_cold_min_ms": init_value("cold_ms", "min_ms"),
        "init_cold_max_ms": init_value("cold_ms", "max_ms"),
        "init_build_ms": init_value("context_build_ms", "median_ms"),
        "init_build_min_ms": init_value("context_build_ms", "min_ms"),
        "init_build_max_ms": init_value("context_build_ms", "max_ms"),
        "init_cached_ms": init_value("cached_init_ms", "median_ms"),
        "init_cached_min_ms": init_value("cached_init_ms", "min_ms"),
        "init_cached_max_ms": init_value("cached_init_ms", "max_ms"),
    }


def read_latencies(path: Path) -> list[float]:
    return pd.read_csv(path)["latency_ms"].astype(float).tolist()


def load_attempts(latency_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], list[dict]]:
    """The attempts table, the provenance and the result documents (for meta)."""
    provenance = read_json(latency_dir / "provenance.json")
    rows, docs = [], []
    for conf in provenance["configurations"]:
        for attempt in conf["attempts"]:
            path = latency_dir / attempt["result"]
            doc = read_json(path)
            csv = path.parent / doc["raw"]["latencies_file"]
            rows.append(attempt_record(conf, attempt, doc, read_latencies(csv)))
            docs.append(doc)
    return pd.DataFrame(rows), provenance, docs


# ---------------------------------------------------------------- aggregation


def r(value: Any) -> Any:
    """A JSON-ready value: floats rounded to DIGITS, NaN/None -> None, numpy -> Python."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value):
            return None
        out = round(value, DIGITS)
        return 0.0 if out == 0 else out
    return value


def spread(values: pd.Series) -> dict[str, Any]:
    """Median, min and max across a configuration's attempts (None if no values)."""
    v = values.dropna()
    if v.empty:
        return {"median": None, "min": None, "max": None}
    return {"median": r(float(v.median())), "min": r(float(v.min())), "max": r(float(v.max()))}


def ratio(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return r(numerator / denominator)


def times(value: float) -> str:
    """A speedup for display: one decimal from 1x up, two below ("14.2×", "0.75×")."""
    return f"{value:.1f}×" if value >= 1 else f"{value:.2f}×"


def times_span(values: list[float]) -> str:
    """The range of speedups for display ("14.2–40.1×"; one value when they agree)."""
    lo, hi = times(min(values)), times(max(values))
    return lo if lo == hi else f"{lo[:-1]}–{hi}"


MINUS = "−"


def minus(text: str) -> str:
    """Display text with the ASCII hyphen-minus of a negative number replaced by the true minus sign."""
    return text.replace("-", MINUS)


def percent(value: float, signed: bool = True) -> str:
    """A ratio as a percentage for display: one decimal, "+" on increases and a true minus
    sign on decreases ("+24.5%", "−12.6%", "2.0%")."""
    text = minus(f"{value * 100:.1f}%")
    return ("+" + text) if signed and value > 0 else text


def count(value: int) -> str:
    """A count for display, with thousands separators ("1,634")."""
    return f"{value:,}"


def throughput(value: float) -> str:
    """A throughput for display: whole units with thousands separators ("103,226"),
    one decimal below 100 ("79.6")."""
    return f"{value:.1f}" if value < 100 else f"{round(value):,}"


def millis(value: float) -> str:
    """A time in milliseconds for display, without the unit: whole milliseconds with
    thousands separators from 100 up ("1,827"), one decimal below ("24.5")."""
    return f"{value:.1f}" if value < 100 else f"{round(value):,}"


def millis_span(values: list[float]) -> str:
    """A range of times for display, with the unit ("1,595–2,030 ms", "6.0 ms")."""
    return span(values, millis) + " ms"


def count_span(values: list[int]) -> str:
    """A range of counts for display ("15–55")."""
    return span([float(v) for v in values], lambda v: count(int(v)))


def accuracy_percent(value: float) -> str:
    """An accuracy ratio as a percentage with two decimals ("59.56%")."""
    return f"{value * 100:.2f}%"


def interval_percent(low: float, high: float) -> str:
    """A confidence interval of ratios as percentages ("58.59–60.52%")."""
    return f"{low * 100:.2f}–{high * 100:.2f}%"


def points(delta: float) -> str:
    """A difference of two accuracy ratios in percentage points ("−0.37 points")."""
    return minus(f"{delta * 100:+.2f}") + " points"


def points_span(values: list[float]) -> str:
    """A range of accuracy differences in points ("+0.13 to +0.15 points")."""
    return span(values, lambda v: minus(f"{v * 100:+.2f}")) + " points"


def pvalue(p: float) -> str:
    """A p-value for display: three decimals, "<0.001" below that ("0.055")."""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def span(values: list[float], fmt: Callable[[float], str]) -> str:
    """The range of values for display, each formatted: "a–b", or "a to b" when the
    formatted values carry a sign; one value when both ends format alike."""
    lo, hi = fmt(min(values)), fmt(max(values))
    if lo == hi:
        return lo
    signed = lo[0] in "+-" + MINUS or hi[0] in "+-" + MINUS
    return f"{lo} to {hi}" if signed else f"{lo}–{hi}"


def model_key(model: str) -> int:
    return MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)


def primary(df: pd.DataFrame) -> pd.DataFrame:
    """The published cells: folded image models (single-variant autoencoder),
    default graph finalization, latency set."""
    return df[(df["set"] == "latency") & (df["normalization"] != "external")
              & (df["finalization"] == "default")]


def groups(df: pd.DataFrame, keys: list[str]) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """Groups in the site's order: model order, then the remaining keys."""
    out = []
    for values, g in df.groupby(keys, sort=False):
        key = dict(zip(keys, values if isinstance(values, tuple) else (values,)))
        out.append((key, g))

    def order(item: tuple[dict[str, Any], pd.DataFrame]) -> tuple:
        k = item[0]
        return tuple(model_key(v) if n == "model" else (CELLS.index(v) if n == "cell" else v)
                     for n, v in k.items())
    return sorted(out, key=order)


def latency_summary(g: pd.DataFrame) -> dict[str, Any]:
    return {
        "attempts": int(len(g)),
        "p50_ms": spread(g["p50_ms"]),
        "p90_ms": spread(g["p90_ms"]),
        "p99_ms": spread(g["p99_ms"]),
        "accelerator_ms": spread(g["accelerator_ms"]),
    }


def build_headline(df: pd.DataFrame) -> dict[str, Any]:
    b1 = primary(df)
    b1 = b1[b1["batch"] == 1]
    rows, speedups = [], []
    medians: dict[tuple[str, str], float] = {}
    for key, g in groups(b1, ["model", "cell"]):
        s = latency_summary(g)
        medians[(key["model"], key["cell"])] = s["p50_ms"]["median"]
        rows.append({**key, "variant": g["variant"].iloc[0], **s})
    for model in sorted({m for m, _ in medians}, key=model_key):
        entry: dict[str, Any] = {"model": model}
        for name, fast, slow in SPEEDUPS:
            entry[name] = ratio(medians.get((model, slow)), medians.get((model, fast)))
        entry["display"] = {name: None if entry[name] is None else times(entry[name])
                            for name, _, _ in SPEEDUPS}
        speedups.append(entry)
    ranges = []
    group = [e for e in speedups if e["model"] in IMAGE_CLASSIFICATION_MODELS]
    for name, _, _ in SPEEDUPS:
        values = [e[name] for e in group]
        if not values or None in values:
            continue
        ranges.append({"group": "image_classification", "models": [e["model"] for e in group],
                       "speedup": name, "min": min(values), "max": max(values),
                       "display": times_span(values)})
    return {"rows": rows, "speedups": speedups, "speedup_ranges": ranges}


def build_batch(df: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for key, g in groups(primary(df), ["model", "cell", "batch"]):
        flags = g["batch_not_equivalent"].unique()
        if len(flags) != 1:
            raise ValueError(f"{key}: attempts disagree on batch_not_equivalent")
        p50 = spread(g["p50_ms"])
        b = key["batch"]
        rows.append({
            **key, "variant": g["variant"].iloc[0], "attempts": int(len(g)), "p50_ms": p50,
            "per_sample_ms": r(p50["median"] / b),
            "throughput_samples_per_s": r(1000.0 * b / p50["median"]),
            "batch_not_equivalent": bool(flags[0]),
            "batch_rounding_only": bool(g["batch_rounding_only"].all()),
        })
        rows[-1]["display"] = {"throughput_samples_per_s":
                               throughput(rows[-1]["throughput_samples_per_s"])}
    return {"rows": rows, **batch_gains(rows)}


def batch_accuracy(accuracy_dir: Path) -> dict[str, Any]:
    """NPU INT8 accuracy at batch 8 against batch 4 (which computes exactly the batch-1
    outputs) for the published (folded) image-model files: the paired ImageNetV2
    comparisons, and their range over the models."""
    doc = read_json(accuracy_dir / "comparisons.json")
    by_name = {c["name"]: c for c in doc["comparisons"]}
    rows, recorded = [], []
    for model in sorted(MODELS, key=model_key):
        c = by_name[f"{model}: NPU INT8 folded b8 vs NPU INT8 folded b4"]
        recorded.append(c)
        rows.append({
            "model": model, "cell": "npu_int8", "batch": 8, "against_batch": 4,
            "name": c["name"], "images": sum(c["counts"].values()),
            "top1": r(c["top1_a"]), "top1_against": r(c["top1_b"]),
            "top1_delta": r(c["top1_delta"]), "top1_agreement": r(c["top1_agreement"]),
            "test": doc["test"], "p_value": r(c["p_value"]),
            "significant": bool(c["p_value"] < ALPHA),
            "display": {"top1_delta": points(c["top1_delta"]),
                        "top1_agreement": accuracy_percent(c["top1_agreement"]),
                        "p_value": pvalue(c["p_value"]), "verdict": verdict(c["p_value"])},
        })
    deltas = [c["top1_delta"] for c in recorded]
    ps = [c["p_value"] for c in recorded]
    return {"accuracy": rows, "accuracy_summary": {
        "cell": "npu_int8", "batch": 8, "against_batch": 4, "models": [x["model"] for x in rows],
        "top1_delta_min": r(min(deltas)), "top1_delta_max": r(max(deltas)),
        "p_value_min": r(min(ps)), "p_value_max": r(max(ps)),
        "significant_count": sum(p < ALPHA for p in ps),
        "display": {"top1_delta": points_span(deltas), "p_value": span(ps, pvalue),
                    "p_value_min": pvalue(min(ps))},
    }}


def batch_gains(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Throughput at each model's largest batch size over its batch-1 throughput, per
    configuration, and the range of that gain over the image classification models."""
    by = {(row["model"], row["cell"], row["batch"]): row for row in rows}
    gains = []
    for model in sorted({row["model"] for row in rows}, key=model_key):
        for cell in CELLS:
            sizes = sorted(b for m, c, b in by if m == model and c == cell)
            if len(sizes) < 2 or sizes[0] != 1:
                continue
            small, large = by[(model, cell, sizes[0])], by[(model, cell, sizes[-1])]
            gain = r(large["throughput_samples_per_s"] / small["throughput_samples_per_s"])
            gains.append({"model": model, "cell": cell, "from_batch": sizes[0],
                          "to_batch": sizes[-1], "throughput_ratio": gain,
                          "to_batch_not_equivalent": large["batch_not_equivalent"],
                          "display": {"throughput_ratio": times(gain)}})
    ranges = []
    for cell in CELLS:
        group = [g for g in gains if g["cell"] == cell and g["model"] in IMAGE_CLASSIFICATION_MODELS]
        if not group or len({(g["from_batch"], g["to_batch"]) for g in group}) != 1:
            continue
        values = [g["throughput_ratio"] for g in group]
        ranges.append({"group": "image_classification", "cell": cell,
                       "models": [g["model"] for g in group],
                       "from_batch": group[0]["from_batch"], "to_batch": group[0]["to_batch"],
                       "min": min(values), "max": max(values),
                       "display": {"throughput_ratio": times_span(values)}})
    return {"gains": gains, "gain_ranges": ranges}


def external_finalization_runs(doc: dict[str, Any], model: str
                               ) -> tuple[dict[str, Any], dict[str, Any]]:
    """The external-file engine runs (default, mode 1) of ``model`` at batch 8."""
    file = f"{model}_int8_b8.onnx"
    runs = [x for x in doc["results"] if x["model_file"] == file]
    default = [x for x in runs if "htp_graph_finalization_optimization_mode" not in x["ep_options"]]
    mode1 = [x for x in runs
             if x["ep_options"].get("htp_graph_finalization_optimization_mode") == "1"]
    if len(default) != 1 or len(mode1) != 1:
        raise ValueError(f"{FINALIZATION_EXTERNAL.name}: expected one default and one mode-1 "
                         f"run of {file}")
    return default[0], mode1[0]


def change(numerator: float, denominator: float) -> float:
    """numerator / denominator - 1, rounded."""
    return r(numerator / denominator - 1)


def build_finalization_external(rows: list[dict[str, Any]], doc: dict[str, Any],
                                sha256: str) -> dict[str, Any]:
    """The external-file runs next to the published folded rows: the 2x2 of
    normalization (external, folded) x finalization (default, mode 1)."""
    ext_rows, effects, raw_effects = [], [], []
    for row in rows:
        model = row["model"]
        d, m1 = external_finalization_runs(doc, model)
        ext = {
            "model": model, "batch": 8, "cell": "npu_int8", "variant": "int8",
            "model_file": d["model_file"], "model_sha256": d["model_sha256"],
            **{name: {"p50_ms": r(x["p50_ms"]), "accelerator_ms": r(x["accelerator_ms"]),
                      "trials": x["trials"], "measured_iterations": x["measured_iterations"],
                      "timestamp_utc": x["timestamp_utc"], "result_sha256": x["sha256"]}
               for name, x in (("default", d), ("mode_1", m1))},
            "cost_ratio": change(m1["p50_ms"], d["p50_ms"]),
            "accelerator_cost_ratio": change(m1["accelerator_ms"], d["accelerator_ms"]),
        }
        ext["display"] = {k: percent(m1[f] / d[f] - 1) for k, f in
                          (("cost_ratio", "p50_ms"), ("accelerator_cost_ratio", "accelerator_ms"))}
        ext_rows.append(ext)
        # Folded (published median) / external (single run) - 1, per finalization mode.
        raw = {f"{mode}_{kind}": row[mode][f"{kind}_ms"]["median"] / x[f"{kind}_ms"] - 1
               for mode, x in (("default", d), ("mode_1", m1)) for kind in ("p50", "accelerator")}
        raw_effects.append(raw)
        effects.append({"model": model, **{f"{k}_ratio": r(v) for k, v in raw.items()},
                        "display": {k: percent(v) for k, v in raw.items()}})
    keys = list(raw_effects[0])
    return {
        "description": doc["description"],
        "source": "docs/findings/npu_finalization_external.json",
        "source_sha256": sha256,
        "published": False,
        "rows": ext_rows,
        "fold_effect": effects,
        "fold_effect_ranges": {
            "models": [e["model"] for e in effects],
            **{f"{k}_min": r(min(x[k] for x in raw_effects)) for k in keys},
            **{f"{k}_max": r(max(x[k] for x in raw_effects)) for k in keys},
            "display": {k: span([x[k] for x in raw_effects], percent) for k in keys},
        },
    }


def build_finalization(df: pd.DataFrame) -> dict[str, Any]:
    sel = df[(df["set"] == "latency") & (df["cell"] == "npu_int8") & (df["batch"] == 8)
             & (df["normalization"] == "folded")]
    rows = []
    for key, g in groups(sel, ["model"]):
        by = {f: g[g["finalization"] == f] for f in ("default", "1")}
        if any(v.empty for v in by.values()):
            continue
        default, mode1 = (latency_summary(by[f]) for f in ("default", "1"))
        rows.append({
            **key, "batch": 8, "cell": "npu_int8", "variant": g["variant"].iloc[0],
            "default": {**default, "batch_not_equivalent": bool(by["default"]
                                                                ["batch_not_equivalent"].any())},
            "mode_1": {**mode1, "batch_not_equivalent": bool(by["1"]
                                                             ["batch_not_equivalent"].any())},
            "cost_ratio": r(mode1["p50_ms"]["median"] / default["p50_ms"]["median"] - 1),
            "accelerator_cost_ratio": (r(mode1["accelerator_ms"]["median"]
                                         / default["accelerator_ms"]["median"] - 1)
                                       if default["accelerator_ms"]["median"] else None),
        })
        row = rows[-1]
        row["display"] = {k: None if row[k] is None else percent(row[k])
                          for k in ("cost_ratio", "accelerator_cost_ratio")}
    costs = [x["cost_ratio"] for x in rows]
    return {"rows": rows,
            "cost_range": {"models": [x["model"] for x in rows], "min": min(costs),
                           "max": max(costs), "display": span(costs, percent)}}


def with_external_finalization(data: dict[str, Any],
                               external: Path = FINALIZATION_EXTERNAL) -> dict[str, Any]:
    """The finalization dataset with the external-file runs added."""
    return {**data, "external": build_finalization_external(data["rows"], read_json(external),
                                                            sha256_file(external))}


def init_summary(g: pd.DataFrame, kind: str) -> dict[str, Any] | None:
    col = f"init_{kind}_ms"
    if g[col].isna().all():
        return None
    return {**spread(g[col]),
            "trial_min": r(float(g[f"init_{kind}_min_ms"].min())),
            "trial_max": r(float(g[f"init_{kind}_max_ms"].max()))}


# Break-even of an NPU INT8 session against a CPU session of the same model:
# (NPU session start, CPU cell) pairs, NPU started cold or from a cached EP context.
BREAK_EVEN = (("cold", "cpu_fp32"), ("cold", "cpu_int8"),
              ("cached", "cpu_fp32"), ("cached", "cpu_int8"))


def break_even_calls(npu_init_ms: float, npu_call_ms: float, cpu_init_ms: float,
                     cpu_call_ms: float) -> int | None:
    """Batch-1 calls after which the NPU session (creation plus calls) has taken less
    total time than the CPU session; None when the NPU is not faster per call."""
    if npu_call_ms >= cpu_call_ms:
        return None
    return max(0, math.ceil((npu_init_ms - cpu_init_ms) / (cpu_call_ms - npu_call_ms)))


def build_init(df: pd.DataFrame) -> dict[str, Any]:
    sel = df[df["set"] == "init"]
    rows = []
    for key, g in groups(sel, ["model", "cell", "normalization"]):
        rows.append({
            **key, "batch": 1, "variant": g["variant"].iloc[0], "attempts": int(len(g)),
            "cold_ms": init_summary(g, "cold"),
            "context_build_ms": init_summary(g, "build"),
            "cached_ms": init_summary(g, "cached"),
        })
        row = rows[-1]
        row["display"] = {k: None if row[k] is None else millis(row[k]["median"]) + " ms"
                          for k in ("cold_ms", "context_build_ms", "cached_ms")}
    call = {(h["model"], h["cell"]): h["p50_ms"]["median"] for h in build_headline(df)["rows"]}
    start = {(row["model"], row["cell"]): row for row in rows
             if row["normalization"] in ("folded", "single")}
    break_even = []
    for model in sorted({m for m, _ in start}, key=model_key):
        for npu_start, cpu_cell in BREAK_EVEN:
            npu, cpu = start.get((model, "npu_int8")), start.get((model, cpu_cell))
            if (npu is None or cpu is None or npu[f"{npu_start}_ms"] is None
                    or (model, "npu_int8") not in call or (model, cpu_cell) not in call):
                continue
            calls = break_even_calls(npu[f"{npu_start}_ms"]["median"], call[(model, "npu_int8")],
                                     cpu["cold_ms"]["median"], call[(model, cpu_cell)])
            break_even.append({"model": model, "npu_cell": "npu_int8", "npu_start": npu_start,
                               "cpu_cell": cpu_cell, "calls": calls,
                               "display": "never" if calls is None else count(calls)})
    return {"rows": rows, "break_even": break_even, **init_ranges(start, break_even)}


def init_ranges(start: dict[tuple[str, str], dict[str, Any]],
                break_even: list[dict[str, Any]]) -> dict[str, Any]:
    """Ranges over the image classification models of the median session creation times
    (cold and cached, per cell) and of the break-even call counts."""
    ranges = []
    for cell in CELLS:
        for kind in ("cold", "cached"):
            rows = [start[(m, cell)] for m in IMAGE_CLASSIFICATION_MODELS
                    if (m, cell) in start and start[(m, cell)][f"{kind}_ms"] is not None]
            if not rows:
                continue
            values = [row[f"{kind}_ms"]["median"] for row in rows]
            ranges.append({"group": "image_classification", "cell": cell, "start": kind,
                           "models": [row["model"] for row in rows],
                           "min": min(values), "max": max(values),
                           "display": millis_span(values)})
    break_even_ranges = []
    for npu_start, cpu_cell in BREAK_EVEN:
        group = [b for b in break_even if b["npu_start"] == npu_start
                 and b["cpu_cell"] == cpu_cell and b["model"] in IMAGE_CLASSIFICATION_MODELS]
        if not group or any(b["calls"] is None for b in group):
            continue
        values = [b["calls"] for b in group]
        break_even_ranges.append({"group": "image_classification", "npu_cell": "npu_int8",
                                  "npu_start": npu_start, "cpu_cell": cpu_cell,
                                  "models": [b["model"] for b in group],
                                  "min": min(values), "max": max(values),
                                  "display": count_span(values)})
    return {"ranges": ranges, "break_even_ranges": break_even_ranges}


ACCURACY_RUNS = {  # (cell, normalization) -> accuracy run id suffix after the model name
    ("cpu_fp32", "folded"): "fp32_folded_cpu", ("cpu_int8", "folded"): "int8_folded_cpu",
    ("npu_int8", "folded"): "int8_folded_npu", ("npu_fp16", "folded"): "fp32_folded_npu_fp16",
    ("cpu_int8", "external"): "int8_cpu", ("npu_int8", "external"): "int8_npu",
}
ANOMALY_RUNS = {"cpu_fp32": "fp32_cpu", "cpu_int8": "int8_cpu", "npu_int8": "int8_npu",
                "npu_fp16": "fp32_npu_fp16"}


def accuracy_rows(accuracy_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for model in sorted(MODELS, key=model_key):
        for (cell, norm), suffix in ACCURACY_RUNS.items():
            doc = read_json(accuracy_dir / f"{model}_{suffix}.json")
            m = doc["metrics"]
            rows.append({
                "model": model, "cell": cell, "normalization": norm, "task": "classification",
                "accuracy_run": doc["run_id"], "file": doc["model"]["file"],
                "dataset": f"{doc['dataset']['name']} ({doc['dataset']['split']}, "
                           f"{doc['dataset']['image_count']} images)",
                "top1": r(m["top1"]["accuracy"]),
                "top1_ci95": [r(m["top1"]["ci95"]["low"]), r(m["top1"]["ci95"]["high"])],
                "top5": r(m["top5"]["accuracy"]),
                "top5_ci95": [r(m["top5"]["ci95"]["low"]), r(m["top5"]["ci95"]["high"])],
                "detection": None,
            })
    base = {row["model"]: row["top1"] for row in rows if row["cell"] == "cpu_fp32"}
    for row in rows:
        delta = None if row["cell"] == "cpu_fp32" else r(row["top1"] - base[row["model"]])
        row["top1_delta_vs_cpu_fp32"] = delta
        row["display"] = {
            "top1": accuracy_percent(row["top1"]),
            "top1_ci95": interval_percent(*row["top1_ci95"]),
            "top5": accuracy_percent(row["top5"]),
            "top5_ci95": interval_percent(*row["top5_ci95"]),
            "top1_delta_vs_cpu_fp32": None if delta is None else points(delta),
        }
    for model in IMPORTED_MODELS:
        for cell, suffix in ANOMALY_RUNS.items():
            doc = read_json(accuracy_dir / "anomaly" / f"{model}_{suffix}.json")
            m = doc["metrics"]
            rows.append({
                "model": model, "cell": cell, "normalization": "single",
                "task": "anomaly_detection", "accuracy_run": doc["run_id"],
                "file": doc["model"]["file"],
                "dataset": f"{doc['dataset']['name']} (test split, {m['test_windows']} windows)",
                "top1": None, "top1_ci95": None, "top5": None, "top5_ci95": None,
                "top1_delta_vs_cpu_fp32": None,
                "detection": {
                    "roc_auc": r(m["roc_auc"]), "pr_auc": r(m["pr_auc"]),
                    "f1": r(m["at_threshold"]["f1"]),
                    "precision": r(m["at_threshold"]["precision"]),
                    "recall": r(m["at_threshold"]["recall"]),
                    "events_detected": m["events"]["detected"],
                    "events_total": m["events"]["total"],
                    "threshold_rule": doc["threshold"]["rule"],
                },
            })
            d = rows[-1]["detection"]
            rows[-1]["display"] = {
                **{k: f"{d[k]:.3f}" for k in ("roc_auc", "pr_auc", "f1", "precision", "recall")},
                "events": f"{d['events_detected']} of {d['events_total']}",
            }
    return rows


# Paired comparisons the site shows, per image model: (comparison, normalization) ->
# the comparison's name in the published comparisons file after "<model>: ".
# normalization None: the comparison is between the two normalizations.
ACCURACY_COMPARISONS = {
    ("npu_int8_vs_cpu_int8", "folded"): "NPU INT8 folded vs CPU INT8 folded",
    ("npu_int8_vs_cpu_int8", "external"): "NPU INT8 vs CPU INT8",
    ("cpu_int8_vs_cpu_fp32", "folded"): "CPU INT8 folded vs CPU FP32 folded",
    ("cpu_int8_vs_cpu_fp32", "external"): "CPU INT8 vs CPU FP32",
    ("npu_fp16_vs_cpu_fp32", "folded"): "NPU FP16 folded vs CPU FP32 folded",
    ("npu_fp16_vs_cpu_fp32", "external"): "NPU FP16 vs CPU FP32",
    ("int8_folded_vs_external", None): "CPU INT8 folded vs CPU INT8",
}
# Significance level for the McNemar tests' verdicts.
ALPHA = 0.05


def verdict(p: float) -> str:
    """A McNemar test's result in words ("not significant (McNemar p = 0.367)")."""
    word = "significant" if p < ALPHA else "not significant"
    return f"{word} (McNemar p {'< 0.001' if p < 0.001 else '= ' + pvalue(p)})"


def accuracy_comparisons(accuracy_dir: Path) -> list[dict[str, Any]]:
    doc = read_json(accuracy_dir / "comparisons.json")
    by_name = {c["name"]: c for c in doc["comparisons"]}
    rows = []
    for model in sorted(MODELS, key=model_key):
        for (kind, norm), name in ACCURACY_COMPARISONS.items():
            c = by_name[f"{model}: {name}"]
            row = {
                "model": model, "comparison": kind, "normalization": norm,
                "name": c["name"], "question": c["question"], "a": c["a"], "b": c["b"],
                "images": sum(c["counts"].values()),
                "top1_delta": r(c["top1_delta"]), "top1_agreement": r(c["top1_agreement"]),
                "only_a_correct": c["counts"]["only_a_correct"],
                "only_b_correct": c["counts"]["only_b_correct"],
                "test": doc["test"], "p_value": r(c["p_value"]),
                "significant": bool(c["p_value"] < ALPHA),
            }
            # Display strings format the recorded values, not the rounded ones.
            row["display"] = {"top1_delta": points(c["top1_delta"]),
                              "top1_agreement": accuracy_percent(c["top1_agreement"]),
                              "p_value": pvalue(c["p_value"]),
                              "verdict": verdict(c["p_value"])}
            rows.append((row, c))
    return rows


def accuracy_summaries(comparisons: list[tuple[dict[str, Any], dict[str, Any]]]
                       ) -> list[dict[str, Any]]:
    """Each comparison over the image models (folded files: the published cells).
    ``comparisons``: (site row, recorded comparison) pairs."""
    out = []
    for kind, norm in ACCURACY_COMPARISONS:
        if norm == "external":
            continue
        group = [(row, c) for row, c in comparisons
                 if row["comparison"] == kind and row["normalization"] == norm]
        deltas = [c["top1_delta"] for _, c in group]
        ps = [c["p_value"] for _, c in group]
        out.append({
            "comparison": kind, "normalization": norm,
            "models": [row["model"] for row, _ in group],
            "top1_delta_min": r(min(deltas)), "top1_delta_max": r(max(deltas)),
            "p_value_min": r(min(ps)), "p_value_max": r(max(ps)),
            "significant_count": sum(row["significant"] for row, _ in group),
            "display": {"top1_delta": points_span(deltas), "p_value": span(ps, pvalue)},
        })
    return out


def evaluation_sets(accuracy_dir: Path) -> list[dict[str, Any]]:
    """The datasets the accuracy rows were evaluated on, with their sample counts."""
    image = read_json(accuracy_dir / "comparisons.json")["dataset"]
    anomaly = read_json(accuracy_dir / "anomaly" / "comparisons.json")["dataset"]
    return [
        {"task": "classification", "name": image["name"], "split": image["split"],
         "samples": image["image_count"], "unit": "images",
         "display": f"{count(image['image_count'])} images"},
        {"task": "anomaly_detection", "name": anomaly["name"], "split": "test",
         "samples": anomaly["test_windows"], "unit": "windows",
         "display": f"{count(anomaly['test_windows'])} windows"},
    ]


def build_accuracy(acc: list[dict[str, Any]], accuracy_dir: Path) -> dict[str, Any]:
    comparisons = accuracy_comparisons(accuracy_dir)
    return {"rows": acc,
            "evaluation": evaluation_sets(accuracy_dir),
            "comparisons": [row for row, _ in comparisons],
            "summaries": accuracy_summaries(comparisons),
            "significance_level": ALPHA,
            "notes": [{"model": "conv1d_autoencoder", "cells": ["cpu_int8", "npu_int8"],
                       "text": AE_INT8_NOTE}]}


def build_accuracy_vs_speed(df: pd.DataFrame, acc: list[dict[str, Any]]) -> dict[str, Any]:
    head = {(row["model"], row["cell"]): row for row in build_headline(df)["rows"]}
    rows = []
    for a in acc:
        if a["normalization"] == "external" or (a["model"], a["cell"]) not in head:
            continue
        h = head[(a["model"], a["cell"])]
        if a["task"] == "classification":
            metric, value, ci = "top1", a["top1"], a["top1_ci95"]
            display = {"value": a["display"]["top1"], "value_ci95": a["display"]["top1_ci95"]}
        else:
            metric, value, ci = "roc_auc", a["detection"]["roc_auc"], None
            display = {"value": a["display"]["roc_auc"], "value_ci95": None}
        rows.append({"model": a["model"], "cell": a["cell"], "variant": h["variant"],
                     "p50_ms": h["p50_ms"]["median"], "metric": metric, "value": value,
                     "value_ci95": ci, "display": display})
    return {"rows": rows}


# Paired accuracy comparisons of a folded file with its external-normalization
# counterpart (same cell): comparison -> the name after "<model>: " in the published
# comparisons file.
VARIANT_COMPARISONS = {
    "cpu_fp32": "CPU FP32 folded vs CPU FP32",
    "cpu_int8": "CPU INT8 folded vs CPU INT8",
}


def variant_accuracy(accuracy_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Folded against external accuracy per image model and cell (paired, same images),
    and per cell the range over the models."""
    doc = read_json(accuracy_dir / "comparisons.json")
    by_name = {c["name"]: c for c in doc["comparisons"]}
    rows, summaries = [], []
    for cell, name in VARIANT_COMPARISONS.items():
        group = []
        for model in sorted(MODELS, key=model_key):
            c = by_name[f"{model}: {name}"]
            group.append(c)
            rows.append({
                "model": model, "cell": cell, "name": c["name"], "question": c["question"],
                "images": sum(c["counts"].values()),
                "top1_folded": r(c["top1_a"]), "top1_external": r(c["top1_b"]),
                "top1_delta": r(c["top1_delta"]), "top1_agreement": r(c["top1_agreement"]),
                "only_folded_correct": c["counts"]["only_a_correct"],
                "only_external_correct": c["counts"]["only_b_correct"],
                "test": doc["test"], "p_value": r(c["p_value"]),
                "significant": bool(c["p_value"] < ALPHA),
                "display": {"top1_folded": accuracy_percent(c["top1_a"]),
                            "top1_external": accuracy_percent(c["top1_b"]),
                            "top1_delta": points(c["top1_delta"]),
                            "top1_agreement": accuracy_percent(c["top1_agreement"]),
                            "p_value": pvalue(c["p_value"]), "verdict": verdict(c["p_value"])},
            })
        agreements = [c["top1_agreement"] for c in group]
        deltas = [c["top1_delta"] for c in group]
        ps = [c["p_value"] for c in group]
        summaries.append({
            "cell": cell, "models": sorted(MODELS, key=model_key),
            "top1_agreement_min": r(min(agreements)), "top1_agreement_max": r(max(agreements)),
            "identical_top1": all(a == 1 for a in agreements),
            "top1_delta_min": r(min(deltas)), "top1_delta_max": r(max(deltas)),
            "p_value_min": r(min(ps)), "p_value_max": r(max(ps)),
            "significant_count": sum(p < ALPHA for p in ps),
            "display": {"top1_agreement": span(agreements, accuracy_percent),
                        "top1_delta": points_span(deltas), "p_value": span(ps, pvalue)},
        })
    return rows, summaries


def build_variants(df: pd.DataFrame, acc: list[dict[str, Any]], accuracy_dir: Path
                   ) -> dict[str, Any]:
    sel = df[(df["set"] == "latency") & (df["batch"] == 1) & (df["finalization"] == "default")
             & (df["cell"].isin(["cpu_int8", "npu_int8"])) & (df["normalization"] != "single")]
    top1 = {(a["model"], a["cell"], a["normalization"]): a["top1"] for a in acc}
    rows = []
    for key, g in groups(sel, ["model", "cell"]):
        parts = {}
        for norm in ("folded", "external"):
            s = latency_summary(g[g["normalization"] == norm])
            parts[norm] = {"variant": g[g["normalization"] == norm]["variant"].iloc[0], **s,
                           "top1": top1.get((key["model"], key["cell"], norm))}
        p50 = ratio(parts["folded"]["p50_ms"]["median"], parts["external"]["p50_ms"]["median"])
        acc_ratio = ratio(parts["folded"]["accelerator_ms"]["median"],
                          parts["external"]["accelerator_ms"]["median"])
        rows.append({**key, "batch": 1, **parts,
                     "folded_vs_external_p50_ratio": p50,
                     "folded_vs_external_accelerator_ratio": acc_ratio,
                     "display": {
                         "p50_change": percent(p50 - 1),
                         "accelerator_change": None if acc_ratio is None else percent(acc_ratio - 1),
                         "folded_top1": None if parts["folded"]["top1"] is None
                         else accuracy_percent(parts["folded"]["top1"]),
                         "external_top1": None if parts["external"]["top1"] is None
                         else accuracy_percent(parts["external"]["top1"]),
                     }})
    summaries = []
    for cell in ("cpu_int8", "npu_int8"):
        group = [x for x in rows if x["cell"] == cell]
        changes = [x["folded_vs_external_p50_ratio"] - 1 for x in group]
        summaries.append({
            "cell": cell, "models": [x["model"] for x in group],
            "p50_change_min": r(min(changes)), "p50_change_max": r(max(changes)),
            "folded_faster_everywhere": all(c < 0 for c in changes),
            "display": {"p50_change": span(changes, percent),
                        # How much faster folded is, when it is faster on every model.
                        "p50_reduction": (span([-c for c in changes],
                                               lambda v: percent(v, signed=False))
                                          if all(c < 0 for c in changes) else None)},
        })
    comparisons, comparison_summaries = variant_accuracy(accuracy_dir)
    return {"rows": rows, "summaries": summaries, "accuracy": comparisons,
            "accuracy_summaries": comparison_summaries}


def build_sustained(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for suite, m in sorted(manifests.items()):
        attempt = m["preflight"][-1]
        for check in attempt["checks"]:
            if check["name"] != "sustained_load":
                continue
            for leg in check["details"]["legs"]:
                provider = leg_provider(leg["label"])
                row = {
                    "suite": suite, "suite_name": m["suite"]["name"],
                    "started_utc": attempt["started_utc"], "label": leg["label"],
                    "duration_s": r(float(leg["duration_s"])),
                    "window_s": r(float(leg["window_s"])), "iterations": leg["iterations"],
                    "p50_series_ms": [r(float(v)) for v in leg["p50_series_ms"]],
                    "first_window_p50_ms": r(float(leg["first_window_p50_ms"])),
                    "last_window_p50_ms": r(float(leg["last_window_p50_ms"])),
                    "drift_ratio": r(float(leg["drift_ratio"])),
                    "provider": provider,
                    **leg_identity(leg["label"]),
                }
                row["windows"] = leg_windows(row["p50_series_ms"], row["window_s"])
                row["display"] = {
                    "drift_ratio": percent(row["drift_ratio"]),
                    "duration": minutes(row["duration_s"]),
                    "window": f"{row['window_s']:g} s",
                    "first_window_p50_ms": latency_ms(row["first_window_p50_ms"]),
                    "last_window_p50_ms": latency_ms(row["last_window_p50_ms"]),
                }
                rows.append(row)
    summaries = []
    for provider in ("cpu", "npu"):
        legs = [row for row in rows if row["provider"] == provider]
        if not legs:
            continue
        values = [row["drift_ratio"] for row in legs]
        summaries.append({"provider": provider, "labels": sorted({row["label"] for row in legs}),
                          "legs": len(legs), "min": min(values), "max": max(values),
                          "display": {"drift_ratio": span(values, percent)}})
    return {"rows": rows, "summaries": summaries, "thermal": thermal_summary(manifests)}


def latency_ms(value: float) -> str:
    """A latency with four significant digits and its unit ("13.28 ms", "0.3529 ms")."""
    return f"{value:.4g} ms"


def minutes(seconds: float) -> str:
    value = seconds / 60
    return f"{value:g} minute{'' if value == 1 else 's'}"


def leg_identity(label: str) -> dict[str, str]:
    """Model and cell of a sustained-load leg from its label ("resnet18_b1_cpu_fp32")."""
    match = re.fullmatch(r"(.+)_b\d+_(cpu|npu)_(fp32|int8)", label)
    if not match or match.group(1) not in MODEL_ORDER:
        raise ValueError(f"sustained-load leg {label!r} names no known model and cell")
    return {"model": match.group(1), "cell": f"{match.group(2)}_{match.group(3)}"}


def leg_windows(series: list[float], window_s: float) -> list[dict[str, Any]]:
    """The leg's windows in order, each with its time range (of measured time) and p50."""
    return [{"start_s": r(i * window_s), "end_s": r((i + 1) * window_s), "p50_ms": value,
             "display": {"time": f"{i * window_s:g}–{(i + 1) * window_s:g} s",
                         "p50_ms": latency_ms(value)}}
            for i, value in enumerate(series)]


def thermal_summary(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The thermal probe of each suite: the recovery tolerance, the baseline taken at the
    start and the last probe, taken after the last run."""
    suites, tolerances = [], []
    for suite, m in sorted(manifests.items()):
        recovery = [c for c in m["preflight"][-1]["checks"] if c["name"] == "thermal_recovery"]
        tolerances.append(r(float(recovery[0]["details"]["tolerance_ratio"])))
        final = [p for p in m["thermal_probes"] if p["trigger"] == "final"][-1]
        baseline = r(float(m["thermal_baseline"]["p50_ms"]))
        drift = r(float(final["drift_ratio"]))
        suites.append({"suite": suite, "suite_name": m["suite"]["name"],
                       "baseline_p50_ms": baseline, "final_p50_ms": r(float(final["p50_ms"])),
                       "final_drift_ratio": drift,
                       "display": {"baseline_p50_ms": latency_ms(baseline),
                                   "final_p50_ms": latency_ms(r(float(final["p50_ms"]))),
                                   "final_drift_ratio": percent(drift)}})
    tolerance = unique(tolerances, "thermal tolerance")
    drifts = [s["final_drift_ratio"] for s in suites]
    return {"tolerance_ratio": tolerance, "suites": suites,
            "display": {"tolerance_ratio": f"{tolerance * 100:g}%",
                        "final_drift_ratio": span(drifts, percent),
                        "final_faster": (span([-d for d in drifts],
                                              lambda v: percent(v, signed=False))
                                         if all(d < 0 for d in drifts) else None)}}


def leg_provider(label: str) -> str:
    """The provider of a sustained-load leg from its label ("resnet18_b1_cpu_fp32")."""
    providers = [p for p in ("cpu", "npu") if f"_{p}_" in f"_{label}_"]
    if len(providers) != 1:
        raise ValueError(f"sustained-load leg {label!r} names no single provider")
    return providers[0]


def build_spikes(df: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for key, g in groups(df, ["model", "cell", "batch", "configuration"]):
        flagged, clean = g[g["spikes_high"]], g[~g["spikes_high"]]
        rows.append({
            **key, "set": g["set"].iloc[0],
            "main": bool(len(primary(g)) == len(g)),
            "attempts": int(len(g)),
            "attempts_flagged": int(len(flagged)),
            "spike_rate": spread(g["spike_rate"]),
            "mean_shift_ratio": spread(g["spike_mean_shift_ratio"]),
            "p50_ms": spread(g["p50_ms"]), "mean_ms": spread(g["mean_ms"]),
            "mean_without_spikes_ms": spread(g["mean_without_spikes_ms"]),
            "p50_flagged_vs_unflagged_ratio": (
                ratio(float(flagged["p50_ms"].median()), float(clean["p50_ms"].median()))
                if len(flagged) and len(clean) else None),
        })
        row = rows[-1]
        row["display"] = {
            "spike_rate": percent(row["spike_rate"]["median"], signed=False),
            "mean_shift_ratio": percent(row["mean_shift_ratio"]["median"]),
            "spike_rate_range": span([row["spike_rate"]["min"], row["spike_rate"]["max"]],
                                     lambda v: percent(v, signed=False)),
            "mean_shift_ratio_range": span([row["mean_shift_ratio"]["min"], row["mean_shift_ratio"]["max"]],
                                           percent),
        }
    return {"rows": rows}


def unique(values: list[Any], what: str) -> Any:
    found = sorted({json.dumps(v, sort_keys=True) for v in values})
    if len(found) != 1:
        raise ValueError(f"published results disagree on {what}: {found}")
    return json.loads(found[0])


def model_tensors(df: pd.DataFrame, docs: list[dict[str, Any]], model: str,
                  kind: str) -> list[dict[str, Any]]:
    """A model's graph inputs or outputs at batch 1 (name, dtype, shape), as its batch-1
    results record them (docs are in the order of the attempts table's rows)."""
    found = [[{k: t[k] for k in ("name", "dtype", "shape")} for t in doc["model"][kind]]
             for m, b, doc in zip(df["model"], df["batch"], docs) if m == model and b == 1]
    return unique(found, f"{model} {kind}")


# Snapdragon X part-number prefixes and the product names they belong to.
SNAPDRAGON_X_FAMILIES = {"X1P": "Snapdragon X Plus", "X1E": "Snapdragon X Elite"}


def clean_cpu_name(cpu: str) -> str:
    """A CPU string without registered/trademark marks and doubled spaces."""
    return " ".join(re.sub(r"\((?:R|TM)\)|[®™]", "", cpu, flags=re.IGNORECASE).split())


def device_display(device: dict[str, str], cpu: str) -> dict[str, str]:
    """Readable names for the measured device, from what Windows reports: the processor's
    product name and part number from the CPU string ("Snapdragon(R) X 10-core X1P64100
    @ 3.40 GHz" -> "Snapdragon X Plus (X1P64100)") and the laptop's model name. A CPU
    with no known product name keeps its recorded string, cleaned, with a warning."""
    match = re.search(r"\b((X1[A-Z])\d{5})\b", cpu)
    if cpu.startswith("Snapdragon") and match and match.group(2) in SNAPDRAGON_X_FAMILIES:
        processor = f"{SNAPDRAGON_X_FAMILIES[match.group(2)]} ({match.group(1)})"
    else:
        processor = clean_cpu_name(cpu)
        print(f"warning: no product name for the CPU {cpu!r}; showing {processor!r} "
              "(add its family to SNAPDRAGON_X_FAMILIES)", file=sys.stderr)
    laptop = device["model"]
    article = "an" if processor[:1].lower() in "aeio" else "a"
    return {"processor": processor, "device": laptop,
            "summary": f"{laptop} with {article} {processor}"}


def build_meta(df: pd.DataFrame, provenance: dict[str, Any], docs: list[dict[str, Any]],
               manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    system = [d["system"] for d in docs]
    npu = [d for d in docs if d["runtime"]["qnn"]]
    sets = {}
    for name in ("latency", "init"):
        confs = [c["configuration"] for c in provenance["configurations"] if c["set"] == name]
        sets[name] = {
            "configurations": len(confs),
            **{k: unique([c[k] for c in confs], k) for k in
               ("trials", "iterations", "warmup", "threads", "binding", "trial_cooldown_ms")},
        }
    suites = []
    for s in provenance["sources"]:
        sub = df[df["suite"] == s["suite"]]
        suites.append({
            "suite": s["suite"], "suite_name": s["suite_name"],
            "edgebench_commit": s["edgebench_commit"],
            "first_run_utc": min(sub["started_utc"]), "last_run_utc": max(sub["started_utc"]),
            "attempts_published": int(len(sub)),
            "thermal_baseline_p50_ms": r(manifests[s["suite"]]["thermal_baseline"]["p50_ms"]),
        })
    return {
        "device": unique([s["device"] for s in system], "device"),
        "cpu": unique([s["cpu"]["name"] for s in system], "CPU"),
        "display": device_display(unique([s["device"] for s in system], "device"),
                                  unique([s["cpu"]["name"] for s in system], "CPU")),
        "soc": {
            "htp_arch": unique([d["runtime"]["qnn"]["htp_arch"] for d in npu
                                if d["runtime"]["qnn"]["htp_arch"]], "HTP arch"),
            "qnn_soc_model": unique([d["runtime"]["qnn"]["soc_model"] for d in npu], "SoC model"),
            "note": ("The QNN EP does not report the SoC model; the CPU name reported by "
                     "Windows identifies the part."),
        },
        "memory_total_bytes": unique([s["memory_total_bytes"] for s in system], "memory"),
        "os": unique([s["os"] for s in system], "OS"),
        "power": {"source": unique([s["power"]["source"] for s in system], "power source"),
                  "power_mode": unique([s["power"]["power_mode"] for s in system], "power mode")},
        "onnxruntime": unique([d["runtime"]["onnxruntime"]["version"] for d in docs], "ORT"),
        "qnn": {
            "ep_version": unique([d["runtime"]["execution_provider"]["version"] for d in npu],
                                 "QNN EP version"),
            "sdk_version": unique([d["runtime"]["qnn"]["sdk_version"] for d in npu], "QNN SDK"),
            "backend_build": unique([d["runtime"]["qnn"]["backend_build"] for d in npu],
                                    "QNN backend build"),
            "htp_arch": unique([d["runtime"]["qnn"]["htp_arch"] for d in npu
                                if d["runtime"]["qnn"]["htp_arch"]], "HTP arch"),
        },
        "results_schema_version": unique([d["schema_version"] for d in docs], "schema version"),
        "methodology_version": METHODOLOGY_VERSION,
        "repetitions": provenance["attempts_per_configuration"],
        "configurations": len(provenance["configurations"]),
        "results": int(len(df)),
        "sets": sets,
        "suites": suites,
        "models": [{"model": m, "display_name": DISPLAY_NAMES[m],
                    "task": "image_classification" if m in MODELS else "anomaly_detection",
                    "inputs": model_tensors(df, docs, m, "inputs"),
                    "outputs": model_tensors(df, docs, m, "outputs")}
                   for m in sorted(set(df["model"]), key=model_key)],
        "cells": [{"cell": c, "display_name": CELL_NAMES[c]} for c in CELLS],
        "latency_scope": "model execution only (the Run call); preprocessing excluded",
    }


# ---------------------------------------------------------------- output


DATASETS: dict[str, str] = {
    "headline": "Batch-1 latency per model and cell (published model files), with speedups.",
    "batch": "Latency and per-sample throughput at batch 1, 4 and 8.",
    "finalization": "NPU INT8 at batch 8: graph finalization mode 1 against the default.",
    "init": "Session initialization: NPU cold, context build and cached; CPU cold.",
    "accuracy": "Top-1/top-5 (ImageNetV2) and anomaly detection (NAB) per model and cell.",
    "accuracy_vs_speed": "One point per model and cell: batch-1 p50 latency and accuracy.",
    "variants": "Folded against external normalization, INT8 at batch 1 on the CPU and NPU.",
    "sustained": ("Windowed p50 latency of the sustained-load legs of each suite’s gate, and "
                  "each suite’s thermal probe at its start and end."),
    "spikes": "Single-iteration latency spikes per configuration, with p50 alongside.",
    "meta": "Device, software versions, edgebench builds, run dates and counts.",
}


def build_all(latency_dir: Path = LATENCY_DIR,
              accuracy_dir: Path = ACCURACY_DIR) -> dict[str, dict[str, Any]]:
    df, provenance, docs = load_attempts(latency_dir)
    manifests = {s["suite"]: read_json(latency_dir / s["manifest"])
                 for s in provenance["sources"]}
    acc = accuracy_rows(accuracy_dir)
    builders: dict[str, Callable[[], dict[str, Any]]] = {
        "headline": lambda: build_headline(df),
        "batch": lambda: {**build_batch(df), **batch_accuracy(accuracy_dir)},
        "finalization": lambda: with_external_finalization(build_finalization(df)),
        "init": lambda: build_init(df),
        "accuracy": lambda: build_accuracy(acc, accuracy_dir),
        "accuracy_vs_speed": lambda: build_accuracy_vs_speed(df, acc),
        "variants": lambda: build_variants(df, acc, accuracy_dir),
        "sustained": lambda: build_sustained(manifests),
        "spikes": lambda: build_spikes(df),
        "meta": lambda: build_meta(df, provenance, docs, manifests),
    }
    source = {"provenance_sha256": sha256_file(latency_dir / "provenance.json"),
              "accuracy_sha256": sha256_file(accuracy_dir / "comparisons.json")}
    out = {}
    for name, build in builders.items():
        out[name] = {"site_data_version": DATASET_VERSIONS[name], "dataset": name,
                     "description": DATASETS[name], "source": source, **build()}
    return out


def serialize(doc: dict[str, Any]) -> str:
    return json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def schema_problems(name: str, doc: dict[str, Any]) -> list[str]:
    schema = read_json(SCHEMA_DIR / f"{name}.v{DATASET_VERSIONS[name]}.schema.json")
    v = jsonschema.Draft202012Validator(schema)
    return [f"{name}: /{'/'.join(map(str, e.absolute_path))}: {e.message[:200]}"
            for e in sorted(v.iter_errors(doc), key=lambda e: list(e.absolute_path))]


def write_all(output: Path, datasets: dict[str, dict[str, Any]]) -> None:
    problems = [p for name, doc in datasets.items() for p in schema_problems(name, doc)]
    if problems:
        raise ValueError("site data does not follow its schemas:\n  " + "\n  ".join(problems))
    output.mkdir(parents=True, exist_ok=True)
    for name, doc in datasets.items():
        (output / f"{name}.json").write_text(serialize(doc), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true",
                        help="fail if the files in --output are not what a build gives")
    args = parser.parse_args(argv)
    datasets = build_all()
    if not args.check:
        write_all(args.output, datasets)
        print(f"Wrote {len(datasets)} datasets to {args.output}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        write_all(Path(tmp), datasets)
        stale = [n for n in datasets
                 if not (args.output / f"{n}.json").is_file()
                 or (args.output / f"{n}.json").read_bytes() != (Path(tmp) / f"{n}.json").read_bytes()]
    if stale:
        print(f"error: site data in {args.output} is not current: {', '.join(stale)} "
              "(run scripts/build_site_data.py)", file=sys.stderr)
        return 1
    print(f"{len(datasets)} datasets in {args.output} are current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
