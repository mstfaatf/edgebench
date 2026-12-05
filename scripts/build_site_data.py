"""Build the dashboard's static JSON datasets from the published results.

Inputs (nothing else is read):

- benchmarks/results/published/latency/: the published latency results, their
  latency CSVs, provenance.json and the two suite manifests
  (scripts/publish_suites.py);
- benchmarks/results/published/accuracy/: the ImageNetV2 accuracy results and
  the autoencoder's anomaly-detection results.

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

# Schema version of each dataset (schemas/site-data/<dataset>.v<version>.schema.json).
# A dataset's version changes only when its own shape changes.
DATASET_VERSIONS = {
    "headline": "1.1.0",
    "batch": "1.0.0",
    "finalization": "1.1.0",
    "init": "1.1.0",
    "accuracy": "1.0.0",
    "accuracy_vs_speed": "1.0.0",
    "variants": "1.0.0",
    "sustained": "1.0.0",
    "spikes": "1.1.0",
    "meta": "1.1.0",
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


def percent(value: float, signed: bool = True) -> str:
    """A ratio as a percentage for display: one decimal, "+" on increases ("+24.5%", "2.0%")."""
    text = f"{value * 100:.1f}%"
    return ("+" + text) if signed and value > 0 else text


def count(value: int) -> str:
    """A count for display, with thousands separators ("1,634")."""
    return f"{value:,}"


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
    return {"rows": rows}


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
    return {"rows": rows}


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
    return {"rows": rows, "break_even": break_even}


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
    return rows


def build_accuracy(acc: list[dict[str, Any]]) -> dict[str, Any]:
    return {"rows": acc, "notes": [{"model": "conv1d_autoencoder", "cells": ["cpu_int8", "npu_int8"],
                                    "text": AE_INT8_NOTE}]}


def build_accuracy_vs_speed(df: pd.DataFrame, acc: list[dict[str, Any]]) -> dict[str, Any]:
    head = {(row["model"], row["cell"]): row for row in build_headline(df)["rows"]}
    rows = []
    for a in acc:
        if a["normalization"] == "external" or (a["model"], a["cell"]) not in head:
            continue
        h = head[(a["model"], a["cell"])]
        metric, value = (("top1", a["top1"]) if a["task"] == "classification"
                         else ("roc_auc", a["detection"]["roc_auc"]))
        rows.append({"model": a["model"], "cell": a["cell"], "variant": h["variant"],
                     "p50_ms": h["p50_ms"]["median"], "metric": metric, "value": value})
    return {"rows": rows}


def build_variants(df: pd.DataFrame, acc: list[dict[str, Any]]) -> dict[str, Any]:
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
        rows.append({**key, "batch": 1, **parts,
                     "folded_vs_external_p50_ratio": ratio(parts["folded"]["p50_ms"]["median"],
                                                           parts["external"]["p50_ms"]["median"])})
    return {"rows": rows}


def build_sustained(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for suite, m in sorted(manifests.items()):
        attempt = m["preflight"][-1]
        for check in attempt["checks"]:
            if check["name"] != "sustained_load":
                continue
            for leg in check["details"]["legs"]:
                rows.append({
                    "suite": suite, "suite_name": m["suite"]["name"],
                    "started_utc": attempt["started_utc"], "label": leg["label"],
                    "duration_s": r(float(leg["duration_s"])),
                    "window_s": r(float(leg["window_s"])), "iterations": leg["iterations"],
                    "p50_series_ms": [r(float(v)) for v in leg["p50_series_ms"]],
                    "first_window_p50_ms": r(float(leg["first_window_p50_ms"])),
                    "last_window_p50_ms": r(float(leg["last_window_p50_ms"])),
                    "drift_ratio": r(float(leg["drift_ratio"])),
                })
    return {"rows": rows}


def build_spikes(df: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for key, g in groups(df, ["model", "cell", "batch", "configuration"]):
        flagged, clean = g[g["spikes_high"]], g[~g["spikes_high"]]
        rows.append({
            **key, "set": g["set"].iloc[0], "attempts": int(len(g)),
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
        row["display"] = {"spike_rate": percent(row["spike_rate"]["median"], signed=False),
                          "mean_shift_ratio": percent(row["mean_shift_ratio"]["median"])}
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
    "sustained": "Windowed p50 latency of the sustained-load legs of each suite's gate.",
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
        "batch": lambda: build_batch(df),
        "finalization": lambda: build_finalization(df),
        "init": lambda: build_init(df),
        "accuracy": lambda: build_accuracy(acc),
        "accuracy_vs_speed": lambda: build_accuracy_vs_speed(df, acc),
        "variants": lambda: build_variants(df, acc),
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
