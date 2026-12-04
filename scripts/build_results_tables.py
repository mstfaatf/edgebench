"""Render the generated tables and numbers of docs/results.md (and the README).

The write-up's prose is written by hand; its tables and every measured number
in it are generated from the site data in ``dashboard/data/`` (built by
``build_site_data.py``) and from published results read with the same code.
Each generated part sits between marker comments, which render as nothing on
GitHub:

    <!-- table:headline_latency -->
    ... generated Markdown ...
    <!-- /table -->

    NPU INT8 is <!-- value:speedup_npu_int8_vs_cpu_fp32_range -->14.2-40.1x<!-- /value --> faster

Usage:

    python scripts/build_results_tables.py           # rewrite the marked parts
    python scripts/build_results_tables.py --check   # fail if a file is out of date

``--check`` also enforces the number rule on docs/results.md: outside the
marked parts, code and link targets, the prose may contain no number larger
than 10 (small counts such as "three repetitions" or "batch 8" are writing,
anything larger is a measurement and must come from a marker).

The data is read only; nothing is measured. Runs on any platform.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_site_data as bsd  # noqa: E402

REPO_ROOT = bsd.REPO_ROOT
SITE_DATA_DIR = REPO_ROOT / "dashboard" / "data"
COMPARISONS = bsd.ACCURACY_DIR / "comparisons.json"
ANOMALY_COMPARISONS = bsd.ACCURACY_DIR / "anomaly" / "comparisons.json"
BATCH_FINDINGS = REPO_ROOT / "docs" / "findings" / "npu_int8_batch_size.json"
FINALIZATION_EXTERNAL = REPO_ROOT / "docs" / "findings" / "npu_finalization_external.json"

RESULTS_DOC = "docs/results.md"
TARGETS = (RESULTS_DOC, "README.md", "docs/npu.md")
PROSE_CHECKED = (RESULTS_DOC,)
MAX_FREE_NUMBER = 10

MARKER = re.compile(
    r"<!-- (?P<kind>table|value):(?P<name>[a-z0-9_]+) -->(?P<body>.*?)<!-- /(?P=kind) -->",
    re.DOTALL)
OPEN_MARKER = re.compile(r"<!-- (table|value):[a-z0-9_]+ -->")

IMAGE_MODELS = ("mobilenetv2", "resnet18", "efficientnet_lite0")
AE = "conv1d_autoencoder"
CELLS = ("cpu_fp32", "cpu_int8", "npu_int8", "npu_fp16")


class RenderError(Exception):
    pass


# ---------------------------------------------------------------- formatting


def sig(value: float, digits: int = 4) -> str:
    """``value`` with ``digits`` significant digits, never in exponent form."""
    if value == 0:
        return "0"
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(value))))
    text = f"{value:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def ms(value: float | None) -> str:
    return "n/a" if value is None else sig(value)


def seconds(milliseconds: float) -> str:
    return f"{milliseconds / 1000:.1f}"


def times(value: float) -> str:
    return f"{value:.1f}×" if value >= 1 else f"{value:.2f}×"


def pct(ratio: float, signed: bool = True) -> str:
    text = f"{ratio * 100:.1f}%"
    return ("+" + text) if signed and ratio > 0 else text


def acc(value: float) -> str:
    return f"{value * 100:.2f}"


def pvalue(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def count(value: float) -> str:
    return f"{round(value):,}"


def spread(summary: dict[str, Any]) -> str:
    return f"{ms(summary['median'])} ({ms(summary['min'])}–{ms(summary['max'])})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def span(values: list[float], fmt: Callable[[float], str]) -> str:
    """'a-b' over the values, formatted (one value when they agree)."""
    lo, hi = fmt(min(values)), fmt(max(values))
    if lo == hi:
        return lo
    signed = lo[0] in "+-" or hi[0] in "+-"
    return f"{lo} to {hi}" if signed else f"{lo}–{hi}"


# ---------------------------------------------------------------- data


class Data:
    """Site data and published results, loaded on first use."""

    def __init__(self, site_dir: Path = SITE_DATA_DIR):
        self.site_dir = site_dir

    def site(self, name: str) -> dict[str, Any]:
        return bsd.read_json(self.site_dir / f"{name}.json")

    @cached_property
    def meta(self) -> dict[str, Any]:
        return self.site("meta")

    @cached_property
    def names(self) -> dict[str, str]:
        out = {m["model"]: m["display_name"] for m in self.meta["models"]}
        out.update({c["cell"]: c["display_name"] for c in self.meta["cells"]})
        return out

    @cached_property
    def headline(self) -> dict[str, Any]:
        return self.site("headline")

    def head(self, model: str, cell: str) -> dict[str, Any]:
        return one(self.headline["rows"], model=model, cell=cell)

    def speedup(self, model: str) -> dict[str, Any]:
        return one(self.headline["speedups"], model=model)

    @cached_property
    def batch(self) -> list[dict[str, Any]]:
        return self.site("batch")["rows"]

    @cached_property
    def finalization(self) -> list[dict[str, Any]]:
        return self.site("finalization")["rows"]

    @cached_property
    def init(self) -> list[dict[str, Any]]:
        return self.site("init")["rows"]

    @cached_property
    def accuracy(self) -> dict[str, Any]:
        return self.site("accuracy")

    @cached_property
    def variants(self) -> list[dict[str, Any]]:
        return self.site("variants")["rows"]

    @cached_property
    def sustained(self) -> list[dict[str, Any]]:
        return self.site("sustained")["rows"]

    @cached_property
    def spikes(self) -> list[dict[str, Any]]:
        return self.site("spikes")["rows"]

    @cached_property
    def comparisons(self) -> dict[str, dict[str, Any]]:
        return {c["name"]: c for c in bsd.read_json(COMPARISONS)["comparisons"]}

    @cached_property
    def anomaly_comparisons(self) -> dict[str, dict[str, Any]]:
        return {c["name"]: c for c in bsd.read_json(ANOMALY_COMPARISONS)["comparisons"]}

    @cached_property
    def batch_findings(self) -> dict[str, Any]:
        return bsd.read_json(BATCH_FINDINGS)

    @cached_property
    def finalization_external(self) -> list[dict[str, Any]]:
        return bsd.read_json(FINALIZATION_EXTERNAL)["results"]

    @cached_property
    def provenance(self) -> dict[str, Any]:
        return bsd.read_json(bsd.LATENCY_DIR / "provenance.json")

    @cached_property
    def manifests(self) -> list[dict[str, Any]]:
        return [bsd.read_json(bsd.LATENCY_DIR / s["manifest"])
                for s in self.provenance["sources"]]

    @cached_property
    def trial_spread(self) -> list[dict[str, Any]]:
        """Per published result: set, cell and the CV of its per-trial p50s."""
        rows = []
        for conf in self.provenance["configurations"]:
            for attempt in conf["attempts"]:
                doc = bsd.read_json(bsd.LATENCY_DIR / attempt["result"])
                ts = doc["timing"]["aggregate"]["trial_spread"]
                rows.append({"set": conf["set"], "cell": bsd.cell_of(conf["configuration"]),
                             "cv": ts["trial_cv_ratio"], "high": ts["high"],
                             "ratio": ts["trial_max_ms"] / ts["trial_min_ms"]})
        return rows


def one(rows: list[dict[str, Any]], **match: Any) -> dict[str, Any]:
    found = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    if len(found) != 1:
        raise RenderError(f"expected one row for {match}, found {len(found)}")
    return found[0]


# ---------------------------------------------------------------- tables


def t_headline_latency(d: Data) -> str:
    rows = []
    for model in (*IMAGE_MODELS, AE):
        for cell in CELLS:
            r = d.head(model, cell)
            a = r["accelerator_ms"]["median"]
            p50 = r["p50_ms"]["median"]
            rows.append([d.names[model], d.names[cell], f"`{r['variant']}`", spread(r["p50_ms"]),
                         ms(r["p99_ms"]["median"]), ms(a),
                         "" if a is None else ms(p50 - a)])
    return table(["Model", "Cell", "File", "p50 ms, median (min-max)", "p99 ms",
                  "NPU accelerator ms", "Host ms (p50 - accelerator)"], rows)


def t_headline_speedups(d: Data) -> str:
    rows = []
    for model in (*IMAGE_MODELS, AE):
        s = d.speedup(model)
        rows.append([d.names[model], times(s["npu_int8_vs_cpu_fp32"]),
                     times(s["npu_int8_vs_cpu_int8"]), times(s["npu_fp16_vs_cpu_fp32"])])
    return table(["Model", "NPU INT8 vs CPU FP32", "NPU INT8 vs CPU INT8",
                  "NPU FP16 vs CPU FP32"], rows)


def t_batch_throughput(d: Data) -> str:
    rows = []
    for model in (*IMAGE_MODELS, AE):
        for cell in CELLS:
            by = {r["batch"]: r for r in d.batch if r["model"] == model and r["cell"] == cell}
            cells = []
            for b in (1, 4, 8):
                text = count(by[b]["throughput_samples_per_s"])
                if by[b]["batch_not_equivalent"]:
                    text += " (a)"
                elif by[b]["batch_rounding_only"]:
                    text += " (b)"
                cells.append(text)
            gain = by[8]["throughput_samples_per_s"] / by[1]["throughput_samples_per_s"] - 1
            rows.append([d.names[model], d.names[cell], *cells, pct(gain)])
    return (table(["Model", "Cell", "b1 samples/s", "b4 samples/s", "b8 samples/s", "b8 vs b1"],
                  rows)
            + "\n\n(a) Outputs differ from batch 1 enough to change predictions "
              "(`batch_not_equivalent`): a different computation.  \n"
              "(b) Outputs differ from batch 1 by rounding only; predictions are the same "
              "(`batch_rounding_only`).")


def t_finalization(d: Data) -> str:
    rows = []
    for model in IMAGE_MODELS:
        r = one(d.finalization, model=model)
        rows.append([d.names[model], spread(r["default"]["p50_ms"]), spread(r["mode_1"]["p50_ms"]),
                     pct(r["cost_ratio"]), ms(r["default"]["accelerator_ms"]["median"]),
                     ms(r["mode_1"]["accelerator_ms"]["median"]), pct(r["accelerator_cost_ratio"])])
    return table(["Model", "Default p50 ms", "Mode 1 p50 ms", "Cost (p50)",
                  "Default accelerator ms", "Mode 1 accelerator ms", "Cost (accelerator)"], rows)


def external_finalization(d: Data, model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The external-file engine runs (default, mode 1) of ``model`` at batch 8."""
    file = f"{model}_int8_b8.onnx"
    runs = [r for r in d.finalization_external if r["model_file"] == file]
    default = [r for r in runs
               if "htp_graph_finalization_optimization_mode" not in r["ep_options"]]
    mode1 = [r for r in runs
             if r["ep_options"].get("htp_graph_finalization_optimization_mode") == "1"]
    if len(default) != 1 or len(mode1) != 1:
        raise RenderError(f"{FINALIZATION_EXTERNAL.name}: expected one default and one mode-1 "
                          f"run of {file}")
    return default[0], mode1[0]


def investigation_cost(d: Data, model: str) -> tuple[float, float]:
    lat = d.batch_findings["models"][model]["latency"]
    return lat["default_b8"]["median_ms"], lat["finalization_1_b8"]["median_ms"]


def t_finalization_reconciliation(d: Data) -> str:
    rows = []
    for model in IMAGE_MODELS:
        inv_d, inv_1 = investigation_cost(d, model)
        ext_d, ext_1 = external_finalization(d, model)
        pub = one(d.finalization, model=model)
        rows += [
            [d.names[model], "external", "Python `session.run`, Balanced", ms(inv_d), ms(inv_1),
             pct(inv_1 / inv_d - 1), "", "", ""],
            ["", "external", "edgebench, Best performance", ms(ext_d["p50_ms"]),
             ms(ext_1["p50_ms"]), pct(ext_1["p50_ms"] / ext_d["p50_ms"] - 1),
             ms(ext_d["accelerator_ms"]), ms(ext_1["accelerator_ms"]),
             pct(ext_1["accelerator_ms"] / ext_d["accelerator_ms"] - 1)],
            ["", "folded (published)", "edgebench, Best performance",
             ms(pub["default"]["p50_ms"]["median"]), ms(pub["mode_1"]["p50_ms"]["median"]),
             pct(pub["cost_ratio"]), ms(pub["default"]["accelerator_ms"]["median"]),
             ms(pub["mode_1"]["accelerator_ms"]["median"]), pct(pub["accelerator_cost_ratio"])],
        ]
    return table(["Model", "INT8 file", "Measured with", "Default p50 ms", "Mode 1 p50 ms",
                  "Cost (p50)", "Default accelerator ms", "Mode 1 accelerator ms",
                  "Cost (accelerator)"], rows)


def fold_effect(d: Data, model: str) -> tuple[float, float]:
    """Folded/external accelerator-time ratio at b8: default, mode 1."""
    ext_d, ext_1 = external_finalization(d, model)
    pub = one(d.finalization, model=model)
    return (pub["default"]["accelerator_ms"]["median"] / ext_d["accelerator_ms"],
            pub["mode_1"]["accelerator_ms"]["median"] / ext_1["accelerator_ms"])


def t_finalization_fold_effect(d: Data) -> str:
    rows = []
    for model in IMAGE_MODELS:
        default, mode1 = fold_effect(d, model)
        rows.append([d.names[model], pct(default - 1), pct(mode1 - 1)])
    return table(["Model", "Folded vs external, default (accelerator)",
                  "Folded vs external, mode 1 (accelerator)"], rows)


def t_init(d: Data) -> str:
    rows = []
    for model in (*IMAGE_MODELS, AE):
        for cell in CELLS:
            r = next(r for r in d.init if r["model"] == model and r["cell"] == cell
                     and r["normalization"] in ("folded", "single"))
            cold, build, cached = (r[k] for k in ("cold_ms", "context_build_ms", "cached_ms"))
            rows.append([d.names[model], d.names[cell], spread(cold),
                         "" if build is None else spread(build),
                         "" if cached is None else spread(cached),
                         "" if cached is None else times(cold["median"] / cached["median"])])
    return table(["Model", "Cell", "Cold ms", "Context build ms", "Cached ms", "Cold / cached"],
                 rows)


def init_row(d: Data, model: str, cell: str) -> dict[str, Any]:
    return next(r for r in d.init if r["model"] == model and r["cell"] == cell
                and r["normalization"] in ("folded", "single"))


def breakeven(d: Data, model: str, cpu_cell: str, npu_start: str) -> float | None:
    """Calls after which NPU INT8 (session creation + calls) beats a CPU cell.

    None when the NPU is not faster per call, so it never catches up."""
    npu_call = d.head(model, "npu_int8")["p50_ms"]["median"]
    cpu_call = d.head(model, cpu_cell)["p50_ms"]["median"]
    if npu_call >= cpu_call:
        return None
    npu_init = init_row(d, model, "npu_int8")[npu_start]["median"]
    cpu_init = init_row(d, model, cpu_cell)["cold_ms"]["median"]
    return (npu_init - cpu_init) / (cpu_call - npu_call)


def t_init_breakeven(d: Data) -> str:
    rows = []
    for model in (*IMAGE_MODELS, AE):
        cells = []
        for start in ("cold_ms", "cached_ms"):
            for cpu in ("cpu_fp32", "cpu_int8"):
                n = breakeven(d, model, cpu, start)
                cells.append("never" if n is None else count(math.ceil(n)))
        rows.append([d.names[model], *cells])
    return table(["Model", "Cold NPU vs CPU FP32", "Cold NPU vs CPU INT8",
                  "Cached NPU vs CPU FP32", "Cached NPU vs CPU INT8"], rows)


def classification(d: Data, model: str, cell: str) -> dict[str, Any]:
    return one(d.accuracy["rows"], model=model, cell=cell, normalization="folded")


def t_accuracy_classification(d: Data) -> str:
    rows = []
    for model in IMAGE_MODELS:
        rows.append([d.names[model]] + [
            "{} / {}".format(acc(classification(d, model, c)["top1"]),
                             acc(classification(d, model, c)["top5"]))
            for c in CELLS])
    return table(["Model"] + [f"{d.names[c]} top-1 / top-5 %" for c in CELLS], rows)


ACCURACY_COMPARISONS = (
    ("NPU INT8 folded vs CPU INT8 folded", "NPU INT8 vs CPU INT8 (same file)"),
    ("CPU INT8 folded vs CPU FP32 folded", "CPU INT8 vs CPU FP32 (quantization)"),
    ("NPU FP16 folded vs CPU FP32 folded", "NPU FP16 vs CPU FP32 (same file)"),
    ("CPU INT8 folded vs CPU INT8", "INT8 folded vs external (CPU)"),
    ("NPU INT8 folded b8 vs NPU INT8 folded b4", "NPU INT8 b8 vs b4"),
)


def t_accuracy_significance(d: Data) -> str:
    rows = []
    for key, label in ACCURACY_COMPARISONS:
        for model in IMAGE_MODELS:
            c = d.comparisons[f"{model}: {key}"]
            rows.append([label if model == IMAGE_MODELS[0] else "", d.names[model],
                         f"{c['top1_delta'] * 100:+.2f}", acc(c["top1_agreement"]),
                         pvalue(c["p_value"])])
    return table(["Comparison", "Model", "Top-1 delta (points)", "Top-1 agreement %",
                  "McNemar p"], rows)


def t_accuracy_anomaly(d: Data) -> str:
    rows = []
    for cell in CELLS:
        r = one(d.accuracy["rows"], model=AE, cell=cell)
        det = r["detection"]
        rows.append([d.names[cell], f"{det['roc_auc']:.3f}", f"{det['pr_auc']:.3f}",
                     f"{det['f1']:.3f}", f"{det['precision']:.3f}", f"{det['recall']:.3f}",
                     f"{det['events_detected']} of {det['events_total']}"])
    return table(["Cell", "ROC AUC", "PR AUC", "F1", "Precision", "Recall", "Events detected"],
                 rows)


def t_variants(d: Data) -> str:
    rows = []
    for cell in ("cpu_int8", "npu_int8"):
        for model in IMAGE_MODELS:
            r = one(d.variants, model=model, cell=cell)
            ea = r["external"]["accelerator_ms"]["median"]
            fa = r["folded"]["accelerator_ms"]["median"]
            rows.append([d.names[cell], d.names[model], spread(r["external"]["p50_ms"]),
                         spread(r["folded"]["p50_ms"]), pct(r["folded_vs_external_p50_ratio"] - 1),
                         ms(ea), ms(fa), "" if ea is None else pct(fa / ea - 1)])
    return table(["Cell", "Model", "External p50 ms", "Folded p50 ms", "Folded vs external (p50)",
                  "External accelerator ms", "Folded accelerator ms",
                  "Folded vs external (accelerator)"], rows)


def t_sustained(d: Data) -> str:
    rows = []
    for r in d.sustained:
        rows.append([f"`{r['suite_name']}`", f"`{r['label']}`", f"{r['duration_s']:.0f} s",
                     ", ".join(ms(v) for v in r["p50_series_ms"]), pct(r["drift_ratio"])])
    return table(["Suite", "Leg", "Length", "p50 ms per 30 s window", "Last vs first window"],
                 rows)


def flagged_spikes(d: Data) -> list[dict[str, Any]]:
    return [r for r in d.spikes if r["attempts_flagged"] > 0]


def t_spikes(d: Data) -> str:
    rows = []
    for r in flagged_spikes(d):
        ratio = r["p50_flagged_vs_unflagged_ratio"]
        rows.append([f"`{r['configuration']}`", f"{r['attempts_flagged']} of {r['attempts']}",
                     ms(r["p50_ms"]["median"]), pct(r["spike_rate"]["median"], signed=False),
                     pct(r["mean_shift_ratio"]["median"]),
                     "all flagged" if ratio is None else f"{ratio:.3f}"])
    return table(["Configuration", "Attempts flagged", "p50 ms", "Spike rate (median)",
                  "Mean shift (median)", "p50 flagged / unflagged"], rows)


def rep_spread_rows(d: Data) -> list[dict[str, Any]]:
    """Per latency-set configuration: (max - min) / median of the attempts' p50."""
    out = []
    for r in d.batch:
        p = r["p50_ms"]
        out.append({"cell": r["cell"], "spread": (p["max"] - p["min"]) / p["median"]})
    return out


def t_variability(d: Data) -> str:
    rows = []
    for kind, cells in (("CPU", ("cpu_fp32", "cpu_int8")), ("NPU", ("npu_int8", "npu_fp16"))):
        trial = [r for r in d.trial_spread if r["set"] == "latency" and r["cell"] in cells]
        rep = [r["spread"] for r in rep_spread_rows(d) if r["cell"] in cells]
        cvs = sorted(r["cv"] for r in trial)
        rows.append([kind, str(len(trial)), pct(median(cvs), signed=False),
                     pct(cvs[-1], signed=False), str(sum(r["high"] for r in trial)),
                     pct(median(rep), signed=False), pct(max(rep), signed=False)])
    return table(["Provider", "Results", "Trial-p50 CV, median", "Trial-p50 CV, max",
                  "trial_spread_high", "Rep-to-rep p50 spread, median",
                  "Rep-to-rep p50 spread, max"], rows)


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def t_readme_results(d: Data) -> str:
    rn, mn, ae = d.speedup("resnet18"), d.speedup("mobilenetv2"), d.speedup(AE)
    cold = span([r["cold_ms"]["median"] for r in npu_init_rows(d)], seconds)
    cached = span([r["cached_ms"]["median"] for r in npu_init_rows(d)], lambda v: sig(v, 3))
    return "\n".join([
        f"- At batch 1, NPU INT8 runs the image models {v_speedup_int8_fp32(d)} faster than "
        f"CPU FP32 and {v_speedup_int8_int8(d)} faster than CPU INT8 (p50 latency; "
        f"ResNet-18 {ms(d.head('resnet18', 'npu_int8')['p50_ms']['median'])} ms on the NPU "
        f"against {ms(d.head('resnet18', 'cpu_fp32')['p50_ms']['median'])} ms on the CPU, "
        f"{times(rn['npu_int8_vs_cpu_fp32'])}; MobileNetV2 {times(mn['npu_int8_vs_cpu_fp32'])}).",
        f"- For a tiny model the NPU does not help: the Conv1D autoencoder takes "
        f"{ms(d.head(AE, 'npu_int8')['p50_ms']['median'])} ms on the NPU against "
        f"{ms(d.head(AE, 'cpu_fp32')['p50_ms']['median'])} ms on the CPU "
        f"({times(ae['npu_int8_vs_cpu_fp32'])}), because the per-call overhead dominates.",
        f"- Creating an NPU session costs {cold} s; from a cached "
        f"EP context it takes {cached} ms. INT8 on the NPU is as "
        f"accurate as INT8 on the CPU (no significant difference on ImageNetV2).",
        "",
        "Details, method and limitations: [docs/results.md](docs/results.md).",
    ])


TABLES: dict[str, Callable[[Data], str]] = {
    "headline_latency": t_headline_latency,
    "headline_speedups": t_headline_speedups,
    "batch_throughput": t_batch_throughput,
    "finalization": t_finalization,
    "finalization_reconciliation": t_finalization_reconciliation,
    "finalization_fold_effect": t_finalization_fold_effect,
    "init": t_init,
    "init_breakeven": t_init_breakeven,
    "accuracy_classification": t_accuracy_classification,
    "accuracy_significance": t_accuracy_significance,
    "accuracy_anomaly": t_accuracy_anomaly,
    "variants": t_variants,
    "sustained": t_sustained,
    "spikes": t_spikes,
    "variability": t_variability,
    "readme_results": t_readme_results,
    "npu_finalization_published": t_finalization,
}


# ---------------------------------------------------------------- values


def image_speedups(d: Data, key: str) -> list[float]:
    return [d.speedup(m)[key] for m in IMAGE_MODELS]


def v_speedup_int8_fp32(d: Data) -> str:
    return span(image_speedups(d, "npu_int8_vs_cpu_fp32"), lambda v: f"{v:.1f}") + "×"


def v_speedup_int8_int8(d: Data) -> str:
    return span(image_speedups(d, "npu_int8_vs_cpu_int8"), lambda v: f"{v:.1f}") + "×"


def v_speedup_fp16_fp32(d: Data) -> str:
    return span(image_speedups(d, "npu_fp16_vs_cpu_fp32"), lambda v: f"{v:.1f}") + "×"


def npu_init_rows(d: Data) -> list[dict[str, Any]]:
    return [r for r in d.init if r["cell"].startswith("npu")
            and r["normalization"] in ("folded", "single")]


def npu_image_p50(d: Data, cell: str) -> list[float]:
    return [d.head(m, cell)["p50_ms"]["median"] for m in IMAGE_MODELS]


def host_ms(d: Data, models: tuple[str, ...]) -> list[float]:
    out = []
    for m in models:
        for cell in ("npu_int8", "npu_fp16"):
            r = d.head(m, cell)
            out.append(r["p50_ms"]["median"] - r["accelerator_ms"]["median"])
    return out


def ae_host_share(d: Data) -> float:
    r = d.head(AE, "npu_int8")
    return 1 - r["accelerator_ms"]["median"] / r["p50_ms"]["median"]


def batch_gain(d: Data, cells: tuple[str, ...], models: tuple[str, ...]) -> list[float]:
    out = []
    for m in models:
        for c in cells:
            by = {r["batch"]: r for r in d.batch if r["model"] == m and r["cell"] == c}
            out.append(max(by[4]["throughput_samples_per_s"], by[8]["throughput_samples_per_s"])
                       / by[1]["throughput_samples_per_s"] - 1)
    return out


def throughput_gain(d: Data, model: str, cell: str, batch: int) -> float:
    by = {r["batch"]: r for r in d.batch if r["model"] == model and r["cell"] == cell}
    return by[batch]["throughput_samples_per_s"] / by[1]["throughput_samples_per_s"] - 1


def comparison_values(d: Data, key: str, field: str) -> list[float]:
    return [d.comparisons[f"{m}: {key}"][field] for m in IMAGE_MODELS]


def sustained_drift(d: Data, provider: str) -> list[float]:
    return [r["drift_ratio"] for r in d.sustained if f"_{provider}_" in r["label"]]


def flagged_p50_ratio(d: Data) -> list[float]:
    return [r["p50_flagged_vs_unflagged_ratio"] for r in flagged_spikes(d)
            if r["p50_flagged_vs_unflagged_ratio"] is not None]


def suite_baselines(d: Data) -> list[float]:
    return [s["thermal_baseline_p50_ms"] for s in d.meta["suites"]]


def rep_spread_max_config(d: Data) -> str:
    """The configuration with the largest repetition spread of p50, in words."""
    r = max((r for r in d.batch if r["cell"].startswith("cpu")),
            key=lambda r: (r["p50_ms"]["max"] - r["p50_ms"]["min"]) / r["p50_ms"]["median"])
    return f"{d.names[r['model']]} {d.names[r['cell']]} at b{r['batch']}"


def run_dates(d: Data) -> str:
    """UTC dates of the first and last published run."""
    first = min(s["first_run_utc"] for s in d.meta["suites"])[:10]
    last = max(s["last_run_utc"] for s in d.meta["suites"])[:10]
    return first if first == last else f"{first} to {last}"


def p(v: float) -> str:
    return pct(v, signed=False)


VALUES: dict[str, Callable[[Data], str]] = {
    # summary and setup
    "speedup_npu_int8_vs_cpu_fp32": v_speedup_int8_fp32,
    "speedup_npu_int8_vs_cpu_int8": v_speedup_int8_int8,
    "speedup_npu_fp16_vs_cpu_fp32": v_speedup_fp16_fp32,
    "ae_npu_int8_p50": lambda d: ms(d.head(AE, "npu_int8")["p50_ms"]["median"]),
    "ae_cpu_fp32_p50": lambda d: ms(d.head(AE, "cpu_fp32")["p50_ms"]["median"]),
    "ae_speedup_npu_int8_vs_cpu_fp32": lambda d: times(d.speedup(AE)["npu_int8_vs_cpu_fp32"]),
    "npu_cold_s": lambda d: span([r["cold_ms"]["median"] for r in npu_init_rows(d)], seconds),
    "npu_cached_ms": lambda d: span([r["cached_ms"]["median"] for r in npu_init_rows(d)],
                                    lambda v: sig(v, 3)),
    "npu_cold_over_cached": lambda d: span(
        [r["cold_ms"]["median"] / r["cached_ms"]["median"] for r in npu_init_rows(d)],
        lambda v: f"{v:.1f}") + "×",
    "results_count": lambda d: str(d.meta["results"]),
    "configurations_count": lambda d: str(d.meta["configurations"]),
    "latency_configurations": lambda d: str(d.meta["sets"]["latency"]["configurations"]),
    "init_configurations": lambda d: str(d.meta["sets"]["init"]["configurations"]),
    "latency_iterations": lambda d: str(d.meta["sets"]["latency"]["iterations"]),
    "latency_warmup": lambda d: str(d.meta["sets"]["latency"]["warmup"]),
    "init_iterations": lambda d: str(d.meta["sets"]["init"]["iterations"]),
    "trial_cooldown_ms": lambda d: count(d.meta["sets"]["latency"]["trial_cooldown_ms"]),
    "device": lambda d: d.meta["device"]["model"],
    "cpu": lambda d: d.meta["cpu"],
    "memory_gb": lambda d: f"{d.meta['memory_total_bytes'] / 2**30:.0f}",
    "os": lambda d: (f"{d.meta['os']['name']} {d.meta['os']['version']} "
                     f"(build {d.meta['os']['build']}, {d.meta['os']['architecture']})"),
    "onnxruntime": lambda d: d.meta["onnxruntime"],
    "qnn_ep": lambda d: d.meta["qnn"]["ep_version"],
    "qnn_sdk": lambda d: d.meta["qnn"]["sdk_version"],
    "qnn_backend_build": lambda d: d.meta["qnn"]["backend_build"],
    "htp_arch": lambda d: d.meta["qnn"]["htp_arch"],
    "run_dates": lambda d: run_dates(d),
    "suite_full_attempts": lambda d: str(one(d.meta["suites"], suite_name="full")
                                         ["attempts_published"]),
    "suite_topup_attempts": lambda d: str(one(d.meta["suites"], suite_name="full_topup")
                                          ["attempts_published"]),
    # latency
    "npu_int8_image_p50": lambda d: span(npu_image_p50(d, "npu_int8"), ms) + " ms",
    "npu_host_ms": lambda d: span(host_ms(d, (*IMAGE_MODELS, AE)), lambda v: f"{v:.3f}") + " ms",
    "npu_image_host_ms": lambda d: span(host_ms(d, IMAGE_MODELS), lambda v: f"{v:.3f}") + " ms",
    "ae_npu_accelerator_ms": lambda d: ms(d.head(AE, "npu_int8")["accelerator_ms"]["median"]),
    "ae_host_share": lambda d: p(ae_host_share(d)),
    # batching
    "cpu_image_batch_gain": lambda d: span(
        batch_gain(d, ("cpu_fp32", "cpu_int8"), IMAGE_MODELS), p),
    "npu_image_batch_gain": lambda d: span(
        batch_gain(d, ("npu_int8", "npu_fp16"), IMAGE_MODELS), p),
    "ae_npu_int8_b8_gain": lambda d: pct(throughput_gain(d, AE, "npu_int8", 8)),
    "ae_cpu_fp32_b8_gain": lambda d: pct(throughput_gain(d, AE, "cpu_fp32", 8)),
    "b8_top1_delta": lambda d: span(comparison_values(
        d, "NPU INT8 folded b8 vs NPU INT8 folded b4", "top1_delta"),
        lambda v: f"{v * 100:+.2f}") + " points",
    "b8_top1_p_min": lambda d: pvalue(min(comparison_values(
        d, "NPU INT8 folded b8 vs NPU INT8 folded b4", "p_value"))),
    "finalization_cost": lambda d: ", ".join(
        pct(one(d.finalization, model=m)["cost_ratio"]) for m in IMAGE_MODELS),
    # finalization reconciliation
    "investigation_cost": lambda d: ", ".join(
        pct(b / a - 1) for a, b in (investigation_cost(d, m) for m in IMAGE_MODELS)),
    "external_accel_cost": lambda d: ", ".join(
        pct(x[1]["accelerator_ms"] / x[0]["accelerator_ms"] - 1)
        for x in (external_finalization(d, m) for m in IMAGE_MODELS)),
    "published_accel_cost": lambda d: ", ".join(
        pct(one(d.finalization, model=m)["accelerator_cost_ratio"]) for m in IMAGE_MODELS),
    "fold_effect_default": lambda d: span([fold_effect(d, m)[0] - 1 for m in IMAGE_MODELS], pct),
    "fold_effect_mode1": lambda d: span([fold_effect(d, m)[1] - 1 for m in IMAGE_MODELS], pct),
    # accuracy
    "npu_vs_cpu_int8_delta": lambda d: span(comparison_values(
        d, "NPU INT8 folded vs CPU INT8 folded", "top1_delta"),
        lambda v: f"{v * 100:+.2f}") + " points",
    "npu_vs_cpu_int8_p": lambda d: span(comparison_values(
        d, "NPU INT8 folded vs CPU INT8 folded", "p_value"), pvalue),
    "int8_vs_fp32_delta": lambda d: span(comparison_values(
        d, "CPU INT8 folded vs CPU FP32 folded", "top1_delta"),
        lambda v: f"{v * 100:+.2f}") + " points",
    "int8_vs_fp32_p_min": lambda d: pvalue(min(comparison_values(
        d, "CPU INT8 folded vs CPU FP32 folded", "p_value"))),
    "ae_npu_cpu_spearman": lambda d: "{:.3f}".format(
        d.anomaly_comparisons["NPU INT8 vs CPU INT8"]["score_spearman"]),
    "ae_npu_cpu_agreement": lambda d: acc(
        d.anomaly_comparisons["NPU INT8 vs CPU INT8"]["flag_agreement"]) + "%",
    "ae_npu_cpu_p": lambda d: pvalue(d.anomaly_comparisons["NPU INT8 vs CPU INT8"]["p_value"]),
    "ae_npu_only_flags": lambda d: str(d.anomaly_comparisons["NPU INT8 vs CPU INT8"]
                                       ["flagged_only_a"]),
    # folded vs external
    "fold_npu_faster": lambda d: span([1 - one(d.variants, model=m, cell="npu_int8")
                                       ["folded_vs_external_p50_ratio"] for m in IMAGE_MODELS],
                                      p),
    "fold_cpu_p50": lambda d: span([one(d.variants, model=m, cell="cpu_int8")
                                    ["folded_vs_external_p50_ratio"] - 1 for m in IMAGE_MODELS],
                                   pct),
    # sustained
    "sustained_cpu_drift": lambda d: span(sustained_drift(d, "cpu"), pct),
    "sustained_npu_drift": lambda d: span(sustained_drift(d, "npu"), pct),
    "suite_baselines": lambda d: " and ".join(ms(v) for v in suite_baselines(d)) + " ms",
    # spikes and variability
    "spike_configurations": lambda d: str(len(flagged_spikes(d))),
    "spike_attempts": lambda d: str(sum(r["attempts_flagged"] for r in flagged_spikes(d))),
    "spike_p50_ratio": lambda d: span(flagged_p50_ratio(d), lambda v: f"{v:.3f}"),
    "spike_max_p50_ms": lambda d: ms(max(r["p50_ms"]["median"] for r in flagged_spikes(d))),
    "imagenet_images": lambda d: count(sum(d.comparisons[
        "mobilenetv2: NPU INT8 folded vs CPU INT8 folded"]["counts"].values())),
    "ae_test_windows": lambda d: count(sum(d.anomaly_comparisons[
        "NPU INT8 vs CPU INT8"]["counts"].values())),
    "final_probe_drift": lambda d: span(
        [next(t for t in m["thermal_probes"] if t["trigger"] == "final")["drift_ratio"]
         for m in d.manifests], pct),
    "cpu_rep_spread_max": lambda d: p(max(r["spread"] for r in rep_spread_rows(d)
                                          if r["cell"].startswith("cpu"))),
    "cpu_rep_spread_max_config": lambda d: rep_spread_max_config(d),
    "trial_spread_high_count": lambda d: str(sum(r["high"] for r in d.trial_spread)),
}


# ---------------------------------------------------------------- rendering


def render(text: str, data: Data, where: str) -> str:
    def replace(m: re.Match[str]) -> str:
        kind, name = m["kind"], m["name"]
        registry = TABLES if kind == "table" else VALUES
        if name not in registry:
            raise RenderError(f"{where}: unknown {kind} '{name}'")
        body = registry[name](data)
        if kind == "table":
            body = f"\n{body}\n"
        return f"<!-- {kind}:{name} -->{body}<!-- /{kind} -->"

    out = MARKER.sub(replace, text)
    leftover = OPEN_MARKER.findall(MARKER.sub("", out))
    if leftover:
        raise RenderError(f"{where}: marker without its closing comment: {leftover}")
    return out


NUMBER = re.compile(r"(?<![\w.\-/+])(\d+(?:[.,]\d+)*)(?![\w])")


def prose_numbers(text: str) -> list[tuple[int, str]]:
    """Numbers above MAX_FREE_NUMBER outside markers, code and link targets, with line numbers."""
    stripped = MARKER.sub(lambda m: " " * len(m[0]) if "\n" not in m[0]
                          else "\n" * m[0].count("\n"), text)
    stripped = re.sub(r"```.*?```", lambda m: "\n" * m[0].count("\n"), stripped, flags=re.DOTALL)
    stripped = re.sub(r"<!--.*?-->", lambda m: "\n" * m[0].count("\n"), stripped, flags=re.DOTALL)
    stripped = re.sub(r"`[^`\n]*`", "", stripped)
    stripped = re.sub(r"\]\([^)]*\)", "]", stripped)
    found = []
    for lineno, line in enumerate(stripped.splitlines(), 1):
        for m in NUMBER.finditer(line):
            token = m[1]
            if "." in token or float(token.replace(",", "")) > MAX_FREE_NUMBER:
                found.append((lineno, token))
    return found


def process(root: Path, data: Data, check: bool) -> list[str]:
    problems = []
    for rel in TARGETS:
        path = root / rel
        text = path.read_text(encoding="utf-8")
        try:
            new = render(text, data, rel)
        except RenderError as e:
            problems.append(str(e))
            continue
        if rel in PROSE_CHECKED:
            for lineno, number in prose_numbers(new):
                problems.append(f"{rel}:{lineno}: number '{number}' in prose is not generated "
                                f"(use a value marker)")
        if new != text:
            if check:
                problems.append(f"{rel}: generated parts are out of date "
                                f"(run scripts/build_results_tables.py)")
            else:
                path.write_text(new, encoding="utf-8", newline="\n")
                print(f"updated {rel}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="fail if a generated part is out of date (writes nothing)")
    parser.add_argument("--site-data", type=Path, default=SITE_DATA_DIR,
                        help="site data directory (default dashboard/data)")
    args = parser.parse_args(argv)
    problems = process(REPO_ROOT, Data(args.site_data), args.check)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print("results tables " + ("up to date" if args.check else "written"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
