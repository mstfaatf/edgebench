"""Compare a suite's results with the published latency dataset.

Each result of the suite is matched to its published configuration by run ID
(a configuration copied verbatim from benchmarks/configs/full.json, run at
repetition 0, has the same run ID as the published repetition 0, e.g.
benchmarks/configs/spot_check.json). For every matched result it prints the
rerun value, the published median, minimum and maximum over the published
attempts, and the deviation from the median.

Judged metrics are the aggregate p50 and, for NPU runs with a profiled pass,
the median accelerator time. A judged metric passes if it lies inside the
published range or within the tolerance of the median (5% on the CPU, 3% on
the NPU). Session initialization medians are shown for information only.

Reads JSON only; runs on any platform.

usage: python scripts/compare_with_published.py SUITE_DIR [--published DIR]
exit: 0 every judged metric passes, 1 a metric fails or nothing matched,
      2 usage error
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PUBLISHED = REPO / "benchmarks" / "results" / "published" / "latency"
TOLERANCE = {"CPU": 0.05, "NPU": 0.03}  # by config.requested.device_type
JUDGED = ("p50", "accel")
INIT_KINDS = ("cold_ms", "context_build_ms", "cached_init_ms")


@dataclass
class Row:
    configuration: str
    metric: str
    value: float
    median: float
    low: float
    high: float
    tolerance: float
    warnings: list[str]

    @property
    def deviation(self) -> float:
        return self.value / self.median - 1

    @property
    def judged(self) -> bool:
        return self.metric in JUDGED

    @property
    def passed(self) -> bool:
        return self.low <= self.value <= self.high or abs(self.deviation) <= self.tolerance

    @property
    def verdict(self) -> str:
        if not self.judged:
            return "info"
        return "PASS" if self.passed else "FAIL"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(result: dict) -> dict[str, float]:
    """The compared values of one result: p50, accelerator and init medians."""
    timing = result["timing"]
    values = {"p50": timing["aggregate"]["stats"]["p50_ms"]}
    profiled = timing.get("profiled_pass")
    if profiled and profiled.get("enabled") and profiled.get("accelerator_ms"):
        values["accel"] = profiled["accelerator_ms"]["median_ms"]
    summary = (timing.get("session_init") or {}).get("summary") or {}
    for kind in INIT_KINDS:
        if summary.get(kind):
            values[kind.removesuffix("_ms")] = summary[kind]["median_ms"]
    return values


def published_by_run_id(published: Path) -> dict[str, dict]:
    provenance = load(published / "provenance.json")
    index: dict[str, dict] = {}
    for configuration in provenance["configurations"]:
        for attempt in configuration["attempts"]:
            index.setdefault(attempt["run_id"], configuration)
    return index


def suite_results(suite_dir: Path) -> list[Path]:
    return sorted(p for p in suite_dir.glob("runs/*/*.json")
                  if not p.name.endswith("_latest.json"))


def compare(suite_dir: Path, published: Path = PUBLISHED) -> tuple[list[Row], list[str]]:
    """Return the comparison rows and the results that matched no configuration."""
    index = published_by_run_id(published)
    rows: list[Row] = []
    unmatched: list[str] = []
    for path in suite_results(suite_dir):
        result = load(path)
        if "suite" not in result:
            continue
        configuration = index.get(result["suite"]["run_id"])
        if configuration is None:
            unmatched.append(str(path))
            continue
        published_values = [metrics(load(published / attempt["result"]))
                            for attempt in configuration["attempts"]]
        tolerance = TOLERANCE[result["config"]["requested"]["device_type"]]
        warnings = sorted({w["code"] for w in result.get("warnings", [])} - {"value_unavailable"})
        for metric, value in metrics(result).items():
            values = [v[metric] for v in published_values if metric in v]
            if not values:
                continue
            rows.append(Row(configuration["name"], metric, value, statistics.median(values),
                            min(values), max(values), tolerance, warnings))
    return rows, unmatched


def format_table(rows: list[Row]) -> str:
    lines = [f"{'configuration':38} {'metric':13} {'rerun':>9} {'median':>9} {'min':>9} "
             f"{'max':>9} {'dev':>7} {'tol':>4}  result  warnings"]
    for r in rows:
        lines.append(f"{r.configuration:38} {r.metric:13} {r.value:9.4g} {r.median:9.4g} "
                     f"{r.low:9.4g} {r.high:9.4g} {r.deviation:+7.1%} {r.tolerance:4.0%}  "
                     f"{r.verdict:6}  {','.join(r.warnings)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("suite_dir", type=Path, help="suite directory (holds runs/)")
    parser.add_argument("--published", type=Path, default=PUBLISHED,
                        help="published latency directory (default: %(default)s)")
    args = parser.parse_args(argv)
    if not (args.suite_dir / "runs").is_dir():
        print(f"error: {args.suite_dir} has no runs/ directory", file=sys.stderr)
        return 2
    rows, unmatched = compare(args.suite_dir, args.published)
    for path in unmatched:
        print(f"no published configuration for {path}")
    print(format_table(rows))
    judged = [r for r in rows if r.judged]
    failed = [r for r in judged if not r.passed]
    print(f"Judged {len(judged)} metrics: {len(judged) - len(failed)} passed, {len(failed)} failed")
    return 0 if judged and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
