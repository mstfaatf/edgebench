"""Record a compact summary of edgebench result files as a findings document.

Some write-ups compare published results with measurements that were never
published (an earlier local matrix, an investigation run). The result files
of those runs stay local, so this script reduces them to the values a
write-up quotes and records where they came from (path relative to the
repository, SHA-256 of the result file, edgebench commit, time):

    python scripts/summarize_results.py RESULT.json [RESULT.json ...] \\
        --description "..." --output docs/findings/<name>.json

The output is deterministic for the same inputs (sorted keys, results in the
order given). It reads JSON only, so it runs on any platform.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_VERSION = "1.0.0"

# EP options that do not change what is computed or how fast (the backend
# path is machine-specific).
IGNORED_EP_OPTIONS = {"backend_path"}


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def summarize(path: Path) -> dict[str, Any]:
    """The values of one result file a write-up may quote."""
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8-sig"))
    if doc.get("status") != "success":
        raise ValueError(f"{path}: not a successful result")
    config, timing = doc["config"], doc["timing"]
    stats = timing["aggregate"]["stats"]
    pp = timing.get("profiled_pass") or {}
    effective = (doc.get("execution") or {}).get("effective_precision") or {}
    return {
        "source": relative(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "timestamp_utc": doc["timestamp_utc"],
        "edgebench_commit": doc["tool"]["git_commit"],
        "model_file": doc["model"]["file_name"],
        "model_sha256": doc["model"]["sha256"],
        "execution_provider": doc["runtime"]["execution_provider"]["name"],
        "compute_precision": effective.get("compute"),
        "batch": config["batch_size"],
        "ep_options": {k: v for k, v in sorted((config.get("ep_options") or {}).items())
                       if k not in IGNORED_EP_OPTIONS},
        "run_binding": config["run_binding"],
        "trials": config["trials"],
        "measured_iterations": config["measured_iterations"],
        "warmup_iterations": config["warmup_iterations"],
        "power_mode": doc["system"]["power"]["power_mode"],
        "p50_ms": stats["p50_ms"],
        "accelerator_ms": pp["accelerator_ms"]["median_ms"] if pp.get("enabled") else None,
    }


def build(paths: list[Path], description: str) -> dict[str, Any]:
    return {"summary_version": SUMMARY_VERSION, "description": description,
            "results": [summarize(p) for p in paths]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", type=Path, help="edgebench result JSON files")
    parser.add_argument("--description", required=True, help="what the runs were")
    parser.add_argument("--output", type=Path, required=True, help="findings JSON to write")
    args = parser.parse_args(argv)
    try:
        doc = build(args.results, args.description)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    args.output.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                           newline="\n")
    print(f"{len(doc['results'])} results -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
