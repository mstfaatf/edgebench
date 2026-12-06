#!/usr/bin/env python3
"""Check every published latency file against the SHA-256 hashes in its provenance file.

    python scripts/verify_provenance.py [PUBLISHED_LATENCY_DIR]

The directory defaults to benchmarks/results/published/latency. It must hold
provenance.json, which lists for every attempt of every configuration the result
file, its CSV files and (for NPU runs) the context-build result with its files,
each with a SHA-256, plus the hash of each suite manifest. The script re-hashes
every listed file and reports files that are missing, changed or present but not
listed. It uses only the Python standard library and runs on any operating system.

Exit code 0: everything matches. 1: a file is missing, changed or unlisted.
2: the provenance file cannot be read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "benchmarks" / "results" / "published" / "latency"



def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_files(provenance: dict) -> dict[str, str]:
    """Relative path -> expected SHA-256 for every file the provenance file lists."""
    expected: dict[str, str] = {}

    def add(path: str, sha: str) -> None:
        if expected.setdefault(path, sha) != sha:
            raise ValueError(f"{path} is listed with two different hashes")

    for source in provenance.get("sources", []):
        add(source["manifest"], source["manifest_sha256"])
    for configuration in provenance["configurations"]:
        for attempt in configuration["attempts"]:
            add(attempt["result"], attempt["sha256"])
            for entry in attempt["files"]:
                add(entry["path"], entry["sha256"])
            build = attempt.get("cache_build")
            if build:
                add(build["result"], build["sha256"])
                for entry in build["files"]:
                    add(entry["path"], entry["sha256"])
    return expected


def verify(directory: Path) -> tuple[int, list[str]]:
    """Return (files checked, problems)."""
    provenance_path = directory / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected = expected_files(provenance)
    problems: list[str] = []
    for relative, sha in sorted(expected.items()):
        path = directory / relative
        if not path.is_file():
            problems.append(f"missing    {relative}")
        elif sha256_of(path) != sha:
            problems.append(f"changed    {relative}")
    unhashed = {"provenance.json"} | {
        f"suites/{Path(s['manifest']).parent.name}/suite-config.json" for s in provenance.get("sources", [])
    }
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        relative = path.relative_to(directory).as_posix()
        if relative not in expected and relative not in unhashed:
            problems.append(f"not listed {relative}")
    return len(expected), problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT_DIR,
                        help="published latency directory (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        checked, problems = verify(args.directory)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"error: cannot read the provenance file in {args.directory}: {error}", file=sys.stderr)
        return 2
    for line in problems:
        print(f"FAIL  {line}")
    if problems:
        print(f"FAIL: {len(problems)} problem(s) among {checked} listed files in {args.directory}")
        return 1
    print(f"PASS: all {checked} files in {args.directory} match the SHA-256 hashes in provenance.json "
          f"and no unlisted files were found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
