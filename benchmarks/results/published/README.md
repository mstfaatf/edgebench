# benchmarks/results/published

The data in this directory is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [LICENSE](LICENSE)); the code
that produced it is MIT. Credit it as "EdgeBench latency dataset, Mustafa Atif,
https://github.com/mstfaatf/edgebench". The `LICENSE` file sits here, next to
`accuracy/` and `latency/`, and not inside `latency/`, whose files
`scripts/verify_provenance.py` checks against `provenance.json`.

Published benchmark runs. Only add runs here deliberately: real measurements
that pass `scripts/validate_results.py`, together with any latency CSV they
reference. Never add illustrative examples or partial/experimental runs; those
belong in `../local/`.

`accuracy/` holds the accuracy results of every model variant on ImageNetV2
(`scripts/eval_accuracy.py`; schema `schemas/accuracy-result.v1.1.0.schema.json`,
checked by `scripts/validate_accuracy.py`; see [docs/accuracy.md](../../../docs/accuracy.md)).
`accuracy/anomaly/` holds the anomaly-detection results of the Conv1D autoencoder on
the NAB machine-temperature series (`scripts/eval_anomaly.py`; schema
`schemas/anomaly-result.v1.0.0.schema.json`, checked by the same validator; see
[docs/autoencoder.md](../../../docs/autoencoder.md#anomaly-detection-evaluation)).
`validate_results.py` reports both as skipped.

`latency/` holds the published latency results: 79 configurations (four models,
CPU FP32 / CPU INT8 / NPU INT8 / NPU FP16, batch 1, 4 and 8, the graph
finalization option, external-normalization INT8 and the initialization set),
3 publishable attempts each, merged from two `edgebench suite` runs by
`scripts/publish_suites.py`. `latency/results/<configuration id>/` has the
result files with their latency CSVs (and QNN profiles, and the EP context build
results of NPU runs), `latency/suites/` the source suites' manifests and
configurations (gate, thermal probes, sustained-load data), and
`latency/provenance.json` where every file came from, its SHA256, and the
corrections to the suite manifests. These files are stored byte for byte (no
line-ending conversion). Layout, selection rule and the full suite's
`publishable` correction: [docs/site-data.md](../../../docs/site-data.md#published-latency-results).
The dashboard's datasets in `dashboard/data/` are built from this directory and
`accuracy/` by `scripts/build_site_data.py`.
