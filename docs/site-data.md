# Site data

The dashboard reads static JSON files that `scripts/build_site_data.py` builds
from the published results, with pandas. This page describes how those files are
made, every dataset, what each field means and how it is aggregated.

## Inputs and output

The builder reads only committed files:

- `benchmarks/results/published/latency/`: the published latency results
  (237 result files: 79 configurations, 3 attempts each), their latency CSVs,
  `provenance.json` and the manifests of the suites they came from (see
  [Published latency results](#published-latency-results) below);
- `benchmarks/results/published/accuracy/`: the ImageNetV2 accuracy results and
  the autoencoder's anomaly-detection results ([accuracy.md](accuracy.md),
  [autoencoder.md](autoencoder.md));
- `docs/findings/npu_finalization_external.json`: one engine run each of the
  external-normalization INT8 files at batch 8 with the default graph
  finalization and with mode 1, recorded before the published suites and not
  part of the published results; the `finalization` dataset shows them next to
  the published folded runs.

It writes one file per dataset to `dashboard/data/<dataset>.json` and checks
each against its schema, `schemas/site-data/<dataset>.v<version>.schema.json`.
Each dataset has its own schema version (`DATASET_VERSIONS` in the builder),
which changes only when that dataset's shape changes; older schema files stay in
the repository.

```powershell
.\.venv\Scripts\python.exe scripts\build_site_data.py            # writes dashboard\data\
.\.venv\Scripts\python.exe scripts\build_site_data.py --check    # fails if dashboard\data\ is not current
```

The output is deterministic: keys are sorted, rows come in a fixed order (model:
MobileNetV2, ResNet-18, EfficientNet-Lite0, Conv1D autoencoder; cell: CPU FP32,
CPU INT8, NPU INT8, NPU FP16; then batch), every float is rounded to 4 decimal
places, and the only timestamps are those recorded in the data. Building twice
gives byte-identical files; CI runs `--check`, so the committed files always
match the committed results. Everything runs on any OS (pandas and jsonschema).

## Published latency results

`scripts/publish_suites.py` builds `benchmarks/results/published/latency/` from
finished `edgebench suite` directories ([suite.md](suite.md)):

```powershell
.\.venv\Scripts\python.exe scripts\publish_suites.py benchmarks\results\local\suites\<full> benchmarks\results\local\suites\<top-up>
```

For every configuration it selects the attempts whose **own** result is
publishable: the run is done and its result validated, it is not thermally
unverified, and the result's `suite.publishable` is true. Only the attempt a
suite kept for a run is a candidate; an attempt a retry replaced (in the suite's
`discarded/`) never is. It stops, writing nothing, unless every configuration
ends up with exactly 3 publishable attempts, the same configuration has the same
settings in every suite, and no attempt (suite, run ID, attempt) is selected
twice. Selection is by attempt, not by repetition index: a configuration whose
repetition 0 was unverified in one suite takes repetitions 1 and 2 there and its
third attempt from the other suite.

| Path | Content |
|---|---|
| `results/<id>/` | The 3 selected result files of one configuration, byte for byte, each with the directory of files it links to (`latencies.csv`, `summary.csv`, and for NPU runs the QNN profile of the profiled pass). `<id>` is the first 12 hex digits of the configuration ID; the file names start with the run label. NPU runs that load an EP context also have the result of the cache build run that made it in `cache_build/`. |
| `suites/<suite>/` | Each source suite's `suite-manifest.json` and `suite-config.json`, unchanged: the pre-flight gate, the thermal baseline and probes, the sustained-load legs, every run. |
| `provenance.json` | For every configuration (`name` is the run label, with `_init` for the initialization set): its settings and its 3 attempts with source suite, run ID, repetition, attempt, original path, the SHA256 of every published file, and the cache build. Per source suite: its manifest's SHA256, the edgebench commit, and **corrections** where a manifest's own summary is wrong (see below). |

The files are stored without line-ending conversion (`.gitattributes`), because
their SHA256s are recorded. Paths are at most 180 characters long, so a Windows
checkout up to 80 characters deep stays below `MAX_PATH`.

**The full suite's manifest says `"publishable": true`; that is wrong and
corrected in `provenance.json`, not in the manifest.** It was written by an engine
build that judged publishability for the suite as a whole only. 55 of its 237
runs are not publishable (54 thermally unverified runs of repetition 2 and one
retry that ran while the machine had not recovered); their own results say
`suite.publishable: false`, and `scripts/validate_suite.py` rejects the manifest
for it. The top-up suite repeated those 55 configurations once.

The published suite directories hold the manifests, not the suites' `runs/`
directories (the selected results are under `results/`), so check the
manifests without their result files:

```powershell
.\.venv\Scripts\python.exe scripts\validate_suite.py --no-files benchmarks\results\published\latency\suites\full_topup_20261203T232900.858Z\suite-manifest.json
.\.venv\Scripts\python.exe scripts\validate_suite.py --no-files benchmarks\results\published\latency\suites\full_20261203T042250.432Z\suite-manifest.json
```

The first passes. The second fails with exactly one error, the recorded
correction: `/publishable: true, but 0 runs are not done and 55 are thermally
unverified`.

Every published result passes `scripts/validate_results.py --strict`, and
`scripts/check_matrix.py benchmarks/results/published/latency` checks all 237
against their planned configuration (CI runs both).

`scripts/verify_provenance.py` re-hashes every file the provenance file lists
(result files, CSV files, context-build results and the suite manifests) and
reports files that are missing, changed or present but not listed. It uses only
the Python standard library, so it runs on any computer:

```
python scripts/verify_provenance.py
PASS: all 1163 files in benchmarks/results/published/latency match the SHA-256 hashes in provenance.json and no unlisted files were found
```

It exits 0 when everything matches, 1 when a file is missing, changed or not
listed, and 2 when the provenance file cannot be read.

The data's license (CC BY 4.0) is the file `benchmarks/results/published/LICENSE`. It sits one level
above `latency/` on purpose: the check covers exactly the directory `provenance.json` describes, and
the published result files and their hashes stay untouched.

## The two measurement sets

| Set | Configurations | Per attempt | Used for |
|---|---|---|---|
| latency | 57 | 3 trials x 100 measured iterations, 20 warm-up, 2 s idle before each trial; NPU sessions load a cached EP context, then a separate profiled pass of 50 inferences records the accelerator time | latency, batch, finalization, variants, spikes |
| init | 22 | 5 trials x 20 iterations, 5 warm-up; cold sessions; NPU with the cold / context build / cached breakdown before each trial | init, spikes |

Both use 4 intra-op threads, IoBinding, normal process priority, and random input
(SplitMix64, seed 0). Latency is model execution only (the `Run` call);
preprocessing is excluded ([methodology.md](methodology.md)).

## How values are aggregated

- **Per attempt**, a latency statistic is the result's own pooled statistic over
  all its measured iterations (300 in the latency set): `p50_ms`, `p95_ms`,
  `p99_ms`, `mean_ms` come from `timing.aggregate.stats`. `p90_ms` is not in the
  result; it is computed from `latencies.csv` with the engine's nearest-rank rule
  (rank = ceil(0.9 n)), and the builder checks that the same rule reproduces the
  recorded p50. The accelerator time is the profiled pass's median.
- **Across the 3 attempts**, a value is reported as `{median, min, max}`: the
  median of the 3 per-attempt values, and their range. `median` is the number
  to show; `min`/`max` is the spread between repetitions.
- **Speedups and costs** divide medians: a speedup X vs Y is
  `median p50 of Y / median p50 of X` (above 1: X is faster); a cost ratio is
  `median of the option / median of the default - 1`.
- **Cells**: `cpu_fp32`, `cpu_int8`, `npu_int8`, `npu_fp16` (NPU FP16 computes
  an FP32 file in FP16). The image models use the normalization-folded files in
  every cell (`normalization: "folded"`), the autoencoder its single variant
  (`"single"`); the external-normalization INT8 files (`"external"`) are a
  secondary configuration at batch 1 ([methodology.md](methodology.md)).

Every file has `site_data_version` (the version of its own schema: 1.2.0 for
`batch`, `init`, `spikes` and `sustained`; 1.1.0 for `headline`, `finalization`, `accuracy`,
`accuracy_vs_speed` and `meta`; 1.0.0 for `variants`),
`dataset`, `description` and `source` (the
SHA256 of `provenance.json` and of the accuracy comparisons file it was built
from).

The site shows the data as it is: it does not compute, aggregate or round
values. Where a number needs formatting for display (speedups, percentages,
call counts, throughputs, accuracies, p-values), the builder writes the display string next to the value, so the site, the
[results write-up](results.md) and the README use the same text.

## Datasets

### headline

Batch-1 latency of each model in each cell, latency set, default graph
finalization. `rows[]`: `model`, `cell`, `variant` (model file variant),
`attempts` (3), `p50_ms`, `p90_ms`, `p99_ms`, `accelerator_ms` (NPU only; CPU
rows have nulls), each `{median, min, max}`. `speedups[]` per model:
`npu_int8_vs_cpu_fp32`, `npu_int8_vs_cpu_int8`, `npu_fp16_vs_cpu_fp32`, and
`display` with each of them formatted (one decimal from 1× up, two below:
"14.2×", "0.75×"; null where the speedup is null). `speedup_ranges[]`: per
speedup, its range over a group of models: `group` (`image_classification`),
`models`, `speedup`, `min`, `max` (the smallest and largest of the per-model
values above) and `display` ("14.2–40.1×"). The autoencoder is not in the
group: it is a different task, and its speedups are below 1.

Version 1.1.0 added `speedups[].display` and `speedup_ranges`.

### batch

Batch 1, 4 and 8 per model and cell (latency set, default finalization).
`rows[]`: `model`, `cell`, `batch`, `variant`, `attempts`, `p50_ms`
(`{median, min, max}`, for the whole batch), `per_sample_ms` (median p50 /
batch), `throughput_samples_per_s` (1000 x batch / median p50),
`batch_not_equivalent` (the result warns that this batch size gives different
predictions than batch 1: NPU INT8 image models at batch 8, see
[npu.md](npu.md#batch-size-and-int8-outputs)), `batch_rounding_only` (outputs
differ from batch 1 in the last bits only, predictions equal), and `display`
with the throughput formatted: whole samples per second with thousands
separators ("103,226"), one decimal below 100 ("79.6").

`gains[]`: per model and cell, the throughput at the model's largest batch size
over its batch-1 throughput: `model`, `cell`, `from_batch` (1), `to_batch`,
`throughput_ratio`, `to_batch_not_equivalent` (the larger batch computes other
predictions than batch 1, as in `rows[]`) and `display` with the ratio formatted
like a speedup ("1.2×", "5.2×"). `gain_ranges[]`: per cell, the range of that
gain over the image classification models: `group` (`image_classification`),
`cell`, `models`, `from_batch`, `to_batch`, `min`, `max` and `display`
("1.2–1.3×").

`accuracy[]`: per image model, the paired ImageNetV2 comparison of NPU INT8 at
batch 8 with batch 4 (which computes exactly the batch-1 outputs), on the
published folded files: `model`, `cell`, `batch` (8), `against_batch` (4),
`name` (the comparison's name in the published comparisons file), `images`,
`top1`, `top1_against`, `top1_delta`, `top1_agreement`, `test`, `p_value`,
`significant`, and `display` (`top1_delta` in points, `top1_agreement`,
`p_value`, `verdict`, formatted as in `accuracy`). `accuracy_summary`: the range
over the models: `top1_delta_min`/`max`, `p_value_min`/`max`,
`significant_count`, and `display` (`top1_delta` "-0.05 to +0.00 points",
`p_value`, `p_value_min`). Batch 8 computes other outputs; this shows it is not
less accurate.

Version 1.1.0 added `display`; 1.2.0 added `gains` and `gain_ranges`; 1.3.0
added `accuracy` and `accuracy_summary`.
Version 1.4.0 shows negative numbers in display strings with the true minus sign (−) instead of the hyphen-minus.

### finalization

NPU INT8 at batch 8 with `--htp-graph-finalization-mode 1` against the default,
per image model. `rows[]`: `model`, `batch` (8), `cell`, `variant`, `default` and
`mode_1` (each: `attempts`, `p50_ms`, `p90_ms`, `p99_ms`, `accelerator_ms`,
`batch_not_equivalent`), `cost_ratio` (p50), `accelerator_cost_ratio`, and
`display` with both formatted as signed percentages ("+24.5%"). Mode 1 makes
batch 8 compute the same outputs as batch 1; this is its price. `cost_range`:
`models`, `min`, `max` of `cost_ratio` and `display` ("+24.3% to +57.0%").

`external`: the external-normalization INT8 files at batch 8 (from
`docs/findings/npu_finalization_external.json`; `source`, `source_sha256`,
`description`, `published` false). `rows[]`: `model`, `batch`, `cell`, `variant`
(`int8`), `model_file`, `model_sha256`, `default` and `mode_1` (each one engine
run: `p50_ms`, `accelerator_ms`, `trials`, `measured_iterations`,
`timestamp_utc`, `result_sha256`), `cost_ratio`, `accelerator_cost_ratio` and
`display`. `fold_effect[]`: per model, folded (published median) over external
(single run) minus 1, for each finalization mode and for p50 and accelerator
time: `default_p50_ratio`, `default_accelerator_ratio`, `mode_1_p50_ratio`,
`mode_1_accelerator_ratio`, and `display` with each as a signed percentage
(below 0: the folded file is faster). `fold_effect_ranges`: the `_min` and
`_max` of each over the models and `display` ("-12.6% to -8.5%"). Together
with `rows[]` this is the two-by-two of normalization and finalization mode;
the external values are single runs from another run set, so compare them
with care ([results.md](results.md#why-the-finalization-cost-is-larger-than-first-measured)).

Version 1.1.0 added `display`; 1.2.0 added `cost_range` and `external`.
Version 1.3.0 shows negative numbers in display strings with the true minus sign (−) instead of the hyphen-minus.

### init

Session initialization, initialization set, batch 1. `rows[]`: `model`, `cell`,
`normalization`, `batch`, `variant`, `attempts`, and `cold_ms`,
`context_build_ms`, `cached_ms`. NPU: cold = a session compiled from the model,
context build = compiling and writing an EP context, cached = a session from that
context; CPU: cold only (the other two null). Each is `{median, min, max,
trial_min, trial_max}`: median and range of the 3 attempts' medians (5 trials
each), and the smallest and largest single trial.

`break_even[]`: per model, NPU start (`npu_start`: `cold` or `cached`) and CPU
cell (`cpu_cell`: `cpu_fp32` or `cpu_int8`), the number of batch-1 calls
(`calls`) after which an NPU INT8 session (`npu_cell`), counting its creation,
has taken less total time than a cold CPU session of the same model:
the smallest whole n with NPU init + n x NPU p50 below CPU init + n x CPU p50,
from the medians above and the `headline` p50s. `calls` is null and `display`
"never" when the NPU is not faster per call; otherwise `display` is the count
("1,634").

Each row's `display` has the three medians formatted with the unit: whole
milliseconds with thousands separators from 100 ms up ("1,827 ms"), one decimal
below ("24.5 ms"), null where the value is null.

`ranges[]`: per cell and start (`start`: `cold` or `cached`), the range of the
median creation time over the image classification models: `group`
(`image_classification`), `cell`, `start`, `models`, `min`, `max`, `display`
("1,827–2,030 ms"). `break_even_ranges[]`: per NPU start and CPU cell, the range
of `calls` over the image classification models, for the pairs where every one
of them breaks even: `group`, `npu_cell`, `npu_start`, `cpu_cell`, `models`,
`min`, `max`, `display` ("15–55").

Version 1.1.0 added `break_even`; 1.2.0 added `display`, `ranges` and
`break_even_ranges`.

### accuracy

`rows[]` per model, cell and normalization, for the model files the latency
results use (folded image files in all four cells, external INT8 on the CPU and
NPU, the autoencoder in four cells): `task` (`classification` or
`anomaly_detection`), `accuracy_run` (the published accuracy file's run ID),
`file` (the evaluated model file; accuracy runs use the largest batch whose
predictions equal batch 1), `dataset`. Classification: `top1`, `top5` (ratios)
with `top1_ci95` / `top5_ci95` (Wilson 95 % intervals, `[low, high]`) on
ImageNetV2 (10,000 images); `detection` null. Anomaly detection: `detection`
with `roc_auc`, `pr_auc`, `f1`, `precision`, `recall` at the threshold,
`events_detected` / `events_total`, `threshold_rule`; top-1/top-5 null.
Classification rows also have `top1_delta_vs_cpu_fp32`: top-1 minus the
model's CPU FP32 top-1 (the folded FP32 file; the external FP32 file predicts
the same class on every image), null on the CPU FP32 row. `display` formats a
row's values: classification `top1`, `top5` ("59.56%"), `top1_ci95`,
`top5_ci95` ("58.59–60.52%") and `top1_delta_vs_cpu_fp32` ("-0.37 points", null
on the CPU FP32 row); anomaly detection `roc_auc`, `pr_auc`, `f1`, `precision`,
`recall` (three decimals) and `events` ("4 of 4").
`notes[]` carries text the site must show next to the numbers: the autoencoder's
INT8 detects anomalies better because calibration clipping acts as a range check,
not because it is a better model ([autoencoder.md](autoencoder.md)).

`evaluation[]`: the dataset of each task, `task`, `name`, `split`, `samples`,
`unit` (`images` or `windows`) and `display` ("10,000 images").

`comparisons[]`: paired comparisons of two image-classification runs on the
same images, from the published comparisons file, per model: `comparison`
(`npu_int8_vs_cpu_int8`, `cpu_int8_vs_cpu_fp32`, `npu_fp16_vs_cpu_fp32`, each
for the `folded` and the `external` files, and `int8_folded_vs_external` on the
CPU with `normalization` null), `name` and `question` (as recorded), `a` and `b`
(accuracy run IDs), `images`, `top1_delta` (top-1 of a minus b),
`top1_agreement` (share of images with the same top-1 class),
`only_a_correct` / `only_b_correct`, `test` (`mcnemar_exact`), `p_value`,
`significant` (p below `significance_level`, 0.05), and `display`: the delta in
points, the agreement in percent, the p-value ("0.055", "<0.001") and
`verdict`, the test's result in words ("not significant (McNemar p = 0.367)").
Display strings format the recorded values (negative numbers use the true minus sign −), so a p-value of 0.0545 shows as
"0.055".

`summaries[]`: each comparison on the folded files (the published cells, and
`int8_folded_vs_external`) over the image models: `models`, `top1_delta_min` /
`_max`, `p_value_min` / `_max`, `significant_count`, and `display` with both
ranges ("+0.13 to +0.15 points", "0.225–0.367").

Version 1.1.0 added `top1_delta_vs_cpu_fp32`, `display`, `evaluation`,
`comparisons`, `summaries` and `significance_level`.
Version 1.2.0 shows negative numbers in display strings with the true minus sign (−) instead of the hyphen-minus.

### accuracy_vs_speed

One point per model and cell (the headline cells): `p50_ms` (headline median),
`metric` (`top1` for the image models, `roc_auc` for the autoencoder), `value`,
`value_ci95` (the top-1 Wilson interval; null for ROC-AUC), and `display` with
`value` and `value_ci95` formatted as in `accuracy`.

Version 1.1.0 added `value_ci95` and `display`.

### variants

Folded against external normalization, INT8 at batch 1, on the CPU and the NPU,
per image model. `rows[]`: `model`, `cell`, `batch`, `folded` and `external`
(each: `variant`, `attempts`, `p50_ms`, `p90_ms`, `p99_ms`, `accelerator_ms`,
`top1`), `folded_vs_external_p50_ratio` (below 1: folded is faster),
`folded_vs_external_accelerator_ratio` (NPU only; null on the CPU), and
`display`: `p50_change` and `accelerator_change` (the ratios minus 1 as signed
percentages) and `folded_top1` / `external_top1` (as in `accuracy`). Why folded
INT8 is faster on the NPU: [npu.md](npu.md).

`summaries[]`: per cell, the range of the p50 change over the models:
`p50_change_min`, `p50_change_max`, `folded_faster_everywhere`, and `display`
(`p50_change` "-13.6% to -10.5%"; `p50_reduction` "10.5%–13.6%", how much
faster the folded file is, or null unless it is faster on every model).

`accuracy[]`: per image model, the paired ImageNetV2 comparison of the folded
file with the external one in the same cell (`cpu_fp32`, `cpu_int8`): `name`,
`question`, `images`, `top1_folded`, `top1_external`, `top1_delta`,
`top1_agreement`, `only_folded_correct`, `only_external_correct`, `test`,
`p_value`, `significant` and `display` (formatted as in `accuracy`).
`accuracy_summaries[]`: per cell, the ranges over the models, `identical_top1`
(true when the two files pick the same top-1 class on every image for every
model: the FP32 files), `significant_count` and `display`.

Version 1.1.0 added `folded_vs_external_accelerator_ratio`, `display`,
`summaries`, `accuracy` and `accuracy_summaries`.
Version 1.2.0 shows negative numbers in display strings with the true minus sign (−) instead of the hyphen-minus.

### sustained

The sustained-load legs of each suite's pre-flight gate (latest pre-flight
attempt). `rows[]`: `suite`, `suite_name`, `started_utc` (of the pre-flight),
`label` (ResNet-18 FP32 on the CPU, ResNet-18 INT8 on the NPU), `duration_s`,
`window_s`, `iterations`, `p50_series_ms` (p50 of each window, in order),
`first_window_p50_ms`, `last_window_p50_ms`, `drift_ratio` (last / first - 1),
`provider` (`cpu` or `npu`, from the label) and `display` with the drift as a
signed percentage ("+10.7%"). `summaries[]`: per provider, the range of the
drift over all its legs: `provider`, `labels`, `legs`, `min`, `max` and
`display` ("+6.5% to +10.7%").

Rows also have `model` and `cell` (from the label), `windows[]` (`start_s`,
`end_s`, `p50_ms` and `display` with `time` "0–30 s" and `p50_ms` "13.28 ms")
and, in `display`, `duration` ("3 minutes"), `window` ("30 s") and the first and
last window's p50. Window times are measured time (the sum of the timed calls),
and an incomplete last window is not recorded.

`thermal`: `tolerance_ratio` (how much slower than the baseline a probe may be)
and per suite in `suites[]` the thermal baseline (`baseline_p50_ms`), the probe
after the last run (`final_p50_ms`, `final_drift_ratio`, signed) and their
display strings. `thermal.display`: `tolerance_ratio` ("3%"),
`final_drift_ratio` (the range over suites) and `final_faster` (the same as
unsigned "how much faster", or null unless every last probe was faster).
Recorded, never gated: it characterizes the device under continuous load and
says nothing about the burst-latency runs ([methodology.md](methodology.md)).

Version 1.1.0 added `provider`, `display` and `summaries`; 1.2.0 added
`model`, `cell`, `windows`, the other `display` strings and `thermal`.
Version 1.3.0 shows negative numbers in display strings with the true minus sign (−) instead of the hyphen-minus.

### spikes

Single-iteration latency spikes for all 79 configurations: an iteration is a
spike when it is more than twice its trial's median and at least 0.25 ms above
it. `rows[]`: `model`, `cell`, `batch`, `configuration` (run label, `_init` for
the initialization set), `set`, `attempts`, `attempts_flagged` (results with the
`latency_spikes_high` warning: spike rate above 2 % or mean shifted by more than
5 %), `spike_rate`, `mean_shift_ratio` (mean / mean without spikes - 1), `p50_ms`,
`mean_ms`, `mean_without_spikes_ms` (each `{median, min, max}`), and
`p50_flagged_vs_unflagged_ratio` (median p50 of the flagged attempts / of the
others, null unless both exist), and `display` with the medians of
`spike_rate` ("2.0%") and `mean_shift_ratio` ("+7.3%") as percentages. `main`
is true for the main configurations: latency set, the published model file and
the default graph finalization, i.e. the batch-1 cells and the batch sweep
(false for the initialization set, the external-normalization INT8 files and
finalization mode 1). Spikes move the mean and the high percentiles,
not the median: compare `p50_ms` with `mean_ms` and this ratio.

Version 1.1.0 added `display`; 1.2.0 added `main`; 1.3.0 added
`display.spike_rate_range` and `display.mean_shift_ratio_range` (the range across the
repetitions, in the same format).

### meta

No `rows`. `device` (manufacturer, model), `cpu` (as Windows reports it), `soc`
(`htp_arch` and `qnn_soc_model` as the QNN EP reports them; it does not report the
SoC model), `memory_total_bytes`, `os` (name, version, build, architecture),
`power` (source and power mode, the same for every result), `onnxruntime`, `qnn`
(EP version, SDK version, backend build, HTP architecture),
`results_schema_version`, `methodology_version` (the measurement method of
[methodology.md](methodology.md); changes when new numbers would not be
comparable with these), `repetitions` (3), `configurations`, `results`, `sets`
(trials, iterations, warm-up, threads, binding and idle per set), `suites[]` (per
source suite: edgebench commit, first and last result timestamp, attempts
published, thermal baseline p50), `models[]` (`model`, `display_name`, `task`:
`image_classification` or `anomaly_detection`, and `inputs` / `outputs`: the
graph's tensors at batch 1 with `name`, `dtype` and `shape`, as the results record
them), `cells[]` (display names), `latency_scope`. The builder fails if the results disagree on a value reported
here as a single one (device, OS build, power mode, versions, a model's tensors).

`display`: readable names derived from the recorded device: `processor` (the
product name and part number, from the part number in the CPU name Windows
reports: "Snapdragon X Plus (X1P64100)"; for a CPU name it has no
product name for, the recorded string without "(R)"/"(TM)" marks, and the
builder prints a warning), `device` (the laptop model as recorded) and `summary`
(both in one phrase).

Version 1.1.0 added `task`, `inputs` and `outputs` to `models[]`; 1.2.0 added
`display`.

## The results write-up

[results.md](results.md) is the written report on the published results. Its
prose is written by hand; its tables and every measured number in it are
generated by `scripts/build_results_tables.py` from `dashboard/data/` and, for
what the site data does not hold (paired accuracy comparisons, the spread of
trial medians, the suites' thermal probes), from the published results read
with the same code as `build_site_data.py`. The same script writes the
README's results and the published finalization-mode table in
[npu.md](npu.md). Generated parts sit between marker comments that render as
nothing:

```markdown
<!-- table:headline_latency -->
...generated table...
<!-- /table -->

The NPU is <!-- value:speedup_npu_int8_vs_cpu_fp32 -->...<!-- /value --> faster.
```

```powershell
.\.venv\Scripts\python.exe scripts\build_results_tables.py            # rewrites the marked parts
.\.venv\Scripts\python.exe scripts\build_results_tables.py --check    # fails if any is out of date
```

`--check` also enforces a rule on results.md's prose: outside the marked
parts, code and link targets, no number larger than 10 and no decimal number
may appear, so a measured value cannot be typed by hand. CI runs `--check`
after `build_site_data.py --check`.

Measurements that were never published but that the write-up compares with
(for example, the finalization-mode cost on the external-normalization INT8
files) are recorded in `docs/findings/` with `scripts/summarize_results.py`,
which reduces result files to the quoted values plus each file's path, SHA-256,
edgebench commit and time:

```powershell
.\.venv\Scripts\python.exe scripts\summarize_results.py <result.json> [...] --description "..." --output docs\findings\<name>.json
```
