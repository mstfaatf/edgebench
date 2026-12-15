# EdgeBench

**CPU vs NPU machine-learning inference on Windows on Snapdragon, measured with ONNX Runtime.**

[![CI](https://github.com/mstfaatf/edgebench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mstfaatf/edgebench/actions/workflows/ci.yml)
[![Dashboard](https://github.com/mstfaatf/edgebench/actions/workflows/dashboard.yml/badge.svg?branch=main)](https://github.com/mstfaatf/edgebench/actions/workflows/dashboard.yml)
[![Release](https://img.shields.io/github/v/release/mstfaatf/edgebench)](https://github.com/mstfaatf/edgebench/releases/latest)
[![License: code MIT, data CC BY 4.0](https://img.shields.io/badge/license-code%20MIT%20%C2%B7%20data%20CC%20BY%204.0-blue)](#license)
[![Live site](https://img.shields.io/badge/live%20site-edgebench--npu.vercel.app-e80244)](https://edgebench-npu.vercel.app/)

**[Results website](https://edgebench-npu.vercel.app/)** ·
**[Download v1.0.0 (Windows ARM64)](https://github.com/mstfaatf/edgebench/releases/tag/v1.0.0)** ·
[Documentation](docs/) · [Cite](#citation)

[![The EdgeBench results website, home page](docs/images/dashboard-home.png)](https://edgebench-npu.vercel.app/)

EdgeBench measures how fast real models (three image classifiers and a time-series
autoencoder) run on the CPU and on the Qualcomm Hexagon NPU of a Snapdragon laptop. With
every result it records the configuration, the software versions, the libraries that were
loaded and the state of the machine; it checks where each node of the model actually ran;
and it writes schema-validated JSON plus CSV. The measurements, the data behind them and a
website that presents them are all in this repository.

## Key results

Latency is the model call only (no preprocessing), at batch 1, median of three
repetitions, in milliseconds. NPU FP16 is the FP32 file computed in FP16 on the NPU, which
has no FP32 compute.

<!-- table:readme_latency -->
| Model | CPU FP32 | CPU INT8 | NPU INT8 | NPU FP16 | NPU INT8 vs CPU FP32 |
|---|---|---|---|---|---|
| MobileNetV2 | 3.702 | 1.359 | 0.2607 | 0.5314 | 14.2× |
| ResNet-18 | 12.57 | 3.236 | 0.3137 | 0.9849 | 40.1× |
| EfficientNet-Lite0 | 5.845 | 1.656 | 0.2933 | 0.6441 | 19.9× |
| Conv1D autoencoder | 0.0374 | 0.0489 | 0.0501 | 0.0514 | 0.75× |
<!-- /table -->

<!-- table:readme_results -->
- At batch 1, NPU INT8 runs the image models 14.2–40.1× faster than CPU FP32 and 5.2–10.3× faster than CPU INT8 (p50 latency; ResNet-18 0.3137 ms on the NPU against 12.57 ms on the CPU, 40.1×; MobileNetV2 14.2×).
- For a tiny model the NPU does not help: the Conv1D autoencoder takes 0.0501 ms on the NPU against 0.0374 ms on the CPU (0.75×), because the per-call overhead dominates.
- Startup matters for short-lived programs: creating an NPU INT8 session for an image model takes 1,827–2,030 ms (compiling the model) or 214–222 ms from a cached EP context, against 24.5–38.0 ms on the CPU, so NPU INT8 only gets ahead of CPU FP32 after 151–524 batch-1 calls from a cold start, or 15–55 from a cached one.
- Under sustained load (ResNet-18, run continuously for minutes) the CPU's latency rose by +6.5% to +10.7% while the NPU's changed by only +0.1% to +0.4%; no temperatures or clock speeds were recorded, so the cause is not measured.
- INT8 on the NPU is as accurate as INT8 on the CPU (no significant difference on ImageNetV2).

In short: an image-sized model loaded once and run many times belongs on the NPU; a one-off call, a program that exits after a few calls, or a tiny model is better off on the CPU. These results come from one laptop.

Details, method and limitations: [docs/results.md](docs/results.md).
<!-- /table -->

## Test setup

| | |
|---|---|
| Device | Microsoft Surface Laptop, 7th Edition (Snapdragon X Plus, X1P64100) |
| OS | Windows 11 ARM64 |
| ONNX Runtime | 1.32.0 (CPU execution provider) |
| QNN execution provider / QAIRT SDK | 2.8.0 / 2.52.0 (HTP v73) |
| Conditions | AC power, "Best performance" power mode, idle machine checked before every run |

**Only this one device has been tested.** Other Snapdragon X laptops should work but
their numbers will differ, and nothing here says how any other chip or NPU behaves.
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to share results from another device.

## Get it

### A. The release zip

The [v1.0.0 release](https://github.com/mstfaatf/edgebench/releases/tag/v1.0.0) holds
`edgebench.exe`, ONNX Runtime, a small test model and a `SHA256SUMS.txt` to check the
download. You need a Windows 11 ARM64 laptop with a Snapdragon X processor (the NPU runs
need its NPU) and the
[Microsoft Visual C++ Redistributable (ARM64)](https://aka.ms/vs/17/release/vc_redist.arm64.exe).

```powershell
# Unzip, open PowerShell in the folder, then:
.\edgebench.exe doctor                      # checks the machine; works before the NPU files are installed
.\edgebench.exe run --model models\conv1d_autoencoder_fp32_b1.onnx --provider cpu --output-dir results
powershell -ExecutionPolicy Bypass -File .\get_qnn.ps1    # downloads the NPU files, then re-checks
.\edgebench.exe run --model models\conv1d_autoencoder_int8_b1.onnx --provider npu --output-dir results
```

The Qualcomm QNN files are not in the zip: `get_qnn.ps1` downloads them from the official
onnxruntime-qnn release, verifies their SHA-256 and shows Qualcomm's license notice first;
by running it you accept that license. The image models are not in the zip either; they
are built from their original weights with the scripts in this repository (see B). The
autoencoder is tiny, so the NPU is not expected to win on it; treat that run as a check
that the NPU path works.

### B. Build from source

Needs Visual Studio 2022 with the C++ ARM64 tools, PowerShell and, for preparing models
and running the scripts, native ARM64 Python 3.12. In a Developer PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_deps.ps1   # ONNX Runtime + QNN EP, pinned by SHA-256
cmake --preset arm64-release
cmake --build --preset arm64-release
ctest --preset arm64-release -L "unit|ort" --output-on-failure
.\build\arm64-release\bin\Release\edgebench.exe doctor
```

[docs/setup.md](docs/setup.md) covers the Python environment, downloading the datasets and
making the model files; [docs/cli.md](docs/cli.md) lists every command and option. Examples:

```powershell
# CPU, 4 threads, 3 trials of 200 iterations (defaults)
edgebench run --model models\mobilenetv2\mobilenetv2_fp32_b1.onnx
# NPU, INT8 as stored, strict mode (no CPU fallback) by default
edgebench run --model models\mobilenetv2\mobilenetv2_int8_b1.onnx --provider npu --ep-cache use --init-breakdown --profile-accelerator
# an FP32 model on the NPU needs FP16 compute
edgebench run --model models\mobilenetv2\mobilenetv2_fp32_b1.onnx --provider npu --npu-fp16
# a whole plan of runs, in rotated order, behind a pre-flight check of the machine
edgebench suite benchmarks\configs\smoke.json
```

Results land in `benchmarks\results\local\` and never overwrite an earlier file. Check
one with `python scripts\validate_results.py --strict <file>`. NPU specifics (strict mode,
precision, `--htp-graph-finalization-mode`, `--htp-vtcm-mb`, the EP context cache) are in
[docs/npu.md](docs/npu.md); suites are in [docs/suite.md](docs/suite.md).

## How it works

A C++ engine on ONNX Runtime times only the model call, over repeated trials in a rotated
order, and records the machine state around them. A set of Python scripts prepares the
models (export, normalization folding, INT8 quantization), checks accuracy, and validates
and publishes the results. A static website shows the published data. The method is
explained on the site's [Methodology](https://edgebench-npu.vercel.app/methodology/)
and [How it's built](https://edgebench-npu.vercel.app/how-its-built/) pages and in
[docs/methodology.md](docs/methodology.md) and [docs/architecture.md](docs/architecture.md).

## Reproducing and verifying the results

The published latency dataset is in `benchmarks/results/published/latency/` (tag
`latency-dataset-1.0.0`), licensed CC BY 4.0. From a clone, on any computer with Python:

```powershell
python scripts\verify_provenance.py                 # every published file against its recorded SHA-256
python scripts\validate_results.py --strict benchmarks\results\published
python scripts\build_site_data.py --check           # the site's data files rebuild identically
python scripts\build_results_tables.py --check      # so do the tables in this README and docs/results.md
```

On a Snapdragon device, `edgebench suite benchmarks\configs\spot_check.json` repeats eight
of the configurations and `scripts\compare_with_published.py` compares them with the
published ranges. The [Downloads page](https://edgebench-npu.vercel.app/downloads/) has the same commands.

## Known limitations and open questions

- **One device.** Every number comes from one laptop, one power mode and one two-day
  measurement window.
- **Cold NPU start.** Creating an NPU session from a model takes about two seconds at batch
  1. The profiler accounts for only part of it; the rest (backend and device setup) is not
  observable from the outside here. An EP context cache removes most of it.
- **Folded normalization.** Folding the normalization into the first convolution makes
  INT8 models faster on the NPU. Only the input stage differs between the files, but the
  exact mechanism is not established, and the gain largely disappears under graph
  finalization mode 1, for a reason that is also unknown.
- **Batch 8 on the NPU.** INT8 image models at batch 7 and above compute slightly
  different outputs from batch 1, traced to the final fully connected layer's
  requantization; accuracy is unchanged ([docs/npu.md](docs/npu.md)). Why the change starts
  at batch 7 is not known.
- **Sustained load.** The CPU slows down over minutes of continuous work and the NPU does
  not; no temperatures or clock speeds were recorded, so the cause is not measured.
- **Autoencoder.** Its INT8 version flags more of the labelled anomalies than its FP32
  version, but that difference comes from the calibrated INT8 input range, which clips
  unusual values like a range check. It is not evidence about INT8 as such, and the
  autoencoder is not a general anomaly detector.
- **Accuracy** is measured on ImageNetV2, which is harder than the usual validation set,
  so absolute top-1 is lower than commonly quoted; compare configurations with each
  other. On the same INT8 file the NPU matches the CPU within 0.15 top-1 points.

## Documentation

- [docs/results.md](docs/results.md): the published results: CPU vs NPU
  latency, batching, initialization, accuracy, sustained load, variability
  and limitations
- [docs/methodology.md](docs/methodology.md): what is timed, trial structure,
  statistics, recorded system state, and what EdgeBench does not claim
- [docs/models.md](docs/models.md): supported models (MobileNetV2, ResNet-18,
  EfficientNet-Lite0, and the imported Conv1D autoencoder), weights, export
  settings and checks; which input each file expects (normalized, or [0, 1] for
  the normalization-folded files)
- [docs/accuracy.md](docs/accuracy.md): accuracy of every variant on ImageNetV2,
  CPU and NPU, and the CPU vs NPU comparison
- [docs/autoencoder.md](docs/autoencoder.md): time-series anomaly-detection
  autoencoder: NAB data, windows and splits, Colab training, the committed
  source and its exact graph clean-up, INT8, NPU checks and the
  anomaly-detection evaluation on CPU and NPU
- [docs/npu.md](docs/npu.md): NPU runs: doctor, device and bundle checks,
  strict mode, precision, provider options, initialization, the EP context
  cache, accelerator time, batch equivalence, and why NPU INT8 image models
  compute different outputs from batch 7 up
- [docs/cli.md](docs/cli.md): `edgebench` commands, options, output and exit
  codes
- [docs/suite.md](docs/suite.md): experiment suites: configuration files,
  matrix expansion, run order, run IDs, the pre-flight gate, the manifest,
  resuming and the duration estimate
- [docs/site-data.md](docs/site-data.md): the published latency dataset and the
  dashboard's datasets: selection, provenance, every field and its aggregation
- [docs/results-schema.md](docs/results-schema.md): result file format (JSON
  Schema in [schemas/](schemas/))
- [docs/architecture.md](docs/architecture.md): engine structure
- [docs/setup.md](docs/setup.md): environment, data and model preparation,
  building, tests and continuous integration
- [docs/feasibility.md](docs/feasibility.md): technical note on CPU and NPU
  execution, NPU verification, accuracy and the evidence behind the methodology

## Repository layout

| Path | Contents |
|---|---|
| `engine/` | C++ engine: `edgebench_core` library, `edgebench` CLI, tests |
| `release/` | The release package's README; `scripts/package_release.ps1` builds the zip |
| `tools/` | Diagnostics: `ort_probe` (C++ CPU/NPU runner), QNN rejection check |
| `scripts/` | Dependency fetch, data and model preparation, NPU checks, result validation |
| `schemas/` | JSON Schema for result, accuracy, doctor, suite and model-recipe files, one file per version |
| `datasets/` | Manifests of the evaluation and calibration data (images: path, label, SHA256; the NAB time series: windows and splits); the data is downloaded, not committed |
| `notebooks/` | Colab notebook that trains the Keras autoencoder and exports it to ONNX |
| `models/` | Model manifest (committed), the committed autoencoder source in `models/sources/`; model files are made locally |
| `benchmarks/` | Suite configurations (`configs/`) and results (`results/published/` is committed, `results/local/` is not) |
| `dashboard/` | The static results website (Next.js) and the datasets it reads (`dashboard/data/`) |
| `ml/` | Short notes on model export, quantization and validation, each pointing to the scripts in `scripts/` |
| `docs/` | Documentation |

## Contributing

Bug reports, tests, documentation, new models and results from other Snapdragon devices
are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes the scope, how to run the
checks, how to add a model or an execution provider and how to share results.

## License

EdgeBench's code is released under the [MIT License](LICENSE). The published
benchmark data in [benchmarks/results/published/](benchmarks/results/published/)
and [dashboard/data/](dashboard/data/) is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
([notice](benchmarks/results/published/LICENSE)); when you reuse it, credit it as
"EdgeBench latency dataset, Mustafa Atif, https://github.com/mstfaatf/edgebench".
Third-party components
(ONNX Runtime, the QNN execution provider and Qualcomm's QNN libraries, C++
libraries, models and datasets) are downloaded at build or run time, not stored
in the repository; their licenses are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

Cite EdgeBench with the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this
repository" button reads it):

> Atif, M. (2026). *EdgeBench: CPU vs NPU inference on Windows on Snapdragon* (Version 1.0.0)
> [Computer software]. <https://github.com/mstfaatf/edgebench>

The data is marked with the tag `latency-dataset-1.0.0`.

## Author

Built by [Mustafa Atif](https://edgebench-npu.vercel.app/about/)
([GitHub](https://github.com/mstfaatf)). Security issues: see [SECURITY.md](SECURITY.md).

