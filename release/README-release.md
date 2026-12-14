# EdgeBench 1.0.0 for Windows on Snapdragon (ARM64)

EdgeBench measures how fast the same neural network runs on a laptop's CPU and
on its NPU, with ONNX Runtime and the Qualcomm QNN execution provider. This
zip holds the command-line tool and a small test model, so you can check your
own machine in a few minutes.

- Source, documentation and the full benchmark method: <https://github.com/mstfaatf/edgebench>
- Results on the tested device, with charts: <https://edgebench-npu.vercel.app/>

## Requirements

- A Windows 11 ARM64 laptop with a Snapdragon X processor. NPU runs need the
  Qualcomm NPU; CPU runs work on any Windows 11 ARM64 machine. The published
  results come from one device (a Surface Laptop 7 with a Snapdragon X Plus);
  other devices are untested.
- The **Microsoft Visual C++ Redistributable (ARM64)**, which `edgebench.exe`
  and `onnxruntime.dll` need: <https://aka.ms/vs/17/release/vc_redist.arm64.exe>.
  Without it `edgebench.exe` does not start (Windows reports a missing
  `VCRUNTIME140.dll` or `MSVCP140.dll`).
- An internet connection once, for `get_qnn.ps1` (NPU runs only).

## What is in the zip

| File | What it is |
|---|---|
| `edgebench.exe` | The benchmark tool (MIT) |
| `onnxruntime.dll`, `onnxruntime_providers_shared.dll` | ONNX Runtime 1.32.0 (MIT) |
| `models\conv1d_autoencoder_fp32_b1.onnx`, `models\conv1d_autoencoder_int8_b1.onnx` | A small Conv1D autoencoder (MIT), FP32 and INT8, batch 1, for the quick start |
| `get_qnn.ps1`, `bundle-pins.json` | Downloads the QNN files for the NPU (see below) |
| `LICENSE`, `THIRD_PARTY_NOTICES.md`, `licenses\` | Licenses and notices |

The QNN execution provider and the QNN backend libraries are **not** in the
zip. The backend libraries are Qualcomm software under Qualcomm's own license,
which does not allow passing them on by themselves, so `get_qnn.ps1` downloads
them from the official onnxruntime-qnn release.

## Quick start

Open PowerShell in the unzipped folder.

```powershell
# 1. Check the machine. Without the QNN files, doctor warns "NPU not installed"
#    and still exits 0 if the CPU path is healthy.
.\edgebench.exe doctor

# 2. A CPU run of the autoencoder. Result files go to .\results.
.\edgebench.exe run --model models\conv1d_autoencoder_fp32_b1.onnx --provider cpu --output-dir results

# 3. Download the QNN files for the NPU, then check again. get_qnn.ps1 prints
#    Qualcomm's license notice, copies the files next to edgebench.exe, and runs
#    `edgebench.exe doctor --require-npu`.
powershell -ExecutionPolicy Bypass -File .\get_qnn.ps1

# 4. An NPU run of the INT8 autoencoder.
.\edgebench.exe run --model models\conv1d_autoencoder_int8_b1.onnx --provider npu --output-dir results
```

Each run prints a summary and writes a JSON result file (plus the raw latencies
as CSV) to `results\`. For numbers you want to keep, close other programs,
plug in the charger and set the Windows power mode to "Best performance"
first; `doctor` warns about each of these.

The autoencoder is a tiny model, so on the NPU a single call costs more than
it saves: the NPU is not expected to win here. The image models are where it
does (see the results site). Treat these two runs as a check that the NPU path
works on your machine, not as a benchmark.

## Image models

The ResNet-18, MobileNetV2 and EfficientNet-Lite0 files are not in the zip: their
weights come from third parties and are exported, folded and quantized by the
scripts in the repository. To get them, build from source and follow
[docs/setup.md](https://github.com/mstfaatf/edgebench/blob/main/docs/setup.md)
and [docs/models.md](https://github.com/mstfaatf/edgebench/blob/main/docs/models.md).
The full benchmark suites, the published dataset and the checks that validate a
result file also live in the repository.

## Options

`.\edgebench.exe run --help` lists every option (threads, batch size, trials,
NPU precision and performance mode, EP context cache). The same options are in
[docs/cli.md](https://github.com/mstfaatf/edgebench/blob/main/docs/cli.md).

## Licenses

EdgeBench is MIT-licensed. ONNX Runtime is MIT-licensed (`licenses\onnxruntime\`).
The QNN files fetched by `get_qnn.ps1` are covered by `Qualcomm_LICENSE.pdf`
(the Qualcomm AI Stack License, copied next to `edgebench.exe`) and, for
`onnxruntime_providers_qnn.dll`, the MIT license in `licenses\onnxruntime-qnn\`.
See `THIRD_PARTY_NOTICES.md`.
