# Results: CPU and NPU inference on a Snapdragon X laptop

This is the write-up of the published latency dataset
(`benchmarks/results/published/latency/`) and the published accuracy results
(`benchmarks/results/published/accuracy/`). It is meant for a developer
deciding whether running a model on the Snapdragon NPU is worth it.

The tables and every measured number on this page are generated from the
site data in `dashboard/data/` and the published results by
`scripts/build_results_tables.py`; CI fails if they are out of date
([Reproducing](#reproducing)). The prose is written by hand.

## Summary

On this device, the NPU running INT8 models is
<!-- value:speedup_npu_int8_vs_cpu_fp32 -->14.2–40.1×<!-- /value --> faster
than the CPU running FP32, and
<!-- value:speedup_npu_int8_vs_cpu_int8 -->5.2–10.3×<!-- /value --> faster than
the CPU running the same INT8 file, for the three image models at batch 1
(median latency). With FP16 compute on FP32 files the NPU is still
<!-- value:speedup_npu_fp16_vs_cpu_fp32 -->7.0–12.8×<!-- /value --> faster than
the CPU in FP32. The NPU does not help a tiny model: the Conv1D autoencoder
takes <!-- value:ae_npu_int8_p50 -->0.0501<!-- /value --> ms on the NPU and
<!-- value:ae_cpu_fp32_p50 -->0.0374<!-- /value --> ms on the CPU, because
about <!-- value:ae_host_share -->40.1%<!-- /value --> of its NPU latency is
per-call host overhead, not compute. INT8 on the NPU is as accurate as INT8 on
the CPU for the image models (no significant difference on ImageNetV2), and
INT8 costs at most a few tenths of a point of top-1 against FP32. The price
of the NPU is startup: creating a session compiles the model for the HTP,
which takes <!-- value:npu_cold_s -->1.6–2.0<!-- /value --> s; loading a
precompiled EP context instead takes
<!-- value:npu_cached_ms -->211–222<!-- /value --> ms, so applications should
cache it.

## Setup

| | |
|---|---|
| Device | <!-- value:device -->Microsoft Surface Laptop, 7th Edition<!-- /value --> |
| SoC (CPU name reported by Windows) | <!-- value:cpu -->Snapdragon(R) X 10-core X1P64100 @ 3.40 GHz<!-- /value -->, HTP <!-- value:htp_arch -->v73<!-- /value --> |
| Memory | <!-- value:memory_gb -->16<!-- /value --> GiB |
| OS | <!-- value:os -->Windows 11 Home 26H2 (build 26300.9974, arm64)<!-- /value --> |
| ONNX Runtime | <!-- value:onnxruntime -->1.32.0<!-- /value --> (CPU execution provider) |
| QNN execution provider | <!-- value:qnn_ep -->2.8.0<!-- /value -->, QNN SDK <!-- value:qnn_sdk -->2.52.0<!-- /value -->, HTP backend <!-- value:qnn_backend_build -->v2.52.0.261104115025<!-- /value --> |
| Power | on AC, Windows power mode "Best performance" |
| Runs | <!-- value:run_dates -->2026-12-03 to 2026-12-04<!-- /value --> (UTC) |

Models: MobileNetV2, ResNet-18 and EfficientNet-Lite0 (ImageNet
classifiers), and a small Conv1D autoencoder for time-series anomaly
detection ([models.md](models.md), [autoencoder.md](autoencoder.md)). Each
is measured in four cells, the 2×2 matrix of provider and precision:

- **CPU FP32** and **CPU INT8**: ONNX Runtime's CPU execution provider, four
  intra-op threads.
- **NPU INT8**: the QNN execution provider on the HTP, strict mode (no CPU
  fallback), burst performance mode.
- **NPU FP16**: the same FP32 file on the NPU with FP16 compute (the HTP has
  no FP32 compute).

INT8 files are static QDQ, per-channel signed 8-bit weights, calibrated on
Imagenette. Every published image-model cell uses the files with the input
normalization folded into the first convolution (`fp32_folded`,
`int8_folded`); the external-normalization INT8 files are a secondary
configuration at batch 1 ([methodology.md](methodology.md#which-model-file-each-published-result-uses)).
Latency is the `Run` call only, with preallocated inputs and outputs
(IoBinding); preprocessing is excluded.

The dataset holds <!-- value:results_count -->237<!-- /value --> results:
<!-- value:configurations_count -->79<!-- /value --> configurations, each run in
three repetitions spread over the session in a balanced rotated order. There
are two measurement sets:

- **Latency** (<!-- value:latency_configurations -->57<!-- /value -->
  configurations): three trials of
  <!-- value:latency_iterations -->100<!-- /value --> timed iterations after
  <!-- value:latency_warmup -->20<!-- /value --> warm-up iterations, with an
  idle cooldown of <!-- value:trial_cooldown_ms -->2,000<!-- /value --> ms
  before each trial; NPU sessions load a cached EP context, and a separate
  profiled pass records the NPU's accelerator time.
- **Initialization** (<!-- value:init_configurations -->22<!-- /value -->
  configurations, every batch-1 cell): five trials of
  <!-- value:init_iterations -->20<!-- /value --> iterations, each starting
  from a cold session; NPU trials also time a context build and a cached load.

Every number below is the median over the three repetitions of a statistic
of each repetition (for latency, its pooled p50); ranges are the lowest and
highest repetition. The results come from two suite runs of the same
configurations: an overnight suite contributed
<!-- value:suite_full_attempts -->182<!-- /value --> results and a top-up
suite the remaining <!-- value:suite_topup_attempts -->55<!-- /value -->,
replacing the repetitions the overnight suite could not verify thermally
([site-data.md](site-data.md#published-latency-results)). Each suite passed
a pre-flight gate before its first run: AC power and Best performance, sleep
disabled for longer than the suite, no other process using the NPU, an idle
machine, a clean `edgebench doctor`, and a thermal baseline the machine had to
return to before measuring; a probe at run boundaries rechecked that baseline
during the suite ([suite.md](suite.md#pre-flight-gate),
[methodology.md](methodology.md)).

## Latency at batch 1

<!-- table:headline_latency -->
| Model | Cell | File | p50 ms, median (min-max) | p99 ms | NPU accelerator ms | Host ms (p50 - accelerator) |
|---|---|---|---|---|---|---|
| MobileNetV2 | CPU FP32 | `fp32_folded` | 3.702 (3.657–3.706) | 4.08 | n/a |  |
| MobileNetV2 | CPU INT8 | `int8_folded` | 1.359 (1.356–1.392) | 1.49 | n/a |  |
| MobileNetV2 | NPU INT8 | `int8_folded` | 0.2607 (0.2604–0.2608) | 0.3131 | 0.228 | 0.0327 |
| MobileNetV2 | NPU FP16 | `fp32_folded` | 0.5314 (0.5304–0.5323) | 0.6456 | 0.499 | 0.0324 |
| ResNet-18 | CPU FP32 | `fp32_folded` | 12.57 (12.54–12.63) | 12.95 | n/a |  |
| ResNet-18 | CPU INT8 | `int8_folded` | 3.236 (3.21–3.241) | 3.365 | n/a |  |
| ResNet-18 | NPU INT8 | `int8_folded` | 0.3137 (0.3137–0.3153) | 0.4139 | 0.282 | 0.0317 |
| ResNet-18 | NPU FP16 | `fp32_folded` | 0.9849 (0.9846–0.9859) | 1.968 | 0.951 | 0.0339 |
| EfficientNet-Lite0 | CPU FP32 | `fp32_folded` | 5.845 (5.794–5.878) | 6.261 | n/a |  |
| EfficientNet-Lite0 | CPU INT8 | `int8_folded` | 1.656 (1.633–1.675) | 1.803 | n/a |  |
| EfficientNet-Lite0 | NPU INT8 | `int8_folded` | 0.2933 (0.2931–0.2952) | 0.3332 | 0.262 | 0.0313 |
| EfficientNet-Lite0 | NPU FP16 | `fp32_folded` | 0.6441 (0.6426–0.6444) | 0.7253 | 0.607 | 0.0371 |
| Conv1D autoencoder | CPU FP32 | `fp32` | 0.0374 (0.0368–0.0382) | 0.0502 | n/a |  |
| Conv1D autoencoder | CPU INT8 | `int8` | 0.0489 (0.0488–0.0501) | 0.0666 | n/a |  |
| Conv1D autoencoder | NPU INT8 | `int8` | 0.0501 (0.0501–0.0502) | 0.4025 | 0.03 | 0.0201 |
| Conv1D autoencoder | NPU FP16 | `fp32` | 0.0514 (0.0512–0.0515) | 0.3755 | 0.031 | 0.0204 |
<!-- /table -->

Speedups are ratios of the medians:

<!-- table:headline_speedups -->
| Model | NPU INT8 vs CPU FP32 | NPU INT8 vs CPU INT8 | NPU FP16 vs CPU FP32 |
|---|---|---|---|
| MobileNetV2 | 14.2× | 5.2× | 7.0× |
| ResNet-18 | 40.1× | 10.3× | 12.8× |
| EfficientNet-Lite0 | 19.9× | 5.6× | 9.1× |
| Conv1D autoencoder | 0.75× | 0.98× | 0.73× |
<!-- /table -->

The NPU latency has two parts. The **accelerator time** is what the HTP
itself reports for executing the graph (from a separate profiled pass, never
from the timed runs; [methodology.md](methodology.md#accelerator-time)). The
rest, p50 minus accelerator time, is host work: the call through ONNX Runtime
and the QNN EP, the transfer of inputs and outputs, and synchronization with
the HTP. That host part is nearly constant,
<!-- value:npu_host_ms -->0.020–0.037 ms<!-- /value --> per call whatever the
model, so it matters only when the compute is small. For the image models it
is a small share of the
<!-- value:npu_int8_image_p50 -->0.2607–0.3137 ms<!-- /value --> NPU INT8
latency. The autoencoder's HTP compute takes only
<!-- value:ae_npu_accelerator_ms -->0.03<!-- /value --> ms, so the host part is
<!-- value:ae_host_share -->40.1%<!-- /value --> of its NPU latency; at that
size the CPU, which has no such hand-off, is faster. CPU INT8 is also slower
than CPU FP32 for the autoencoder, at every batch size; presumably its graph
is too small for the INT8 kernels to pay for the quantize and dequantize
steps around them (not investigated).

## Batching

Per-sample throughput at batch 1, 4 and 8 (samples per second, from the
median p50 of each batch size):

<!-- table:batch_throughput -->
| Model | Cell | b1 samples/s | b4 samples/s | b8 samples/s | b8 vs b1 |
|---|---|---|---|---|---|
| MobileNetV2 | CPU FP32 | 270 | 329 (b) | 318 (b) | +17.8% |
| MobileNetV2 | CPU INT8 | 736 | 826 | 860 | +16.9% |
| MobileNetV2 | NPU INT8 | 3,836 | 4,690 | 4,540 (a) | +18.4% |
| MobileNetV2 | NPU FP16 | 1,882 | 1,974 | 2,075 | +10.3% |
| ResNet-18 | CPU FP32 | 79.6 | 79.8 | 80.5 | +1.2% |
| ResNet-18 | CPU INT8 | 309 | 342 | 344 | +11.3% |
| ResNet-18 | NPU INT8 | 3,188 | 4,147 | 4,250 (a) | +33.3% |
| ResNet-18 | NPU FP16 | 1,015 | 1,204 | 1,192 | +17.4% |
| EfficientNet-Lite0 | CPU FP32 | 171 | 196 (b) | 191 (b) | +11.8% |
| EfficientNet-Lite0 | CPU INT8 | 604 | 668 | 689 | +14.1% |
| EfficientNet-Lite0 | NPU INT8 | 3,409 | 4,293 | 4,249 (a) | +24.6% |
| EfficientNet-Lite0 | NPU FP16 | 1,553 | 1,620 | 1,608 | +3.6% |
| Conv1D autoencoder | CPU FP32 | 26,738 | 39,409 | 45,070 | +68.6% |
| Conv1D autoencoder | CPU INT8 | 20,450 | 29,412 | 32,116 | +57.0% |
| Conv1D autoencoder | NPU INT8 | 19,960 | 70,423 | 103,226 | +417.2% |
| Conv1D autoencoder | NPU FP16 | 19,455 | 57,720 | 75,472 | +287.9% |

(a) Outputs differ from batch 1 enough to change predictions (`batch_not_equivalent`): a different computation.  
(b) Outputs differ from batch 1 by rounding only; predictions are the same (`batch_rounding_only`).
<!-- /table -->

For the image models the CPU gains little from batching (best of b4 and b8:
<!-- value:cpu_image_batch_gain -->1.2%–21.8%<!-- /value --> over b1; ResNet-18
FP32 not at all), and the NPU gains somewhat more
(<!-- value:npu_image_batch_gain -->4.3%–33.3%<!-- /value -->), with most of
the gain already at b4. The autoencoder is a different case: its batch-1 call
is mostly fixed overhead, so batching amortizes it, and NPU INT8 throughput
at b8 is <!-- value:ae_npu_int8_b8_gain -->+417.2%<!-- /value --> above b1
(CPU FP32: <!-- value:ae_cpu_fp32_b8_gain -->+68.6%<!-- /value -->).

**NPU INT8 at batch 8 is a different computation** for the image models
(marked (a)). From seven rows on, the HTP backend's default graph
finalization compiles the final fully connected layer into a kernel that
rounds its output differently, so the logits differ from batch 1 by one
quantization step on about a fifth of the values and a few top-1 predictions
change ([npu.md](npu.md#batch-size-and-int8-outputs)). Accuracy is the same:
on ImageNetV2, b8 against b4 differs by
<!-- value:b8_top1_delta -->-0.05 to +0.00 points<!-- /value --> of top-1
(McNemar p at least <!-- value:b8_top1_p_min -->0.424<!-- /value -->; table in
[Accuracy](#accuracy)). Graph finalization mode 1 makes b8 compute exactly
the batch-1 outputs. It costs
<!-- value:finalization_cost -->+24.5%, +57.0%, +24.3%<!-- /value --> of p50
latency at b8 (MobileNetV2, ResNet-18, EfficientNet-Lite0):

<!-- table:finalization -->
| Model | Default p50 ms | Mode 1 p50 ms | Cost (p50) | Default accelerator ms | Mode 1 accelerator ms | Cost (accelerator) |
|---|---|---|---|---|---|---|
| MobileNetV2 | 1.762 (1.755–1.786) | 2.194 (2.172–2.2) | +24.5% | 1.612 | 2.024 | +25.6% |
| ResNet-18 | 1.882 (1.845–1.893) | 2.956 (2.954–2.956) | +57.0% | 1.716 | 2.806 | +63.5% |
| EfficientNet-Lite0 | 1.883 (1.865–1.887) | 2.341 (2.335–2.381) | +24.3% | 1.719 | 2.179 | +26.8% |
<!-- /table -->

### Why the finalization cost is larger than first measured

When this effect was investigated, mode 1 cost
<!-- value:investigation_cost -->+15.3%, +29.4%, +10.0%<!-- /value --> at b8,
about half of the published cost. The difference is the model files, not the
measurement. The investigation (and the local 2×2 matrix that followed it)
ran the external-normalization INT8 files; the published runs use the folded
ones:

<!-- table:finalization_reconciliation -->
| Model | INT8 file | Measured with | Default p50 ms | Mode 1 p50 ms | Cost (p50) | Default accelerator ms | Mode 1 accelerator ms | Cost (accelerator) |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | external | Python `session.run`, Balanced | 1.983 | 2.286 | +15.3% |  |  |  |
|  | external | edgebench, Best performance | 1.939 | 2.244 | +15.7% | 1.761 | 2.079 | +18.1% |
|  | folded (published) | edgebench, Best performance | 1.762 | 2.194 | +24.5% | 1.612 | 2.024 | +25.6% |
| ResNet-18 | external | Python `session.run`, Balanced | 2.185 | 2.827 | +29.4% |  |  |  |
|  | external | edgebench, Best performance | 2.103 | 2.765 | +31.5% | 1.964 | 2.622 | +33.5% |
|  | folded (published) | edgebench, Best performance | 1.882 | 2.956 | +57.0% | 1.716 | 2.806 | +63.5% |
| EfficientNet-Lite0 | external | Python `session.run`, Balanced | 2.223 | 2.447 | +10.0% |  |  |  |
|  | external | edgebench, Best performance | 2.125 | 2.365 | +11.3% | 1.965 | 2.21 | +12.5% |
|  | folded (published) | edgebench, Best performance | 1.883 | 2.341 | +24.3% | 1.719 | 2.179 | +26.8% |
<!-- /table -->

On the same external files, the investigation's Python loop and edgebench
agree (costs within two points), so the harness, power mode and the
p50-against-accelerator choice do not explain the gap: in accelerator time
the external files cost
<!-- value:external_accel_cost -->+18.1%, +33.5%, +12.5%<!-- /value --> and the
folded ones <!-- value:published_accel_cost -->+25.6%, +63.5%, +26.8%<!-- /value -->.
What changes is the default graph. Folding makes the default b8 graph faster
on the HTP (<!-- value:fold_effect_default -->-12.6% to -8.5%<!-- /value -->
accelerator time, the same input-stage gain as at batch 1; see
[Folded and external INT8](#folded-and-external-int8)), but under mode 1 the
gain mostly disappears
(<!-- value:fold_effect_mode1 -->-2.6% to +7.0%<!-- /value -->):

<!-- table:finalization_fold_effect -->
| Model | Folded vs external, default (accelerator) | Folded vs external, mode 1 (accelerator) |
|---|---|---|
| MobileNetV2 | -8.5% | -2.6% |
| ResNet-18 | -12.6% | +7.0% |
| EfficientNet-Lite0 | -12.5% | -1.4% |
<!-- /table -->

So mode 1 costs more relative to a faster default. Why mode 1 loses the
folded files' advantage (for ResNet-18 the folded graph is even slower than
the external one under mode 1) is not known; the backend does not report
what its finalization modes change. The external-file runs are recorded in
`docs/findings/npu_finalization_external.json` (with the SHA-256 of each
result file) and the investigation in `docs/findings/npu_int8_batch_size.json`.

## Initialization

Session creation, median over the three repetitions of each repetition's
median trial (range in brackets is the lowest and highest repetition):

<!-- table:init -->
| Model | Cell | Cold ms | Context build ms | Cached ms | Cold / cached |
|---|---|---|---|---|---|
| MobileNetV2 | CPU FP32 | 24.51 (22.2–24.51) |  |  |  |
| MobileNetV2 | CPU INT8 | 32.88 (32.59–34.71) |  |  |  |
| MobileNetV2 | NPU INT8 | 1827 (1810–2006) | 1825 (1819–2008) | 213.6 (202.4–214.2) | 8.6× |
| MobileNetV2 | NPU FP16 | 1759 (1744–1963) | 1971 (1758–1979) | 220.1 (213.4–223.9) | 8.0× |
| ResNet-18 | CPU FP32 | 38.01 (34.58–38.46) |  |  |  |
| ResNet-18 | CPU INT8 | 30.74 (28.47–32.71) |  |  |  |
| ResNet-18 | NPU INT8 | 1878 (1864–2053) | 2059 (1828–2073) | 215.2 (209.4–215.6) | 8.7× |
| ResNet-18 | NPU FP16 | 2049 (1988–2275) | 2299 (2213–2321) | 220.6 (211.2–223.7) | 9.3× |
| EfficientNet-Lite0 | CPU FP32 | 29.17 (28.03–32.32) |  |  |  |
| EfficientNet-Lite0 | CPU INT8 | 34.15 (31.05–34.82) |  |  |  |
| EfficientNet-Lite0 | NPU INT8 | 2030 (1813–2038) | 2040 (1865–2057) | 221.9 (212.5–225.4) | 9.1× |
| EfficientNet-Lite0 | NPU FP16 | 2004 (1798–2011) | 1988 (1842–2029) | 213.3 (208.2–214.6) | 9.4× |
| Conv1D autoencoder | CPU FP32 | 5.991 (5.891–7.177) |  |  |  |
| Conv1D autoencoder | CPU INT8 | 8.533 (8.096–10.99) |  |  |  |
| Conv1D autoencoder | NPU INT8 | 1595 (1580–1597) | 1590 (1400–1762) | 214 (213.2–217.8) | 7.5× |
| Conv1D autoencoder | NPU FP16 | 1756 (1592–1773) | 1779 (1585–1786) | 210.9 (208.8–212.7) | 8.3× |
<!-- /table -->

- **Cold** creates the session from the ONNX file. On the NPU that compiles
  and finalizes the graph for the HTP and sets up the backend; most of it is
  a fixed cost, about the same for the autoencoder as for ResNet-18.
- **Context build** is a cold creation that also writes the compiled graph as
  an EP context; it costs about as much as a cold start, sometimes somewhat
  more.
- **Cached** creates the session from that EP context: about
  <!-- value:npu_cached_ms -->211–222<!-- /value --> ms for every model,
  <!-- value:npu_cold_over_cached -->7.5–9.4×<!-- /value --> faster than cold.

A CPU session takes tens of milliseconds. The NPU's startup matters for
anything that creates sessions often: a command-line tool that runs a few
inferences, or a service that creates a session per request. The number of
batch-1 calls after which an NPU INT8 session (creation plus calls) has
taken less total time than a CPU session of the same model:

<!-- table:init_breakeven -->
| Model | Cold NPU vs CPU FP32 | Cold NPU vs CPU INT8 | Cached NPU vs CPU FP32 | Cached NPU vs CPU INT8 |
|---|---|---|---|---|
| MobileNetV2 | 524 | 1,634 | 55 | 165 |
| ResNet-18 | 151 | 633 | 15 | 64 |
| EfficientNet-Lite0 | 361 | 1,465 | 35 | 138 |
| Conv1D autoencoder | never | never | never | never |
<!-- /table -->

A cold NPU session needs hundreds to a few thousand calls to catch up with
the CPU; a cached one needs tens to about two hundred. Long-lived processes
amortize either. An application should build the EP context once (at install
or first run) and load it afterwards; the context is tied to the model, the
provider options and the QNN versions ([npu.md](npu.md#ep-context-cache)).

## Accuracy

ImageNetV2 matched-frequency, all
<!-- value:imagenet_images -->10,000<!-- /value --> images, top-1 / top-5 in
percent, same folded files as the latency results
([accuracy.md](accuracy.md)):

<!-- table:accuracy_classification -->
| Model | CPU FP32 top-1 / top-5 % | CPU INT8 top-1 / top-5 % | NPU INT8 top-1 / top-5 % | NPU FP16 top-1 / top-5 % |
|---|---|---|---|---|
| MobileNetV2 | 59.56 / 81.89 | 59.19 / 81.83 | 59.33 / 81.72 | 59.49 / 81.92 |
| ResNet-18 | 57.28 / 79.89 | 57.12 / 79.83 | 57.27 / 79.86 | 57.28 / 79.89 |
| EfficientNet-Lite0 | 62.77 / 84.02 | 62.72 / 84.14 | 62.85 / 84.08 | 62.76 / 84.05 |
<!-- /table -->

Paired comparisons on the same images (McNemar's exact test on the top-1
disagreements):

<!-- table:accuracy_significance -->
| Comparison | Model | Top-1 delta (points) | Top-1 agreement % | McNemar p |
|---|---|---|---|---|
| NPU INT8 vs CPU INT8 (same file) | MobileNetV2 | +0.14 | 95.38 | 0.367 |
|  | ResNet-18 | +0.15 | 96.15 | 0.225 |
|  | EfficientNet-Lite0 | +0.13 | 97.18 | 0.287 |
| CPU INT8 vs CPU FP32 (quantization) | MobileNetV2 | -0.37 | 92.12 | 0.055 |
|  | ResNet-18 | -0.16 | 94.66 | 0.291 |
|  | EfficientNet-Lite0 | -0.05 | 93.95 | 0.803 |
| NPU FP16 vs CPU FP32 (same file) | MobileNetV2 | -0.07 | 99.68 | 0.065 |
|  | ResNet-18 | +0.00 | 99.82 | 1.000 |
|  | EfficientNet-Lite0 | -0.01 | 99.80 | 1.000 |
| INT8 folded vs external (CPU) | MobileNetV2 | +0.01 | 94.34 | 1.000 |
|  | ResNet-18 | +0.04 | 95.04 | 0.825 |
|  | EfficientNet-Lite0 | +0.13 | 95.95 | 0.356 |
| NPU INT8 b8 vs b4 | MobileNetV2 | -0.04 | 99.48 | 0.541 |
|  | ResNet-18 | +0.00 | 99.01 | 1.000 |
|  | EfficientNet-Lite0 | -0.05 | 99.50 | 0.424 |
<!-- /table -->

- The NPU and the CPU running the same INT8 file agree: the NPU is
  <!-- value:npu_vs_cpu_int8_delta -->+0.13 to +0.15 points<!-- /value --> of
  top-1 off, with p of
  <!-- value:npu_vs_cpu_int8_p -->0.225–0.367<!-- /value -->, not significant.
  They do not compute identical logits (the HTP's INT8 arithmetic differs
  from the CPU's), so a few percent of individual predictions differ in
  both directions.
- INT8 against FP32 on the CPU costs
  <!-- value:int8_vs_fp32_delta -->-0.37 to -0.05 points<!-- /value -->;
  none is significant at the usual level (lowest p
  <!-- value:int8_vs_fp32_p_min -->0.055<!-- /value -->).
- FP16 compute on the NPU matches FP32 on the CPU almost image for image.
- The folded and external INT8 files are equally accurate.
- ImageNetV2 is harder than the ImageNet validation set, so these top-1
  values are well below the usual published ones for these models;
  they are for comparing cells, not models
  ([accuracy.md](accuracy.md#caveats)).

**Autoencoder** (NAB machine temperature series, test split of
<!-- value:ae_test_windows -->11,230<!-- /value --> windows; threshold = the
highest reconstruction error on anomaly-free validation data):

<!-- table:accuracy_anomaly -->
| Cell | ROC AUC | PR AUC | F1 | Precision | Recall | Events detected |
|---|---|---|---|---|---|---|
| CPU FP32 | 0.709 | 0.427 | 0.111 | 0.923 | 0.059 | 2 of 4 |
| CPU INT8 | 0.813 | 0.714 | 0.635 | 0.796 | 0.528 | 4 of 4 |
| NPU INT8 | 0.805 | 0.706 | 0.637 | 0.796 | 0.531 | 4 of 4 |
| NPU FP16 | 0.713 | 0.432 | 0.110 | 0.928 | 0.059 | 2 of 4 |
<!-- /table -->

The INT8 rows detect more anomalies than the FP32 rows, but INT8 is not the
better model. Its input range, fixed by calibration on anomaly-free training
data, clips out-of-range sensor values, and that clipping acts as a range
check that happens to flag the anomalous windows; FP32 reconstructs the input
more faithfully and is set off by one validation outlier
([autoencoder.md](autoencoder.md#anomaly-detection-evaluation)). NPU INT8 and
CPU INT8 rank windows similarly (Spearman
<!-- value:ae_npu_cpu_spearman -->0.779<!-- /value -->) and agree on
<!-- value:ae_npu_cpu_agreement -->99.92%<!-- /value --> of the flags; the NPU
flags <!-- value:ae_npu_only_flags -->9<!-- /value --> windows the CPU does
not (McNemar p <!-- value:ae_npu_cpu_p -->0.039<!-- /value -->, which
overstates the evidence because overlapping windows are not independent).

## Folded and external INT8

The same INT8 model with the input normalization folded into the first
convolution, against the file that expects normalized input, at batch 1:

<!-- table:variants -->
| Cell | Model | External p50 ms | Folded p50 ms | Folded vs external (p50) | External accelerator ms | Folded accelerator ms | Folded vs external (accelerator) |
|---|---|---|---|---|---|---|---|
| CPU INT8 | MobileNetV2 | 1.333 (1.319–1.353) | 1.359 (1.356–1.392) | +2.0% | n/a | n/a |  |
| CPU INT8 | ResNet-18 | 3.214 (3.21–3.215) | 3.236 (3.21–3.241) | +0.7% | n/a | n/a |  |
| CPU INT8 | EfficientNet-Lite0 | 1.669 (1.616–1.701) | 1.656 (1.633–1.675) | -0.8% | n/a | n/a |  |
| NPU INT8 | MobileNetV2 | 0.3018 (0.3017–0.3021) | 0.2607 (0.2604–0.2608) | -13.6% | 0.269 | 0.228 | -15.2% |
| NPU INT8 | ResNet-18 | 0.3505 (0.3502–0.3519) | 0.3137 (0.3137–0.3153) | -10.5% | 0.319 | 0.282 | -11.6% |
| NPU INT8 | EfficientNet-Lite0 | 0.3299 (0.3295–0.336) | 0.2933 (0.2931–0.2952) | -11.1% | 0.297 | 0.262 | -11.8% |
<!-- /table -->

On the NPU the folded file is
<!-- value:fold_npu_faster -->10.5%–13.6%<!-- /value --> faster although it
has more nodes and does more work (the normalization is part of its timed
graph, while the external file's runs on the CPU before the timed call). On
the CPU the two are within
<!-- value:fold_cpu_p50 -->-0.8% to +2.0%<!-- /value -->. What is known: the
whole NPU difference is accelerator time (the host part is the same), and
detailed QNN profiling places it in the input stage (input quantization,
layout change and the first convolution); the rest of the network takes the
same cycles. What is not known: which op in the input stage gains the time,
because per-op cycle counts overlap on the HTP's threads and do not add up to
the accelerator time ([npu.md](npu.md#folded-and-external-int8-latency)).

## Sustained load

Before each suite, the gate ran ResNet-18 for three minutes on the CPU (FP32)
and two minutes on the NPU (INT8), continuously, and recorded the p50 of each
half-minute window:

<!-- table:sustained -->
| Suite | Leg | Length | p50 ms per 30 s window | Last vs first window |
|---|---|---|---|---|
| `full` | `resnet18_b1_cpu_fp32` | 180 s | 13.28, 13.57, 14.15, 14.42, 14.7 | +10.7% |
| `full` | `resnet18_b1_npu_int8` | 120 s | 0.3529, 0.3532, 0.3543 | +0.4% |
| `full_topup` | `resnet18_b1_cpu_fp32` | 180 s | 13.24, 13.36, 13.55, 13.79, 14.09 | +6.5% |
| `full_topup` | `resnet18_b1_npu_int8` | 120 s | 0.353, 0.3543, 0.3533 | +0.1% |
<!-- /table -->

Under continuous load the CPU slowed by
<!-- value:sustained_cpu_drift -->+6.5% to +10.7%<!-- /value --> within three
minutes, steadily, while the NPU stayed flat
(<!-- value:sustained_npu_drift -->+0.1% to +0.4%<!-- /value -->). The
published numbers are therefore **burst latency**: every trial starts after
an idle cooldown, and the suite checks at run boundaries that the machine is
still at its thermal baseline. They show what a model costs on a machine that
is not already busy. A CPU workload that runs for minutes will be slower than
the tables say; an NPU workload, on this evidence, will not
([methodology.md](methodology.md#burst-vs-sustained-latency)).

## Variability and spikes

How much the p50 moves between the three trials of a result, and between the
three repetitions of a configuration (latency set):

<!-- table:variability -->
| Provider | Results | Trial-p50 CV, median | Trial-p50 CV, max | trial_spread_high | Rep-to-rep p50 spread, median | Rep-to-rep p50 spread, max |
|---|---|---|---|---|---|---|
| CPU | 81 | 0.9% | 8.8% | 0 | 1.0% | 11.2% |
| NPU | 90 | 0.2% | 2.2% | 0 | 0.5% | 2.6% |
<!-- /table -->

NPU latency is very repeatable; CPU latency moves more. The largest spread
between repetitions is
<!-- value:cpu_rep_spread_max -->11.2%<!-- /value --> of the p50
(<!-- value:cpu_rep_spread_max_config -->Conv1D autoencoder CPU INT8 at b4<!-- /value -->),
which is why every configuration has three repetitions spread over the
session and the median is reported. No published result has its trial
medians spread beyond the warning threshold (`trial_spread_high`:
<!-- value:trial_spread_high_count -->0<!-- /value -->).

A **spike** is a single iteration more than twice its trial's median and at
least a quarter of a millisecond above it; a result is flagged
`latency_spikes_high` when spikes shift its mean by more than 5% or exceed 2%
of its iterations ([methodology.md](methodology.md#spikes)).
<!-- value:spike_attempts -->38<!-- /value --> results in
<!-- value:spike_configurations -->19<!-- /value --> configurations are
flagged, all of them NPU runs with a p50 under a millisecond (at most
<!-- value:spike_max_p50_ms -->0.9855<!-- /value --> ms):

<!-- table:spikes -->
| Configuration | Attempts flagged | p50 ms | Spike rate (median) | Mean shift (median) | p50 flagged / unflagged |
|---|---|---|---|---|---|
| `mobilenetv2_b1_npu_int8_folded_init` | 3 of 3 | 0.2738 | 2.0% | +7.3% | all flagged |
| `mobilenetv2_b1_npu_int8_init` | 2 of 3 | 0.3114 | 2.0% | +5.1% | 0.999 |
| `mobilenetv2_b4_npu_int8_folded` | 1 of 3 | 0.8528 | 0.7% | +3.9% | 1.000 |
| `resnet18_b1_npu_int8_folded_init` | 1 of 3 | 0.3193 | 1.0% | +3.8% | 0.997 |
| `resnet18_b1_npu_int8_init` | 1 of 3 | 0.3555 | 1.0% | +4.4% | 0.995 |
| `resnet18_b1_npu_fp16_folded` | 1 of 3 | 0.9849 | 1.0% | +1.2% | 0.999 |
| `resnet18_b1_npu_fp16_folded_init` | 2 of 3 | 0.9855 | 4.0% | +4.4% | 1.001 |
| `efficientnet_lite0_b1_npu_int8_folded` | 1 of 3 | 0.2933 | 0.0% | 0.0% | 0.996 |
| `efficientnet_lite0_b1_npu_int8_folded_init` | 2 of 3 | 0.3016 | 2.0% | +7.0% | 0.997 |
| `efficientnet_lite0_b1_npu_int8_init` | 3 of 3 | 0.3378 | 3.0% | +10.7% | all flagged |
| `efficientnet_lite0_b4_npu_int8_folded` | 1 of 3 | 0.9317 | 0.3% | +0.5% | 1.022 |
| `efficientnet_lite0_b1_npu_fp16_folded_init` | 2 of 3 | 0.6454 | 2.0% | +5.2% | 0.998 |
| `conv1d_autoencoder_b1_npu_int8` | 3 of 3 | 0.0501 | 4.0% | +20.8% | all flagged |
| `conv1d_autoencoder_b1_npu_int8_init` | 3 of 3 | 0.0511 | 8.0% | +59.8% | all flagged |
| `conv1d_autoencoder_b4_npu_int8` | 3 of 3 | 0.0568 | 1.3% | +15.3% | all flagged |
| `conv1d_autoencoder_b8_npu_int8` | 1 of 3 | 0.0775 | 1.3% | +4.0% | 1.002 |
| `conv1d_autoencoder_b1_npu_fp16` | 2 of 3 | 0.0514 | 2.3% | +13.2% | 0.996 |
| `conv1d_autoencoder_b1_npu_fp16_init` | 3 of 3 | 0.0513 | 8.0% | +63.9% | all flagged |
| `conv1d_autoencoder_b4_npu_fp16` | 3 of 3 | 0.0693 | 2.7% | +9.8% | all flagged |
<!-- /table -->

On a run whose median is a few hundredths of a millisecond, one iteration of
a third of a millisecond is already a spike and a 5% mean shift, so the rule
is very sensitive there; the autoencoder's means move by tens of percent
while its medians do not. Where a configuration has both flagged and
unflagged repetitions, their p50s differ by a factor of
<!-- value:spike_p50_ratio -->0.995–1.022<!-- /value -->. That is why p50 is the
reported statistic: it is unaffected by rare, large outliers that dominate
the mean and the maximum. p90 and p99 are in the site data for anyone who
needs the tail.

## Limitations and open questions

- **One device, one unit.** Every number comes from a single Surface Laptop 7
  with a Snapdragon X Plus. Other Snapdragon X parts, other laptops (cooling,
  firmware, power limits) and other units of the same model may differ.
- **Ambient conditions were not controlled.** The suites ran on a desk at
  room temperature; the gate checks the machine's state, not the room.
- **Batches 1, 4 and 8 only.** The models were exported at those sizes; the
  INT8 b8 threshold (seven rows) was found with extra files that are not part
  of the dataset.
- **Burst latency.** Published numbers start from an idle, cool machine; see
  [Sustained load](#sustained-load) for how the CPU behaves otherwise.
- **The spike rule is sensitive on sub-millisecond runs** (above); it is
  reported, never used to exclude results.
- **The first CPU probe of a session is slower than the later ones.** The
  thermal probe (ResNet-18 on the CPU) measured
  <!-- value:suite_baselines -->13.31 and 13.32 ms<!-- /value --> at the start
  of the two suites, and the last probe of each ran
  <!-- value:final_probe_drift -->-5.9% to -5.2%<!-- /value --> against that,
  even when the suite started on a machine left idle and cool. The cause
  is unconfirmed (power-management ramp-up or a firmware speed limit are
  candidates); the one-sided thermal rule does not depend on it
  ([methodology.md](methodology.md#burst-vs-sustained-latency)).
- **Which op makes the folded INT8 files faster on the NPU is not settled**,
  nor why finalization mode 1 removes that gain.
- **NPU cold initialization costs about two seconds** regardless of model
  size; the profile does not show where that time goes (backend and device
  setup are not in it).
- **QNN EP workarounds.** Two problems of QNN EP
  <!-- value:qnn_ep -->2.8.0<!-- /value --> are worked around in the engine: a process that held QNN sessions could hang in static teardown
  (the runtime is released before `main` returns), and the EP's
  model-compatibility query crashes once any QNN session has existed in the
  process (it is queried once, before the first session;
  [architecture.md](architecture.md#the-qnn-execution-provider-and-the-npu-device)).
- **CPU INT8 is slower than CPU FP32 for the autoencoder** at every batch
  size; the cause was not investigated.
- **Accuracy uses one dataset per task** (ImageNetV2 matched-frequency, one
  NAB series), calibrated on Imagenette; the autoencoder result is about one
  series with four labelled anomalies.

## Reproducing

The published dataset was produced from two suite configurations with the
engine at the commits recorded in each result:

```powershell
# both need the models, an idle machine on AC power in Best performance mode
.\build\arm64-release\bin\Release\edgebench.exe suite benchmarks\configs\full.json
.\build\arm64-release\bin\Release\edgebench.exe suite benchmarks\configs\full_topup.json

# merge: exactly three publishable attempts per configuration, with provenance
.\.venv\Scripts\python.exe scripts\publish_suites.py benchmarks\results\local\suites\<full> benchmarks\results\local\suites\<top-up>
.\.venv\Scripts\python.exe scripts\check_matrix.py benchmarks\results\published\latency

# site data and this page (both run anywhere, no NPU needed)
.\.venv\Scripts\python.exe scripts\build_site_data.py
.\.venv\Scripts\python.exe scripts\build_results_tables.py
.\.venv\Scripts\python.exe scripts\build_results_tables.py --check
```

`benchmarks/results/published/latency/provenance.json` lists, for every
configuration, the three attempts that were published: suite, run ID,
repetition, attempt, original path and the SHA-256 of every file. Setup,
data and model preparation: [setup.md](setup.md); the suite command:
[suite.md](suite.md); publishing and the site data:
[site-data.md](site-data.md); accuracy runs: [accuracy.md](accuracy.md).
