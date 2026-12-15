# Measurement methodology

How EdgeBench measures inference latency, and what its numbers do and do not
mean. The evidence behind each choice is in the
[feasibility note](feasibility.md); the exact field definitions are in the
[results schema](results-schema.md), and the command behaviour in
[cli.md](cli.md#what-run-measures).

## What is timed

**Model execution only.** Each measured iteration times one inference call
(`Session::Run`, or the IoBinding run) with `std::chrono::steady_clock`, and
nothing else. Image decoding, resizing and normalization are not part of a run:
inputs are generated once per session from a seeded generator (or a constant)
before the first iteration. Every result records this as
`timing.scope = "model_execution"` together with a description of the input.
Preprocessing cost is deliberately excluded because it depends on the
application, not on the execution provider; for MobileNetV2, normalizing one
image in NumPy took 0.027 ms ([feasibility, section 7.2](feasibility.md#72-ai-hub-comparison)).

Where normalization happens is part of the model, so every result records it
as `model.normalization`: `external` (done before the model, not timed),
`in_graph` (Sub/Div nodes inside the model, timed) or `folded` (merged into the
first convolution, so the model takes [0, 1] input and the timed run includes
whatever the fold adds). Only results with the same normalization placement
measure the same work ([models.md](models.md#normalization-folded-models)).

### Which model file each published result uses

| Model | CPU FP32 | CPU INT8 | NPU INT8 | NPU FP16 |
|---|---|---|---|---|
| MobileNetV2, ResNet-18, EfficientNet-Lite0 | `fp32_folded` | `int8_folded` | `int8_folded` | `fp32_folded` (FP16 compute) |
| Conv1D autoencoder | `fp32` | `int8` | `int8` | `fp32` (FP16 compute) |

The image models use their **normalization-folded** files in every cell: the
model takes [0, 1] pixels and does the normalization itself, so each number
covers the whole computation from pixels to logits, on the CPU and the NPU
alike, and all four cells of a model start from the same input. The folded files
have the same eval-full accuracy as the external ones on both providers
([accuracy.md](accuracy.md)). On the NPU the folded INT8 file is also faster
than the external one, although it does more work
([npu.md](npu.md#folded-and-external-int8-latency)); on the CPU the two are
within 2%. The external INT8 files are measured as well, at batch 1 on both
providers, as a secondary configuration. The autoencoder has one variant: its
normalization constants are statistics of one series, not a property of the
input format, so there is nothing to fold.

Latency is only half of a CPU vs NPU comparison: the two devices compute an
INT8 model with different kernels, so their outputs differ. The accuracy of
every variant on each device, and whether the NPU's accuracy on the same INT8
file matches the CPU's, is measured separately and needs no idle machine
([accuracy.md](accuracy.md)).

Session creation is measured separately (`timing.session_init`) and is never
mixed into the iteration latencies.

## Initialization and the EP context cache

On the NPU, creating a session means compiling the graph for the HTP (about
2 s for the models here) unless an EP context, the compiled graph the QNN EP
can write to disk, already exists; a session from a context takes about 0.3 s.
These are different costs and are reported separately, each from repeated
creations (`--init-breakdown`, one of each per trial, after the same idle
period as the trial):

- **cold** (`cold_ms`): a session created from the ONNX model with no context;
  what every session costs without a cache;
- **context build** (`context_build_ms`): a session that compiles the model and
  writes a context; a fresh build in every trial, not a rewrite of a shared one;
- **cached** (`cached_init_ms`): a session created from that context.

The steady-state latency comes from the trial's timed session in every case,
created as `--ep-cache` says: compiled from the model (`off`, the default) or
from the cache (`build`, `use`). A context depends on more than the model, so
the cache is keyed by everything it depends on: the model file's SHA256, the
ONNX Runtime and QNN EP versions, the QNN SDK version the backend reports at run
time, the HTP backend file version, every EP option, every session config
entry that changes compilation (strict mode, embed mode), the graph
optimization level, and the device's vendor and device id. A change to any of
them gives a new key, so a stale context is never loaded; entries of the same
model and configuration built by another runtime, backend or device are
deleted, and entries for other options coexist. Before a run uses a context, one session
from the context and one compiled from the model run the same input, and their
outputs must be bit-identical (`verified_equal_outputs`); a corrupt or
unloadable context fails the run rather than being rebuilt behind the user's
back. The rules and file layout are in
[cli.md](cli.md#ep-context-cache-and-initialization).

## Accelerator time

The timed latency is what an application waits for: the host-side work of
ONNX Runtime and the QNN EP, the RPC to the NPU and the NPU's own work. With
`--profile-accelerator` a result also records the **accelerator time**: the
QNN profile's "Accelerator (execute) time" per inference, the part of an
inference the HTP itself spends, from a separate session with QNN profiling
(`basic`) created after the timed trials (`timing.profiled_pass`).

It is not a latency and is never compared with one as if it were:

- it comes from another session than the timed ones (the same model or EP
  context, the same options plus profiling), so nothing measured in it is part
  of the trials, their statistics or the initialization times;
- profiling adds host-side work to every inference of that session (QNN
  basic profiling added about 12 ms of host time per inference in the
  feasibility work), so the profiled session's own wall time is not usable;
  the accelerator time is reported by the backend and is not affected;
- the difference between the median timed latency and the median accelerator
  time is the host and transfer share of an inference. If the accelerator time
  is the larger one, something is wrong with one of the two numbers, and the
  result gets an `accelerator_time_exceeds_latency` warning.

The profile also lists the profiled session's graph finalization (or, from an
EP context, the loading of the context binary). Those are a small part of
session creation: about 0.34 s of a 2.2 s cold MobileNetV2 INT8 session, and
30 to 60 ms of a 0.35 to 0.45 s cached one. Most of the roughly 2 s fixed cold
cost (backend and device setup) does not appear in the profile.

## Trial structure

A run is a number of **trials**. Every trial:

1. idles for the same period (`--cooldown-ms`, default 2 s) while sampling
   background CPU load; the first trial idles too (with `--cooldown-ms 0`, only
   the first trial idles, for `--load-sample-ms`);
2. creates a **fresh session**;
3. runs warm-up iterations (the first one is timed and reported separately as
   `first_inference_ms`, the rest are untimed);
4. runs the measured iterations, each timed on its own;
5. checks the outputs (finite, same top-1 as trial 1) and releases the session.

Fresh sessions make each trial independent of the previous one's caches and
allocations. The equal idle before every trial matters because session creation
and the first iterations are much slower after the CPU has dropped to a low
power state; without it the first trial was systematically faster than the
rest ([cli.md](cli.md#what-run-measures)). Trials are ordered by a scheduler
that, for several configurations, **rotates the order** every round, so that no
configuration always runs first or last
([architecture.md](architecture.md#trial-loop-and-scheduling)). `edgebench run`
benchmarks one configuration; `edgebench suite` runs several configurations,
each in its own process and in a rotated order ([suite.md](suite.md)).

Node placement (which execution provider runs each node) is recorded after the
last trial in a separate session with verbose logging, so it can never warm up
or slow down a timed session.

## Configuration that is always explicit

- **CPU thread count.** Every CPU run sets the intra-op thread count (default 4)
  and records it. ONNX Runtime's own default (one thread per core) made
  single-image latency bimodal under light background load on the reference
  machine ([feasibility, section 7.1](feasibility.md#71-npu-and-cpu-from-python)).
- **Run binding.** The default is IoBinding with input and output buffers
  allocated once (`config.run_binding = "iobinding_preallocated"`), so the timed
  call does not include per-call tensor allocation. Plain `Session::Run` is
  available with `--binding run`. Both give bit-identical outputs; in C++ on
  the NPU, IoBinding had the lower host overhead per inference (43 against
  52 µs, [feasibility, section 7.3](feasibility.md#73-host-overhead-breakdown)).
- **Graph optimization level, input kind and seed, warm-up and iteration
  counts** are recorded in `config`.

## Statistics

Per trial and pooled over all trials (`aggregate`):

- **Percentiles** use the nearest-rank method (p = rank ⌈p·n/100⌉ of the
  sorted values), so every reported percentile is an observed latency. p95 is
  reported only with at least 20 samples, p99 with at least 100.
- **Standard deviation** is the sample standard deviation (n − 1), reported with
  at least 2 samples.
- **Throughput** is 1000 / mean (sequential, one inference at a time).
- **Trial spread** is judged on the per-trial medians (`aggregate.trial_spread`):
  a coefficient of variation above 10%, or a slowest trial median more than
  1.25× the fastest, means the trials disagree and the run should not be
  summarized by one number (`trial_spread_high` warning). Single slow iterations
  move a trial's mean, not its median; they are visible in each trial's max and
  p99, and the spread of the trial means (`aggregate.trial_variation`) is kept as
  data.

The raw per-iteration latencies are written to a CSV file next to the result,
linked by SHA-256, so any other statistic can be recomputed.

## Spikes

Some measured iterations are far slower than the rest of their trial: an
interrupt, a context switch or a page fault lands inside the timed call. They
are part of what the machine does, so **no sample is ever removed**: medians,
percentiles, means and throughput keep every iteration. The spike check only
reports how much they matter (`timing.trials[].spikes`,
`timing.aggregate.spikes`):

- A **spike** is an iteration slower than 2× its trial's median *and* at least
  0.25 ms slower than it. The absolute floor keeps sub-millisecond jitter of
  very fast models from counting: on the local CPU/NPU matrix, no autoencoder
  trial (medians 0.04 to 0.25 ms) had an iteration more than 0.15 ms above its
  median, while every isolated outlier of the image models was at least 1.3 ms
  (up to 37 ms) above it.
- Recorded per trial and pooled (each iteration judged against its own
  trial's median): the count, the rate, the slowest iteration over the median,
  the mean with and without the spikes, and how much the spikes move the mean.
- `latency_spikes_high` is a warning when the spikes move the pooled mean by
  more than 5 % or exceed 2 % of the iterations (more than two in a
  100-iteration trial). On the local matrix, trials with real outliers had 1 to
  7 % of them.

The median is the number to compare; the spike statistics say when the mean
(and so throughput) tells a different story, and why.

Process scheduling is left at the Windows defaults (normal priority, no
affinity, the default timer resolution). A comparison on the autoencoder (CPU
FP32 and NPU INT8, batch 1) of high priority, pinning to one CPU cluster and a
1 ms timer resolution is in [suite.md](suite.md#process-scheduling).

## System state

CPU latency on the reference machine moved by about 2× between runs on the same
day with identical settings
([feasibility, section 7.1](feasibility.md#71-npu-and-cpu-from-python)). A
result is only interpretable together with the state the machine was in, so
every run records:

- power source, Windows power mode, power plan, battery charge and battery
  saver, at the start and at the end (a change produces a
  `power_state_changed` warning);
- background CPU load before the first trial, between trials (the idle before
  each trial) and during each trial's measured iterations; more than 10% in any
  sample of at least 0.5 s produces a `background_cpu_load_high` warning that
  says when and names the top other processes (shorter samples cannot resolve
  10%: the counters advance in 15.6 ms clock ticks);
- the operating system, CPU, device, ONNX Runtime version and the full path of
  every ONNX Runtime and QNN library that was loaded (a library from outside
  the bundle directory stops the run).

During a trial, the benchmark's own threads keep the CPU busy, so the
system-wide utilization (`GetSystemTimes`) alone would mostly measure the
benchmark itself. EdgeBench therefore subtracts its own process's CPU time over
the same window (`GetProcessTimes`, all threads) from the system's busy time
and divides the remainder by the system's total time, which is the window times
the number of logical processors. What is left is the load from other
processes. The idle samples are computed the same way, so a session that is
still being torn down never counts as background load. The result's
`system.load` records the pre-run sample; the during-trial values are reported
in the summary and in warnings. Every sample above 10% is recorded with the
top other processes by share, to find the source of the load.

**Memory** is the process's own working set and private bytes (peak values,
and the working-set change across session creation). Memory used by drivers or
on an accelerator is not included.

## Burst vs sustained latency

The trial loop above measures **burst latency**: `warmup + iterations`
inferences back to back, right after the idle cooldown that every trial gets.
That is a different question from how latency holds up under continuous load,
and conflating the two would make published numbers depend on how hot the
device happened to be. `edgebench suite` (docs/suite.md) keeps them separate:

- The pre-flight gate's **thermal baseline** measures a short, fixed probe
  workload right after the idle sample, before anything heats the machine, and
  the gate then **waits for recovery** to that baseline (after the
  sustained-load legs, if they ran) before the first timed run starts. So
  every published burst-latency run starts from a machine confirmed to be at
  (or recovered to) that baseline — this is what "the gate guarantees" means
  for thermal state.
- The gate's `sustained_load` check runs fixed-duration legs (default:
  ResNet-18 FP32 on the CPU for 3 minutes, then ResNet-18 INT8 on the NPU for
  2 minutes) and reports how their windowed p50 latency drifts from the first
  window to the last. This drift is **recorded, never gated**: it is a fact
  about the device under sustained load (useful on its own), not a defect in
  the burst-latency run that follows it. A machine can show real throttling on
  the CPU leg and still be perfectly fine for the NPU leg, or vice versa; failing
  the whole suite on either would conflate the two questions again.
- During the suite, the same probe workload runs again at run boundaries
  (never inside a run) to make sure the machine is still at the baseline. A run
  that started while a probe was out of tolerance and had not recovered is
  marked **`thermally_unverified`** in the suite manifest: its burst-latency
  number cannot be trusted to have come from a cool, recovered machine, so it
  is not publishable (`suite.publishable: false` in its result) and is
  retried like a run flagged for background load or trial spread, but only
  once a probe shows the machine has recovered; if it never does, the run keeps
  its attempt, stays unverified, and the suite summary says so.
- **"Recovered" is one-sided**: a probe passes when it is no more than the
  tolerance (default 3 %) *slower* than the baseline, however much faster it
  is. Heat only makes the machine slower, so a faster probe is no evidence of
  a hot machine, whatever made it faster. Faster probes beyond the tolerance
  are recorded and reported, not failed.
- **What was observed**: the first CPU probe of a session is consistently
  slower than the later ones. In the overnight full suite the baseline probe
  measured 13.31 ms and later probes 12.5-13.1 ms (1.7-6.3 % faster, settling
  around 5-6 %). The top-up suite was started on a machine left idle and cool
  for 15 minutes with the lid open; its baseline measured 13.32 ms, nearly the
  same, and its last probe again ran 5.2 % faster (12.63 ms). So the slow first
  probe is not explained by a warm machine. Its cause is unconfirmed;
  candidates are power-management ramp-up after an idle period and the firmware
  speed limit Windows logged on six CPU cores before the overnight run. Under a
  two-sided tolerance this marked the last 54 runs of the overnight suite
  thermally unverified, although their latencies were indistinguishable from
  the verified repetitions of the same configurations (mean absolute
  difference 1.4 % on the CPU and 0.4 % on the NPU, against 1.0 % and 0.3 %
  between verified repetitions); the one-sided rule does not depend on the
  cause.

## What EdgeBench does not claim

- **No power or energy measurements.** Power mode and source are recorded as
  context only.
- **No NPU utilization.** NPU execution is verified by node placement (every
  node on the requested execution provider), not by hardware counters.
- **No preprocessing or end-to-end application latency.**
- **No sustained-load guarantee on published numbers.** Published latency is
  burst latency from a cool, recovered machine (above); `edgebench suite`'s
  `sustained_load` check characterizes drift under continuous load
  separately, as information, not as a property of the published runs.
- **No cross-device generalization.** Results describe one machine in one
  recorded state. They are comparable between configurations measured in the
  same run, and with care between runs whose recorded state matches.

See [feasibility, section 11](feasibility.md#11-limitations) for the
limitations of the evidence itself.
