# benchmarks/configs

Suite configurations for `edgebench suite` (docs/suite.md): which models and
configurations run (an explicit list or a matrix), their run parameters,
repetitions, rotation, cooldowns and the pre-flight gate. Each file is
validated against `schemas/suite-config.v1.0.0.schema.json`
(`scripts/validate_suite.py`) and by the engine (`edgebench suite FILE --dry-run`).

| File | Purpose |
|---|---|
| `smoke.json` | A quick end-to-end check: the autoencoder on the CPU (FP32, INT8) and the NPU (INT8), batch 1, two repetitions, short runs. Not a benchmark |
| `autoencoder_npu_int8_b1.json` | The autoencoder, INT8 on the NPU, batch 1, three repetitions with the matrix's run parameters (cached EP context, init breakdown, profiled pass) |
| `full.json` | The full experiment (about 4 to 5 hours with the gate): every model on CPU FP32, CPU INT8, NPU INT8 and NPU FP16 at batch 1, 4 and 8 (image models from their normalization-folded files), NPU INT8 b8 with graph finalization mode 1, the external-normalization INT8 files at batch 1 on both providers, and an initialization set at batch 1 (NPU: cold, context build and cached per trial; CPU: cold). Three repetitions, full gate |
