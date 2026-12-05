/** Wording shared by pages: labels for the data's identifiers (text, not measurements). */

import type { Cell, NpuStart, SpeedupName, Task } from "@/lib/data";

export const TASK_LABELS: Record<Task, string> = {
  image_classification: "Image classifier",
  anomaly_detection: "Autoencoder for time-series anomaly detection",
};

/** What each configuration runs. NPU FP16 is an FP32 model computed in FP16: never FP32 compute. */
export const CELL_DETAILS: Record<Cell, string> = {
  cpu_fp32: "FP32 model on the CPU",
  cpu_int8: "INT8 model on the CPU",
  npu_int8: "INT8 model on the NPU",
  npu_fp16: "FP32 model, computed in FP16 on the NPU",
};

export const SPEEDUP_LABELS: Record<SpeedupName, string> = {
  npu_int8_vs_cpu_fp32: "NPU INT8 vs CPU FP32",
  npu_int8_vs_cpu_int8: "NPU INT8 vs CPU INT8",
  npu_fp16_vs_cpu_fp32: "NPU FP16 vs CPU FP32",
};

export const NPU_START_LABELS: Record<NpuStart, string> = {
  cold: "NPU session compiled from the model (cold)",
  cached: "NPU session loaded from a cached EP context",
};
