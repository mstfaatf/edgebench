/** Wording shared by pages: labels for the data's identifiers (text, not measurements). */

import type { Cell, ComparisonName, Model, NpuStart, SpeedupName, Task } from "@/lib/data";
import type { GlossaryId } from "@/lib/glossary";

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

/** Paired accuracy comparisons: what each one compares. */
export const COMPARISON_LABELS: Record<ComparisonName, string> = {
  npu_int8_vs_cpu_int8: "NPU INT8 vs CPU INT8 (same file)",
  cpu_int8_vs_cpu_fp32: "CPU INT8 vs CPU FP32 (quantization)",
  npu_fp16_vs_cpu_fp32: "NPU FP16 vs CPU FP32 (same file)",
  int8_folded_vs_external: "INT8 folded vs external normalization (CPU)",
};

export const NORMALIZATION_LABELS: Record<"folded" | "external", string> = {
  folded: "folded normalization",
  external: "external normalization",
};

/** How the autoencoder's anomaly threshold was chosen (the data's threshold_rule). */
export const THRESHOLD_RULES: Record<string, string> = {
  max_validation_score: "the highest reconstruction error of any window in the anomaly-free validation split",
};

/** The glossary entry of each model and task. */
export const MODEL_TERMS: Record<Model, GlossaryId> = {
  mobilenetv2: "mobilenetv2",
  resnet18: "resnet-18",
  efficientnet_lite0: "efficientnet-lite0",
  conv1d_autoencoder: "conv1d-autoencoder",
};

export const TASK_TERMS: Record<Task, GlossaryId> = {
  image_classification: "image-classification",
  anomaly_detection: "anomaly-detection",
};
