import type { Metadata } from "next";
import Link from "next/link";

import { exact, getHeadline, getMeta, modelSpeedups, shapeText } from "@/lib/data";
import { TASK_LABELS } from "@/lib/labels";

export const metadata: Metadata = {
  title: "Models",
  description:
    "The models EdgeBench measures on the CPU and the Qualcomm NPU of a Snapdragon X laptop: three image " +
    "classifiers and a Conv1D autoencoder, with their NPU INT8 speedup over CPU FP32.",
};

export default function ModelsIndex() {
  const meta = getMeta();
  const headline = getHeadline();

  return (
    <div className="flex flex-col gap-8">
      <section className="flex max-w-3xl flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">Models</h1>
        <p className="leading-relaxed text-ink-secondary">
          Each model was measured in four configurations: FP32 and INT8 on the CPU, INT8 on the NPU, and the FP32
          model computed in FP16 on the NPU. Its page shows the latency of each configuration, the batch sizes,
          session startup and latency spikes.
        </p>
      </section>

      <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {meta.models.map((m) => {
          const speedup = modelSpeedups(headline, m.model);
          return (
            <li key={m.model}>
              <Link
                href={`/models/${m.model}/`}
                className="flex h-full flex-col gap-3 rounded-lg border border-hairline bg-surface p-5 transition-colors hover:border-accent"
              >
                <div>
                  <h2 className="text-lg font-semibold tracking-tight">{m.display_name}</h2>
                  <p className="text-sm text-ink-secondary">{TASK_LABELS[m.task]}</p>
                </div>
                <dl className="tabular grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
                  {m.inputs.map((t) => (
                    <div key={t.name} className="contents">
                      <dt className="text-ink-secondary">Input</dt>
                      <dd>
                        <span className="font-mono">{t.name}</span> {t.dtype}, {shapeText(t.shape)}
                      </dd>
                    </div>
                  ))}
                  <dt className="text-ink-secondary">NPU INT8 vs CPU FP32</dt>
                  <dd>
                    <span className="font-semibold" title={exact(speedup?.npu_int8_vs_cpu_fp32 ?? null)}>
                      {speedup?.display.npu_int8_vs_cpu_fp32 ?? "n/a"}
                    </span>{" "}
                    <span className="text-ink-secondary">at batch 1</span>
                  </dd>
                </dl>
                <span className="mt-auto text-sm font-medium text-accent">Explore {m.display_name} →</span>
              </Link>
            </li>
          );
        })}
      </ul>
      <p className="text-xs text-ink-secondary">
        Input shapes are at batch 1. Speedup = CPU FP32 p50 ÷ NPU INT8 p50 (above 1×: the NPU is faster).
      </p>
    </div>
  );
}
