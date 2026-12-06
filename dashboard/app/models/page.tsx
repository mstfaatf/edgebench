import type { Metadata } from "next";
import Link from "next/link";

import { PlainEnglish } from "@/components/PlainEnglish";
import { Term } from "@/components/Term";
import { exact, getHeadline, getMeta, modelSpeedups, shapeText } from "@/lib/data";
import { TASK_LABELS } from "@/lib/labels";

export const metadata: Metadata = {
  alternates: { canonical: "/models/" },
  title: "Models",
  description:
    "The models EdgeBench measures on the CPU and the Qualcomm NPU of a Snapdragon X laptop: three image " +
    "classifiers and a Conv1D autoencoder, with their NPU INT8 speedup over CPU FP32.",
};

export default function ModelsIndex() {
  const meta = getMeta();
  const headline = getHeadline();
  const images = meta.models.filter((m) => m.task === "image_classification").length;
  const detectors = meta.models.filter((m) => m.task === "anomaly_detection").length;

  return (
    <div className="flex flex-col gap-8">
      <section className="flex max-w-3xl flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">Models</h1>
        <PlainEnglish>
          EdgeBench measures {meta.models.length} <Term id="model">models</Term>: {images}{" "}
          <Term id="image-classification">image classifiers</Term>, which name what a photo shows
          {detectors > 0 && (
            <>
              , and {detectors === 1 ? "a small autoencoder" : `${detectors} autoencoders`}, which{" "}
              <Term id="anomaly-detection">{detectors === 1 ? "spots" : "spot"} unusual readings</Term> in a sensor series
            </>
          )}
          . Each model has its own page showing how fast it runs on the CPU and on the NPU, and when the NPU is worth
          using.
        </PlainEnglish>
        <p className="leading-relaxed text-ink-secondary">
          Each model was measured in four configurations: <Term id="fp32">FP32</Term> and{" "}
          <Term id="int8">INT8</Term> on the <Term id="cpu">CPU</Term>, INT8 on the <Term id="npu">NPU</Term>, and
          the FP32 model computed in FP16 on the NPU (<Term id="npu-fp16">NPU FP16</Term>). Its page shows the latency
          of each configuration, the <Term id="batch-size">batch sizes</Term>,{" "}
          <Term id="session">session</Term> startup and <Term id="latency-spike">latency spikes</Term>.
        </p>
      </section>

      <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {meta.models.map((m) => {
          const speedup = modelSpeedups(headline, m.model);
          return (
            <li key={m.model}>
              <Link
                href={`/models/${m.model}/`}
                className="flex h-full flex-col gap-3 rounded-lg border border-hairline bg-surface p-5 transition-colors hover:border-accent-fill"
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
        Input <Term id="tensor">tensor</Term> shapes are at batch 1. <Term id="speedup">Speedup</Term> = CPU FP32{" "}
        <Term id="p50">p50</Term> ÷ NPU INT8 p50 (above 1×: the NPU is faster).
      </p>
    </div>
  );
}
