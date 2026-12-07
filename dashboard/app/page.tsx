import type { Metadata } from "next";
import Link from "next/link";

import { LatencyChart, type ChartGroup, type ChartSeries } from "@/components/LatencyChart";
import { PlainEnglish } from "@/components/PlainEnglish";
import { Term } from "@/components/Term";
import { Verdict } from "@/components/Verdict";
import {
  CELLS,
  SPEEDUPS,
  cellName,
  exact,
  getHeadline,
  getMeta,
  headlineModels,
  headlineRow,
  modelName,
  modelSpeedups,
  type HeadlineData,
  type MetaData,
  type Model,
} from "@/lib/data";
import { MODEL_TERMS, SPEEDUP_LABELS } from "@/lib/labels";
import { RangeNote } from "@/components/RangeNote";

export const metadata: Metadata = {
  alternates: { canonical: "/" },
};

function StatisticLabel({ meta }: { meta: MetaData }) {
  const s = meta.sets.latency;
  return (
    <>
      p50 latency at batch 1, in ms: the median of {meta.repetitions} <Term id="repetition">repetitions</Term>, each{" "}
      {s.trials} <Term id="trial">trials</Term> × {s.iterations} <Term id="iteration">iterations</Term> ({s.warmup}{" "}
      <Term id="warm-up">warm-up</Term>), {s.threads} <Term id="cpu-threads">CPU threads</Term>.{" "}
      <Term id="latency">Latency</Term> is {meta.latency_scope}.
    </>
  );
}

function Summary({ headline, meta }: { headline: HeadlineData; meta: MetaData }) {
  const image = headline.speedup_ranges.find((r) => r.speedup === "npu_int8_vs_cpu_fp32");
  const others = headlineModels(headline).filter((m) => !image?.models.includes(m));
  return (
    <PlainEnglish>
      This site measures how fast a laptop does machine-learning <Term id="inference">inference</Term>, running trained{" "}
      <Term id="model">models</Term>, on its <Term id="cpu">CPU</Term> and on its <Term id="npu">NPU</Term>, a separate processor built for neural-network
      arithmetic.{" "}
      {image && (
        <>
          For the {image.models.length} image models, the NPU running a compact <Term id="int8">INT8</Term> version
          of the model is {image.display} faster than the CPU running the original <Term id="fp32">FP32</Term> model.{" "}
        </>
      )}
      {others.map((model) => (
        <span key={model}>
          The <Term id={MODEL_TERMS[model]}>{modelName(meta, model)}</Term> is the exception: on the NPU it runs at{" "}
          {modelSpeedups(headline, model)?.display.npu_int8_vs_cpu_fp32} the CPU’s speed, because a fixed{" "}
          <Term id="per-call-overhead">cost per call</Term> outweighs its tiny amount of work.{" "}
        </span>
      ))}
    </PlainEnglish>
  );
}

function SpeedupTiles({ headline, meta }: { headline: HeadlineData; meta: MetaData }) {
  const imageRanges = headline.speedup_ranges.filter((r) => r.group === "image_classification");
  const others = headlineModels(headline).filter((m) => !imageRanges.some((r) => r.models.includes(m)));
  const groupModels = imageRanges[0]?.models.map((m) => modelName(meta, m)).join(", ") ?? "";
  return (
    <section aria-labelledby="tiles-heading" className="flex flex-col gap-3">
      <h2 id="tiles-heading" className="text-sm font-medium text-ink-secondary">
        <Term id="speedup">Speedup</Term> at <Term id="batch-size">batch 1</Term> (CPU <Term id="p50">p50</Term> ÷
        NPU p50), image classification models: {groupModels}
      </h2>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {imageRanges.map((r) => (
          <div key={r.speedup} className="rounded-lg border border-hairline bg-surface p-4">
            <p className="text-sm text-ink-secondary">{SPEEDUP_LABELS[r.speedup]}</p>
            <p className="mt-1 text-3xl font-semibold tracking-tight" title={`${r.min} to ${r.max}`}>
              {r.display}
            </p>
            <p className="mt-1 text-xs text-ink-secondary">faster, across the {r.models.length} image models</p>
          </div>
        ))}
        {others.map((model) => {
          const s = modelSpeedups(headline, model);
          const value = s?.npu_int8_vs_cpu_fp32 ?? null;
          return (
            <div key={model} className="rounded-lg border border-hairline bg-surface p-4">
              <p className="text-sm text-ink-secondary">{modelName(meta, model)}: NPU INT8 vs CPU FP32</p>
              <p className="mt-1 text-3xl font-semibold tracking-tight" title={exact(value)}>
                {s?.display.npu_int8_vs_cpu_fp32 ?? "n/a"}
              </p>
              <p className="mt-1 text-xs text-ink-secondary">below 1×: the NPU is slower for this tiny model</p>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function LatencyTable({ headline, meta }: { headline: HeadlineData; meta: MetaData }) {
  const models = headlineModels(headline);
  return (
    <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
      <table className="tabular w-full min-w-[56rem] border-collapse text-sm">
        <caption className="sr-only">
          p50 latency at batch 1 in milliseconds per model and configuration, and the NPU speedups
        </caption>
        <thead>
          <tr className="border-b border-hairline text-left text-ink-secondary">
            <th scope="col" className="px-3 py-2 font-medium">
              Model
            </th>
            {CELLS.map((cell) => (
              <th key={cell} scope="col" className="px-3 py-2 text-right font-medium">
                {cell === "npu_fp16" ? <Term id="npu-fp16">{cellName(meta, cell)}</Term> : cellName(meta, cell)}
                <span className="block text-xs font-normal">p50, ms</span>
              </th>
            ))}
            {SPEEDUPS.map((name) => (
              <th key={name} scope="col" className="border-l border-hairline px-3 py-2 text-right font-medium">
                {SPEEDUP_LABELS[name]}
                <span className="block text-xs font-normal">speedup</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {models.map((model: Model) => {
            const speedups = modelSpeedups(headline, model);
            return (
              <tr key={model} className="border-b border-hairline last:border-b-0">
                <th scope="row" className="px-3 py-2 text-left font-medium">
                  <Link href={`/models/${model}/`} className="text-accent hover:text-accent-hover hover:underline">
                    {modelName(meta, model)}
                  </Link>
                </th>
                {CELLS.map((cell) => {
                  const p50 = headlineRow(headline, model, cell)?.p50_ms;
                  return (
                    <td key={cell} className="px-3 py-2 text-right">
                      {exact(p50?.median ?? null)}
                      {p50 && (
                        <RangeNote>
                          {exact(p50.min)}–{exact(p50.max)}
                        </RangeNote>
                      )}
                    </td>
                  );
                })}
                {SPEEDUPS.map((name) => (
                  <td
                    key={name}
                    className="border-l border-hairline px-3 py-2 text-right"
                    title={exact(speedups?.[name] ?? null)}
                  >
                    {speedups?.display[name] ?? "n/a"}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Takeaways({ headline, meta }: { headline: HeadlineData; meta: MetaData }) {
  const ranges = Object.fromEntries(headline.speedup_ranges.map((r) => [r.speedup, r]));
  const image = ranges.npu_int8_vs_cpu_fp32;
  const others = headlineModels(headline).filter((m) => !image?.models.includes(m));
  return (
    <ul className="flex list-disc flex-col gap-2 pl-5 leading-relaxed">
      {image && (
        <li>
          For the image classification models, NPU INT8 is {image.display} faster than CPU FP32 and{" "}
          {ranges.npu_int8_vs_cpu_int8?.display} faster than CPU INT8.
        </li>
      )}
      {others.map((model) => {
        const npu = headlineRow(headline, model, "npu_int8");
        const cpu = headlineRow(headline, model, "cpu_fp32");
        const s = modelSpeedups(headline, model);
        return (
          <li key={model}>
            The {modelName(meta, model)} gains nothing: it takes {exact(npu?.p50_ms.median ?? null)} ms on the NPU
            against {exact(cpu?.p50_ms.median ?? null)} ms on the CPU ({s?.display.npu_int8_vs_cpu_fp32}). The model
            is so small that the fixed cost of each call dominates: the NPU itself computes for{" "}
            {exact(npu?.accelerator_ms.median ?? null)} ms of it (its <Term id="accelerator-time">accelerator time</Term>).
          </li>
        );
      })}
      <li>
        NPU FP16 runs the FP32 model file with FP16 compute: the NPU has no FP32 arithmetic, so this is not an FP32
        result. {ranges.npu_fp16_vs_cpu_fp32 && <>For the image models it is{" "}
        {ranges.npu_fp16_vs_cpu_fp32.display} faster than CPU FP32.</>}
      </li>
      <li>
        All numbers come from one device and are the median of {meta.repetitions} repetitions; the range across
        repetitions is shown under each p50 value in the table.
      </li>
    </ul>
  );
}

export default function Home() {
  const headline = getHeadline();
  const meta = getMeta();
  const series: ChartSeries[] = CELLS.map((cell) => ({ cell, name: cellName(meta, cell) }));
  const groups: ChartGroup[] = headlineModels(headline).map((model) => {
    const group: ChartGroup = { label: modelName(meta, model) };
    for (const cell of CELLS) group[cell] = headlineRow(headline, model, cell)?.p50_ms.median ?? null;
    return group;
  });

  return (
    <div className="flex flex-col gap-10">
      <section className="flex max-w-3xl flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">CPU vs NPU inference on Windows on Snapdragon</h1>
        <Summary headline={headline} meta={meta} />
        <p>
          <Link
            href="/start/"
            className="inline-flex items-center gap-1 rounded-md border border-accent-fill px-3 py-1.5 text-sm font-semibold text-accent hover:bg-accent-fill hover:text-on-accent"
          >
            New here? Start here <span aria-hidden="true">→</span>
          </Link>
        </p>
        <p className="leading-relaxed text-ink-secondary">
          EdgeBench measures how fast machine-learning models run on the CPU and on the Qualcomm NPU of a{" "}
          <Term id="snapdragon">Snapdragon X</Term> laptop, using <Term id="onnx-runtime">ONNX Runtime</Term> with its
          CPU and <Term id="qnn">QNN</Term> <Term id="execution-provider">execution providers</Term>. Every
          configuration is benchmarked
          with the same method, the same model files and published raw data, so the CPU and NPU numbers can be
          compared directly.
        </p>
      </section>

      <SpeedupTiles headline={headline} meta={meta} />

      <Verdict skipTerms={["per-call-overhead"]} />

      <section aria-labelledby="table-heading" className="flex flex-col gap-3">
        <h2 id="table-heading" className="text-xl font-semibold tracking-tight">
          Latency per model and configuration
        </h2>
        <p className="text-sm text-ink-secondary">
          <StatisticLabel meta={meta} />
        </p>
        <LatencyTable headline={headline} meta={meta} />
        <p className="text-xs text-ink-secondary">
          Speedup = CPU p50 ÷ NPU p50 (above 1×: the NPU is faster). NPU FP16 computes the FP32 model in FP16.
        </p>
      </section>

      <section aria-labelledby="chart-heading" className="flex flex-col gap-3">
        <h2 id="chart-heading" className="text-xl font-semibold tracking-tight">
          The same latencies, per model
        </h2>
        <p className="text-sm text-ink-secondary">
          The axis uses a <Term id="log-scale">log scale</Term>, so that CPU and NPU latencies fit on one chart.
        </p>
        <LatencyChart
          groups={groups}
          series={series}
          yLabel="p50 latency, ms (log scale)"
          description="Grouped bar chart of p50 latency at batch 1 per model for CPU FP32, CPU INT8, NPU INT8 and NPU FP16, on a logarithmic axis. The values are in the table above."
        />
      </section>

      <section aria-labelledby="takeaways-heading" className="flex max-w-3xl flex-col gap-3">
        <h2 id="takeaways-heading" className="text-xl font-semibold tracking-tight">
          What the data shows
        </h2>
        <Takeaways headline={headline} meta={meta} />
      </section>
    </div>
  );
}
