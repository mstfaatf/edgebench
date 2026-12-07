import Link from "next/link";

import { Term } from "@/components/Term";
import { cellColor } from "@/lib/colors";
import type { GlossaryId } from "@/lib/glossary";
import {
  batchGain,
  batchGainRange,
  batchRow,
  breakEven,
  breakEvenRange,
  evaluationSet,
  getAccuracy,
  getBatch,
  getHeadline,
  getInit,
  getMeta,
  getSustained,
  headlineModels,
  initRange,
  modelName,
  modelSpeedups,
  sustainedSummary,
  type Model,
} from "@/lib/data";

/** A glossary term, unless the page already defined it earlier (first use per page only). */
function T({ id, skip, children }: { id: GlossaryId; skip: GlossaryId[]; children: React.ReactNode }) {
  return skip.includes(id) ? <>{children}</> : <Term id={id}>{children}</Term>;
}

/** Links to a section of each model's page ("MobileNetV2, ResNet-18 and EfficientNet-Lite0"). */
function ModelLinks({ models, section }: { models: Model[]; section: string }) {
  const meta = getMeta();
  return (
    <>
      {models.map((model, i) => (
        <span key={model}>
          {i > 0 && (i === models.length - 1 ? " and " : ", ")}
          <Link href={`/models/${model}/#${section}`} className="text-accent hover:text-accent-hover hover:underline">
            {modelName(meta, model)}
          </Link>
        </span>
      ))}
    </>
  );
}

function Point({ title, children, evidence }: { title: string; children: React.ReactNode; evidence: React.ReactNode }) {
  return (
    <li className="flex flex-col gap-1">
      <p className="font-semibold">{title}</p>
      <p className="text-sm leading-relaxed">{children}</p>
      <p className="text-xs text-ink-secondary">Evidence: {evidence}</p>
    </li>
  );
}

function Card({ title, color, children }: { title: string; color: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-4 rounded-lg border border-hairline border-t-4 bg-surface p-5" style={{ borderTopColor: color }}>
      <h3 className="text-lg font-semibold tracking-tight">{title}</h3>
      <ul className="flex flex-col gap-4">{children}</ul>
    </div>
  );
}

/**
 * "CPU or NPU? When each one wins": the site's verdict, shared by the home page and the
 * Start here page. Every number is a display string from the data.
 */
export function Verdict({ skipTerms = [], step }: { skipTerms?: GlossaryId[]; step?: number }) {
  const meta = getMeta();
  const headline = getHeadline();
  const batch = getBatch();
  const init = getInit();
  const sustained = getSustained();
  const accuracyImages = evaluationSet(getAccuracy(), "classification");

  const vsFp32 = headline.speedup_ranges.find((r) => r.speedup === "npu_int8_vs_cpu_fp32");
  const vsInt8 = headline.speedup_ranges.find((r) => r.speedup === "npu_int8_vs_cpu_int8");
  const imageModels = vsFp32?.models ?? [];
  const small = headlineModels(headline).filter((m) => !imageModels.includes(m));

  const cpuDrift = sustainedSummary(sustained, "cpu");
  const npuDrift = sustainedSummary(sustained, "npu");
  const sustainedModels = [
    ...new Set(
      sustained.rows.map((r) => meta.models.find((m) => r.label.startsWith(`${m.model}_`))?.display_name ?? r.label),
    ),
  ];

  const npuGain = batchGainRange(batch, "npu_int8");
  const cpuGain = batchGainRange(batch, "cpu_fp32");

  const npuCold = initRange(init, "npu_int8", "cold");
  const npuCached = initRange(init, "npu_int8", "cached");
  const cpuCold = initRange(init, "cpu_fp32", "cold");
  const coldBreakEven = breakEvenRange(init, "cold", "cpu_fp32");
  const cachedBreakEven = breakEvenRange(init, "cached", "cpu_fp32");

  return (
    <section aria-labelledby="verdict-heading" className="flex flex-col gap-4">
      <h2 id="verdict-heading" className="flex items-baseline gap-3 text-xl font-semibold tracking-tight">
        {step !== undefined && (
          <span aria-hidden="true" className="font-mono text-base text-ink-secondary">
            {step}
          </span>
        )}
        CPU or NPU? When each one wins
      </h2>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <Card title="The NPU wins when…" color={cellColor("npu_int8")}>
          {vsFp32 && (
            <Point
              title="The model is image-model sized"
              evidence={<ModelLinks models={imageModels} section="latency" />}
            >
              For the {imageModels.length} image models, the NPU running INT8 is {vsFp32.display} faster per call than
              the CPU running FP32, and {vsInt8?.display} faster than the CPU running the same INT8 model.
            </Point>
          )}
          {cpuDrift && npuDrift && (
            <Point
              title="The work is sustained"
              evidence={
                <Link href="/sustained/" className="text-accent hover:text-accent-hover hover:underline">
                  Sustained Load
                </Link>
              }
            >
              Run continuously for minutes (<T skip={skipTerms} id="sustained-load">sustained load</T>, {sustainedModels.join(", ")}
              ), the NPU’s latency changed by only {npuDrift.display.drift_ratio}, while the CPU’s rose by{" "}
              {cpuDrift.display.drift_ratio}, most likely because the laptop warmed up and slowed its cores (
              <T skip={skipTerms} id="throttling">throttling</T>).
            </Point>
          )}
          {npuGain && (
            <Point
              title="You can batch inputs"
              evidence={<ModelLinks models={[...npuGain.models, ...small]} section="batch" />}
            >
              Processing {npuGain.to_batch} inputs per call instead of 1 raises NPU INT8{" "}
              <T skip={skipTerms} id="throughput">throughput</T> by {npuGain.display.throughput_ratio} for the image models (CPU
              FP32: {cpuGain?.display.throughput_ratio})
              {small.map((model) => {
                const gain = batchGain(batch, model, "npu_int8");
                const npu = gain && batchRow(batch, model, "npu_int8", gain.to_batch);
                const cpu = gain && batchRow(batch, model, "cpu_fp32", gain.to_batch);
                if (!gain || !npu || !cpu) return null;
                return (
                  <span key={model}>
                    {" "}
                    and by {gain.display.throughput_ratio} for the {modelName(meta, model)}, which then outpaces CPU FP32
                    ({npu.display.throughput_samples_per_s} against {cpu.display.throughput_samples_per_s} samples per
                    second)
                  </span>
                );
              })}
              . At batch {npuGain.to_batch}, the NPU’s outputs for the image models are not bit-for-bit the same as at
              batch 1 (see <T skip={skipTerms} id="batch-equivalence">batch equivalence</T>), but they are just as
              accurate:{" "}
              {batch.accuracy_summary.significant_count === 0 ? (
                <>
                  on{" "}
                  {accuracyImages ? (
                    <>
                      {accuracyImages.display} of <T skip={skipTerms} id="imagenetv2">{accuracyImages.name}</T>
                    </>
                  ) : (
                    "the test images"
                  )}
                  , <T skip={skipTerms} id="top-1">top-1 accuracy</T> at batch {batch.accuracy_summary.batch} differs by only{" "}
                  {batch.accuracy_summary.display.top1_delta.replace(/ points$/, "")}{" "}
                  <T skip={skipTerms} id="percentage-point">points</T> from batch {batch.accuracy_summary.against_batch}{" "}
                  (which computes exactly the batch-1 outputs), and none of the differences is{" "}
                  <T skip={skipTerms} id="statistical-significance">statistically significant</T>
                </>
              ) : (
                <>
                  top-1 accuracy at batch {batch.accuracy_summary.batch} differs from batch{" "}
                  {batch.accuracy_summary.against_batch} by {batch.accuracy_summary.display.top1_delta}
                </>
              )}{" "}
              (
              <Link href="/accuracy/" className="text-accent hover:text-accent-hover hover:underline">
                Accuracy vs Speed
              </Link>
              ).
            </Point>
          )}
        </Card>

        <Card title="The CPU wins when…" color={cellColor("cpu_fp32")}>
          {small.map((model) => (
            <Point
              key={model}
              title="The model is tiny"
              evidence={<ModelLinks models={[model]} section="latency" />}
            >
              The {modelName(meta, model)} runs at only{" "}
              {modelSpeedups(headline, model)?.display.npu_int8_vs_cpu_fp32} the CPU’s speed on the NPU at batch 1 (NPU INT8 against CPU
              FP32). Each
              NPU call has a roughly fixed cost on the CPU side and in the hand-over to the NPU (the{" "}
              <T skip={skipTerms} id="per-call-overhead">per-call overhead</T>); for a model this small, that cost is larger than
              the computation it saves.
            </Point>
          ))}
          {npuCold && cpuCold && (
            <Point
              title="The program is short-lived"
              evidence={<ModelLinks models={[...imageModels, ...small]} section="initialization" />}
            >
              Starting an NPU <T skip={skipTerms} id="session">session</T> takes {npuCold.display} when the model is compiled on the spot (
              <T skip={skipTerms} id="cold-init">cold</T>) and {npuCached?.display} from a{" "}
              <T skip={skipTerms} id="cached-init">cached</T> compiled copy, against {cpuCold.display} for the CPU (image models).
              {coldBreakEven && cachedBreakEven && (
                <>
                  {" "}
                  Counting startup time, NPU INT8 only gets ahead of CPU FP32 after {coldBreakEven.display} calls
                  from a cold start or {cachedBreakEven.display} from a cached one (the{" "}
                  <T skip={skipTerms} id="break-even">break-even</T> point)
                </>
              )}
              {small.map((model) => {
                const calls = breakEven(init, model, "cached", "cpu_fp32");
                if (!calls) return null;
                return (
                  <span key={model}>
                    ; the {modelName(meta, model)}{" "}
                    {calls.calls === null ? "never gets ahead" : `gets ahead after ${calls.display} calls`}
                  </span>
                );
              })}
              .
            </Point>
          )}
        </Card>
      </div>
      <p className="leading-relaxed">
        <span className="font-semibold">Rule of thumb:</span> load an image-sized model once and run it many times →
        NPU. A one-off call, a program that exits after a few calls, or a tiny model → CPU.
      </p>
      <p className="text-xs text-ink-secondary">
        These results come from one laptop, a {meta.display.summary}. Other devices, drivers and models may
        behave differently.
      </p>
    </section>
  );
}
