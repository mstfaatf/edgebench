import type { Metadata } from "next";
import Link from "next/link";

import { PairedBarChart, PairedLegend, type PairedGroup } from "@/components/PairedBarChart";
import { PageSection as Section } from "@/components/PageSection";
import { PlainEnglish } from "@/components/PlainEnglish";
import { Term } from "@/components/Term";
import { cellColor } from "@/lib/colors";
import {
  cellName,
  evaluationSet,
  exact,
  getAccuracy,
  getBatch,
  getFinalization,
  getMeta,
  getVariants,
  modelName,
  variantAccuracySummary,
  variantRow,
  variantSummary,
  type Cell,
  type MetaData,
  type Model,
  type Spread,
  type VariantSide,
} from "@/lib/data";
import { docUrl } from "@/lib/site";
import { RangeNote } from "@/components/RangeNote";

export function generateMetadata(): Metadata {
  const meta = getMeta();
  return {
    alternates: { canonical: "/variants/" },
    title: "Graph variants",
    description:
      `Two ways to build the same model on a ${meta.display.processor}: input normalization folded into the first ` +
      `convolution or done outside the model, and the NPU’s graph finalization mode at batch 8. Latency, accelerator ` +
      `time and accuracy for three image classifiers.`,
  };
}

const TABLE = "tabular w-full border-collapse text-sm";
const TH = "px-3 py-2 font-medium";
const TD = "px-3 py-2";
const LATENCY_CELLS: Cell[] = ["cpu_int8", "npu_int8"];

function Swatch({ cell }: { cell: Cell }) {
  return (
    <span
      aria-hidden="true"
      className="mr-1.5 inline-block size-2.5 shrink-0 rounded-sm align-middle"
      style={{ background: cellColor(cell) }}
    />
  );
}

function ModelLink({ model, meta }: { model: Model; meta: MetaData }) {
  return (
    <Link href={`/models/${model}/`} className="text-accent hover:text-accent-hover hover:underline">
      {modelName(meta, model)}
    </Link>
  );
}

/** "A, B and C" */
function names(items: string[]): string {
  return items.length <= 1 ? (items[0] ?? "") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** A median with the range across repetitions under it. */
function Median({ spread }: { spread: Spread }) {
  return (
    <span>
      {exact(spread.median)}
      <RangeNote>
        {exact(spread.min)}–{exact(spread.max)}
      </RangeNote>
    </span>
  );
}

function DocLink({ page, children }: { page: string; children: React.ReactNode }) {
  return (
    <a href={docUrl(page)} className="text-accent hover:text-accent-hover hover:underline">
      {children}
    </a>
  );
}

// ---------------------------------------------------------------- folded vs external

function sideValue(side: VariantSide): number {
  return side.p50_ms.median ?? 0;
}

function FoldingSection({ meta }: { meta: MetaData }) {
  const variants = getVariants();
  const accuracy = getAccuracy();
  const images = evaluationSet(accuracy, "classification");
  const models = [...new Set(variants.rows.map((r) => r.model))];
  const npu = variantSummary(variants, "npu_int8");
  const cpu = variantSummary(variants, "cpu_int8");
  const fp32Accuracy = variantAccuracySummary(variants, "cpu_fp32");
  const int8Accuracy = variantAccuracySummary(variants, "cpu_int8");

  return (
    <Section id="folding" title="Folded vs external normalization">
      <p className="leading-relaxed">
        Image models are trained on <Term id="normalization">normalized</Term> pixels: from each color channel of each
        pixel, subtract the channel’s average value over the training images (its mean) and divide by how widely those
        values spread (its standard deviation). Every input must be prepared the same way, and there are two places to
        do it:
      </p>
      <ul className="flex list-disc flex-col gap-2 pl-5 leading-relaxed">
        <li>
          <span className="font-semibold">
            <Term id="external-normalization">External</Term>:
          </span>{" "}
          the program normalizes the image before each call and the model expects normalized input. This is how the
          models are originally exported, and the normalization is not part of the timed call.
        </li>
        <li>
          <span className="font-semibold">
            <Term id="folded-normalization">Folded</Term>:
          </span>{" "}
          because normalization is a simple multiply-and-add, it can be merged into the weights of the model’s first{" "}
          <Term id="convolution">convolution</Term>, with the image’s border <Term id="padding">padding</Term> filled
          with the mean so the edges stay exact. The model then takes plain pixel values between 0 and 1 and does the
          whole computation itself, inside the timed call.
        </li>
      </ul>

      <h3 className="mt-2 text-lg font-semibold tracking-tight">Same predictions</h3>
      <p className="leading-relaxed">
        {fp32Accuracy && (
          <>
            In <Term id="fp32">FP32</Term>, the folded and external files are the same function: on{" "}
            {images ? (
              <>
                {images.display} of <Term id="imagenetv2">{images.name}</Term>
              </>
            ) : (
              "the test images"
            )}
            , they pick the same top-1 class on{" "}
            {fp32Accuracy.identical_top1 ? "every image" : fp32Accuracy.display.top1_agreement + " of the images"} for{" "}
            {fp32Accuracy.identical_top1 ? "all three image models" : names(fp32Accuracy.models.map((m) => modelName(meta, m)))}{" "}
            ({fp32Accuracy.display.top1_agreement} agreement).{" "}
          </>
        )}
        {int8Accuracy && (
          <>
            The two <Term id="int8">INT8</Term> files agree on {int8Accuracy.display.top1_agreement} of the images, most likely because they
            are quantized separately from different inputs (normalized values against plain pixels) and so round
            differently; their <DocLink page="npu.md#folded-and-external-int8-latency">input quantization</DocLink>{" "}
            differs. They are equally accurate: on the CPU, the folded file’s top-1 accuracy differs from the external one’s by{" "}
            {int8Accuracy.display.top1_delta.replace(/ points$/, "")} <Term id="percentage-point">points</Term>
            {int8Accuracy.significant_count === 0 && (
              <>
                , and none of the differences is{" "}
                <Term id="statistical-significance">statistically significant</Term>{" "}
                <span className="whitespace-nowrap">
                  (<Term id="mcnemar-test">McNemar</Term>
                </span>{" "}
                p {int8Accuracy.display.p_value})
              </>
            )}
            .{" "}
          </>
        )}
        Because they give the same answers, and a folded file’s timing covers the whole computation from pixels to
        scores on the CPU and the NPU alike, the folded files are the ones used everywhere else on this site (
        <Link href="/start/#method" className="text-accent hover:text-accent-hover hover:underline">
          how results are measured
        </Link>
        ).
      </p>

      <h3 className="mt-2 text-lg font-semibold tracking-tight">Latency at batch 1</h3>
      <p className="leading-relaxed">
        Both normalizations were measured as INT8 files at batch 1, on the CPU and on the NPU (
        <Term id="p50">p50</Term> latency, median of {meta.repetitions} repetitions).
        {npu?.display.p50_reduction && (
          <>
            {" "}
            On the NPU the folded file is <span className="font-semibold">{npu.display.p50_reduction} faster</span>, even
            though it has more nodes and does more work (the normalization); the whole difference is{" "}
            <Term id="accelerator-time">accelerator time</Term>, the time the NPU itself spends on the model.
          </>
        )}
        {cpu && (
          <>
            {" "}
            On the CPU it makes essentially no difference: the change is {cpu.display.p50_change}.
          </>
        )}
      </p>
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        {LATENCY_CELLS.map((cell) => {
          const groups: PairedGroup[] = models.flatMap((model) => {
            const row = variantRow(variants, model, cell);
            if (!row) return [];
            return [
              {
                label: modelName(meta, model),
                a: sideValue(row.external),
                b: sideValue(row.folded),
                aDisplay: exact(row.external.p50_ms.median),
                bDisplay: exact(row.folded.p50_ms.median),
                note: `Folded vs external: ${row.display.p50_change}`,
              },
            ];
          });
          return (
            <div key={cell} className="flex flex-col gap-2">
              <h4 className="flex items-center font-medium">
                <Swatch cell={cell} />
                {cellName(meta, cell)}
              </h4>
              <PairedBarChart
                groups={groups}
                cell={cell}
                names={{ a: "External normalization", b: "Folded normalization" }}
                yLabel="p50 latency (ms)"
                height={260}
                description={`${cellName(meta, cell)} p50 latency at batch 1, external against folded normalization: ${groups
                  .map((g) => `${g.label} ${g.aDisplay} ms against ${g.bDisplay} ms`)
                  .join("; ")}.`}
              />
            </div>
          );
        })}
      </div>
      <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
        <table className={TABLE}>
          <caption className="sr-only">Folded against external normalization, INT8 at batch 1</caption>
          <thead>
            <tr className="border-b border-hairline text-left">
              <th scope="col" className={TH}>
                Configuration
              </th>
              <th scope="col" className={TH}>
                Model
              </th>
              <th scope="col" className={`${TH} text-right`}>
                External p50 ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Folded p50 ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Change
              </th>
              <th scope="col" className={`${TH} text-right`}>
                External accelerator ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Folded accelerator ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Change
              </th>
              <th scope="col" className={`${TH} text-right`}>
                <Term id="top-1">Top-1</Term> external / folded
              </th>
            </tr>
          </thead>
          <tbody>
            {LATENCY_CELLS.flatMap((cell) =>
              models.map((model) => {
                const row = variantRow(variants, model, cell);
                if (!row) return null;
                return (
                  <tr key={`${cell}-${model}`} className="border-b border-hairline last:border-0">
                    <td className={`${TD} whitespace-nowrap`}>
                      <Swatch cell={cell} />
                      {cellName(meta, cell)}
                    </td>
                    <td className={`${TD} whitespace-nowrap`}>
                      <ModelLink model={model} meta={meta} />
                    </td>
                    <td className={`${TD} text-right`}>
                      <Median spread={row.external.p50_ms} />
                    </td>
                    <td className={`${TD} text-right`}>
                      <Median spread={row.folded.p50_ms} />
                    </td>
                    <td className={`${TD} text-right font-medium`}>{row.display.p50_change}</td>
                    <td className={`${TD} text-right`}>{row.external.accelerator_ms.median === null ? "n/a" : exact(row.external.accelerator_ms.median)}</td>
                    <td className={`${TD} text-right`}>{row.folded.accelerator_ms.median === null ? "n/a" : exact(row.folded.accelerator_ms.median)}</td>
                    <td className={`${TD} text-right`}>{row.display.accelerator_change ?? "–"}</td>
                    <td className={`${TD} text-right whitespace-nowrap`}>
                      {row.display.external_top1 ?? "–"} / {row.display.folded_top1 ?? "–"}
                    </td>
                  </tr>
                );
              }),
            )}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-secondary">
        Change = folded against external (negative: folded is faster). Accelerator time is measured on the NPU only.
        The range across repetitions is shown under each p50 value. Top-1 on {images ? `${images.display} of ${images.name}` : "the test images"}.
      </p>
    </Section>
  );
}

// ---------------------------------------------------------------- finalization mode 1

function FinalizationSection({ meta }: { meta: MetaData }) {
  const finalization = getFinalization();
  const batch = getBatch();
  const external = finalization.external;
  const effects = external.fold_effect;
  const ranges = external.fold_effect_ranges.display;
  const firstRow = finalization.rows[0];
  const batchSize = firstRow?.batch;
  const accuracySummary = batch.accuracy_summary;
  const recorded = [...new Set(external.rows.flatMap((r) => [r.default.timestamp_utc, r.mode_1.timestamp_utc].map((t) => t.slice(0, 10))))];
  const slowerUnderMode1 = effects.filter((e) => e.mode_1_accelerator_ratio > 0);

  // The 2x2 charts share one value axis (layout only): the largest accelerator time shown.
  const accelerator = (model: Model) => {
    const folded = finalization.rows.find((r) => r.model === model);
    const ext = external.rows.find((r) => r.model === model);
    return folded && ext ? { folded, ext } : undefined;
  };
  const allValues = finalization.rows.flatMap((r) => {
    const pair = accelerator(r.model);
    return pair
      ? [pair.ext.default.accelerator_ms, pair.ext.mode_1.accelerator_ms, r.default.accelerator_ms.median ?? 0, r.mode_1.accelerator_ms.median ?? 0]
      : [];
  });
  const yMax = Math.max(...allValues, 0);

  return (
    <Section id="finalization" title={`Finalization mode 1 (NPU INT8, batch ${batchSize ?? ""})`}>
      <p className="leading-relaxed">
        Before the NPU runs a model, its backend compiles the graph and then <em>finalizes</em> it: a last step in which
        it optimizes the compiled graph for the NPU. The <Term id="finalization-mode">graph finalization mode</Term> is a
        setting of that step. The <Term id="qnn">QNN</Term> <Term id="execution-provider">execution provider</Term> documents mode 1 as faster preparation with a less optimized
        graph; EdgeBench normally leaves the setting at the backend’s default (
        <DocLink page="npu.md#provider-options">provider options</DocLink>).
      </p>
      <p className="leading-relaxed">
        It matters here because of <Term id="batch-equivalence">batch equivalence</Term>. With the default, the INT8
        image models at batch {batchSize} compute slightly different outputs from batch 1: above a certain number of
        inputs per call, the backend compiles the final layer so that it rounds differently. Accuracy is the same (top-1 at batch{" "}
        {accuracySummary.batch} differs by only {accuracySummary.display.top1_delta} from batch{" "}
        {accuracySummary.against_batch},
        {accuracySummary.significant_count === 0 ? " none of it statistically significant" : ""}), but it is a different
        computation. Mode 1 makes batch {batchSize} compute exactly the batch-1 outputs, at a latency cost of{" "}
        <span className="font-semibold">{finalization.cost_range.display}</span> in p50:
      </p>
      <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
        <table className={TABLE}>
          <caption className="sr-only">Graph finalization mode 1 against the default, NPU INT8 at batch {batchSize}, published folded files</caption>
          <thead>
            <tr className="border-b border-hairline text-left">
              <th scope="col" className={TH}>
                Model
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Default p50 ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Mode 1 p50 ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Cost (p50)
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Default accelerator ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Mode 1 accelerator ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Cost (accelerator)
              </th>
            </tr>
          </thead>
          <tbody>
            {finalization.rows.map((row) => (
              <tr key={row.model} className="border-b border-hairline last:border-0">
                <td className={`${TD} whitespace-nowrap`}>
                  <ModelLink model={row.model} meta={meta} />
                </td>
                <td className={`${TD} text-right`}>
                  <Median spread={row.default.p50_ms} />
                </td>
                <td className={`${TD} text-right`}>
                  <Median spread={row.mode_1.p50_ms} />
                </td>
                <td className={`${TD} text-right font-medium`}>{row.display.cost_ratio ?? "–"}</td>
                <td className={`${TD} text-right`}>{exact(row.default.accelerator_ms.median)}</td>
                <td className={`${TD} text-right`}>{exact(row.mode_1.accelerator_ms.median)}</td>
                <td className={`${TD} text-right`}>{row.display.accelerator_cost_ratio ?? "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-secondary">
        Published folded files, median of {meta.repetitions} repetitions (the range is shown under each p50 value). Cost = mode 1
        against the default. The published measurements include no <Term id="session">session</Term> startup times with mode 1, so whether it
        prepares faster on this device is not measured here.
      </p>

      <h3 className="mt-2 text-lg font-semibold tracking-tight">Mode 1 erases most of folding’s gain</h3>
      <p className="leading-relaxed">
        The external-normalization files were also measured at batch {batchSize} with both finalization modes, which
        gives a two-by-two comparison. With the default finalization, folding makes the batch-{batchSize} graph faster on
        the NPU ({ranges.default_accelerator} accelerator time, a gain like the one at batch 1). Under mode 1 most of that
        gain disappears ({ranges.mode_1_accelerator})
        {slowerUnderMode1.length > 0 && (
          <>
            ; for {names(slowerUnderMode1.map((e) => modelName(meta, e.model)))} the folded file is even slower (
            {slowerUnderMode1.map((e) => e.display.mode_1_accelerator).join(", ")})
          </>
        )}
        . That is why mode 1 costs more on the folded files ({finalization.cost_range.display}) than on the external
        ones ({external.rows.map((r) => r.display.cost_ratio).join(", ")}): the same slower mode-1 graph is compared
        with a faster default. Why mode 1 loses the folded files’ advantage is not known: the backend does not report
        what its finalization modes change.
      </p>
      <PairedLegend cell="npu_int8" names={{ a: "External normalization", b: "Folded normalization" }} />
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-3">
        {finalization.rows.map((row) => {
          const pair = accelerator(row.model);
          const effect = effects.find((e) => e.model === row.model);
          if (!pair || !effect) return null;
          const groups: PairedGroup[] = [
            {
              label: "Default",
              a: pair.ext.default.accelerator_ms,
              b: row.default.accelerator_ms.median ?? 0,
              aDisplay: exact(pair.ext.default.accelerator_ms),
              bDisplay: exact(row.default.accelerator_ms.median),
              note: `Folded vs external: ${effect.display.default_accelerator}`,
            },
            {
              label: "Mode 1",
              a: pair.ext.mode_1.accelerator_ms,
              b: row.mode_1.accelerator_ms.median ?? 0,
              aDisplay: exact(pair.ext.mode_1.accelerator_ms),
              bDisplay: exact(row.mode_1.accelerator_ms.median),
              note: `Folded vs external: ${effect.display.mode_1_accelerator}`,
            },
          ];
          return (
            <div key={row.model} className="flex flex-col gap-1">
              <h4 className="font-medium">{modelName(meta, row.model)}</h4>
              <PairedBarChart
                groups={groups}
                cell="npu_int8"
                names={{ a: "External normalization", b: "Folded normalization" }}
                yLabel="Accelerator time (ms)"
                height={240}
                yMax={yMax}
                legend={false}
                description={`${modelName(meta, row.model)}, NPU INT8 accelerator time at batch ${row.batch}: default finalization ${groups[0]?.aDisplay} ms external against ${groups[0]?.bDisplay} ms folded (${effect.display.default_accelerator}); mode 1 ${groups[1]?.aDisplay} ms external against ${groups[1]?.bDisplay} ms folded (${effect.display.mode_1_accelerator}).`}
              />
            </div>
          );
        })}
      </div>
      <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
        <table className={TABLE}>
          <caption className="sr-only">Accelerator time at batch {batchSize}: normalization against finalization mode</caption>
          <thead>
            <tr className="border-b border-hairline text-left">
              <th scope="col" className={TH}>
                Model
              </th>
              <th scope="col" className={`${TH} text-right`}>
                External, default ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Folded, default ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Folded vs external, default
              </th>
              <th scope="col" className={`${TH} text-right`}>
                External, mode 1 ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Folded, mode 1 ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Folded vs external, mode 1
              </th>
            </tr>
          </thead>
          <tbody>
            {finalization.rows.map((row) => {
              const pair = accelerator(row.model);
              const effect = effects.find((e) => e.model === row.model);
              if (!pair || !effect) return null;
              return (
                <tr key={row.model} className="border-b border-hairline last:border-0">
                  <td className={`${TD} whitespace-nowrap`}>
                    <ModelLink model={row.model} meta={meta} />
                  </td>
                  <td className={`${TD} text-right`}>{exact(pair.ext.default.accelerator_ms)}</td>
                  <td className={`${TD} text-right`}>{exact(row.default.accelerator_ms.median)}</td>
                  <td className={`${TD} text-right font-medium`}>{effect.display.default_accelerator}</td>
                  <td className={`${TD} text-right`}>{exact(pair.ext.mode_1.accelerator_ms)}</td>
                  <td className={`${TD} text-right`}>{exact(row.mode_1.accelerator_ms.median)}</td>
                  <td className={`${TD} text-right font-medium`}>{effect.display.mode_1_accelerator}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-secondary">
        Accelerator time at batch {batchSize}, from a separate <Term id="profiling">profiling</Term> pass. Folded: the
        published files, median of {meta.repetitions} repetitions. External: one earlier run per cell (recorded{" "}
        {recorded.join(", ")}, {external.rows[0]?.default.trials} trials of {external.rows[0]?.default.measured_iterations}{" "}
        iterations, same tool and settings), which is not part of the published results (
        <a href={docUrl("results.md#why-the-finalization-cost-is-larger-than-first-measured")} className="text-accent hover:text-accent-hover hover:underline">
          details
        </a>
        ).
      </p>
    </Section>
  );
}

// ---------------------------------------------------------------- page

export default function VariantsPage() {
  const meta = getMeta();
  const variants = getVariants();
  const finalization = getFinalization();
  const npu = variantSummary(variants, "npu_int8");

  return (
    <div className="flex flex-col gap-10">
      <section className="flex flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">Graph variants</h1>
        <PlainEnglish>
          The same model can be built in slightly different ways that give the same answers but run at different
          speeds. Merging the input normalization into the model’s first layer makes the image models
          {npu?.display.p50_reduction ? ` ${npu.display.p50_reduction}` : ""} faster on the <Term id="npu">NPU</Term> and
          changes almost nothing on the <Term id="cpu">CPU</Term>. A compiler setting that makes batch{" "}
          {finalization.rows[0]?.batch} compute exactly like batch 1 costs {finalization.cost_range.display} in{" "}
          <Term id="latency">latency</Term> and erases most of that gain.
        </PlainEnglish>
      </section>

      <Section id="what" title="What a graph variant is">
        <p className="leading-relaxed">
          A model file stores a <Term id="computation-graph">computation graph</Term>: the network of operations the
          model performs, with its weights. The same trained model can be written as slightly different graphs that
          compute the same answers (or, after <Term id="quantization">quantization</Term>, equally accurate ones), and
          the NPU’s compiler can be told to prepare the same graph in different ways. These{" "}
          <Term id="graph-variant">graph variants</Term> can run at different speeds. This page covers two of them, both
          measured on the {meta.display.processor}:
        </p>
        <ul className="flex list-disc flex-col gap-1 pl-5 leading-relaxed">
          <li>
            <a href="#folding" className="text-accent hover:text-accent-hover hover:underline">
              Folded vs external normalization
            </a>
            : where the input pixels are normalized.
          </li>
          <li>
            <a href="#finalization" className="text-accent hover:text-accent-hover hover:underline">
              Finalization mode 1
            </a>
            : a setting of the NPU’s graph compilation.
          </li>
        </ul>
      </Section>

      <FoldingSection meta={meta} />
      <FinalizationSection meta={meta} />

      <Section id="open-questions" title="What’s still unexplained">
        <p className="leading-relaxed">
          These are open questions, not errors: the measurements are consistent, but the NPU backend does not report
          enough to explain them.
        </p>
        <ul className="flex list-disc flex-col gap-2 pl-5 leading-relaxed">
          <li>
            <span className="font-semibold">Which NPU operation makes the folded files faster.</span> Detailed{" "}
            profiling places the whole difference at the start of the network (the input
            quantization, a layout change of the input and the first convolution); the rest of the network takes the
            same time. Which of those gains the time is not settled, because the NPU runs operations on several hardware
            threads at once, so per-operation counts do not add up to the total (
            <DocLink page="npu.md#folded-and-external-int8-latency">investigation</DocLink>).
          </li>
          <li>
            <span className="font-semibold">Why mode 1 erases the folding gain.</span> The backend does not report what
            its finalization modes change, so it is not known why the folded files lose their advantage under mode 1 (
            <DocLink page="results.md#why-the-finalization-cost-is-larger-than-first-measured">measurements</DocLink>).
          </li>
          <li>
            <span className="font-semibold">Why the default finalization changes the final layer at larger batches.</span>{" "}
            The different rounding is traced to the final fully connected layer, but which kernel the backend picks, and
            from which number of inputs per call, is inferred from the outputs only (
            <DocLink page="npu.md#conclusion">batch-size investigation</DocLink>).
          </li>
        </ul>
      </Section>
    </div>
  );
}
