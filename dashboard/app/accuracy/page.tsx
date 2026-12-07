import type { Metadata } from "next";
import Link from "next/link";

import { AccuracyScatter, type ScatterModel } from "@/components/AccuracyScatter";
import type { ChartSeries } from "@/components/LatencyChart";
import { PageSection as Section } from "@/components/PageSection";
import { PlainEnglish } from "@/components/PlainEnglish";
import { Term } from "@/components/Term";
import { cellColor } from "@/lib/colors";
import {
  CELLS,
  accuracyComparison,
  accuracySummary,
  cellName,
  classificationRow,
  detectionRow,
  evaluationSet,
  exact,
  getAccuracy,
  getAccuracyVsSpeed,
  getHeadline,
  getMeta,
  modelName,
  type AccuracyComparison,
  type AccuracyData,
  type AccuracyVsSpeedData,
  type Cell,
  type ClassificationRow,
  type ComparisonName,
  type MetaData,
  type Model,
} from "@/lib/data";
import { CELL_DETAILS, COMPARISON_LABELS, NORMALIZATION_LABELS, THRESHOLD_RULES } from "@/lib/labels";
import { docUrl } from "@/lib/site";

export function generateMetadata(): Metadata {
  const accuracy = getAccuracy();
  const images = evaluationSet(accuracy, "classification");
  return {
    alternates: { canonical: "/accuracy/" },
    title: "Accuracy vs speed",
    description:
      `What INT8 quantization and the Qualcomm NPU cost in accuracy: top-1 on ${images?.name ?? "ImageNetV2"} ` +
      `(${images?.display ?? ""}) against batch-1 latency for three image classifiers, with paired significance ` +
      `tests, and anomaly-detection metrics for a small autoencoder.`,
  };
}

const TABLE = "tabular w-full border-collapse text-sm";
const TH = "px-3 py-2 font-medium";
const TD = "px-3 py-2";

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

/** Image-classification models, in the data's order. */
function imageModels(accuracy: AccuracyData): Model[] {
  return [...new Set(accuracy.rows.filter((r) => r.task === "classification").map((r) => r.model))];
}

function detectionModels(accuracy: AccuracyData): Model[] {
  return [...new Set(accuracy.rows.filter((r) => r.task === "anomaly_detection").map((r) => r.model))];
}

// ---------------------------------------------------------------- takeaways

/** A significant comparison in words, with its counterpart on the folded files when that is another one. */
function comparisonText(c: AccuracyComparison, accuracy: AccuracyData, meta: MetaData): string {
  const norm = c.normalization ? `, ${NORMALIZATION_LABELS[c.normalization]}` : "";
  const text = `${modelName(meta, c.model)}, ${COMPARISON_LABELS[c.comparison]}${norm}: ${c.display.top1_delta}, ${c.display.verdict}`;
  const folded = c.normalization === "external" ? accuracyComparison(accuracy, c.model, c.comparison, "folded") : undefined;
  return folded ? `${text}; on the folded files, which the latency results use: ${folded.display.top1_delta}, ${folded.display.verdict}` : text;
}

function Takeaways({ accuracy, meta }: { accuracy: AccuracyData; meta: MetaData }) {
  const int8 = accuracySummary(accuracy, "cpu_int8_vs_cpu_fp32");
  const npu = accuracySummary(accuracy, "npu_int8_vs_cpu_int8");
  const fp16 = accuracySummary(accuracy, "npu_fp16_vs_cpu_fp32");
  const significant = accuracy.comparisons.filter((c) => c.significant);
  const n = (s: { models: Model[] }) => s.models.length;
  const verdict = (s: { significant_count: number; models: Model[] }) =>
    s.significant_count === 0
      ? `none of the ${n(s)} differences is statistically significant`
      : `${s.significant_count} of the ${n(s)} differences ${s.significant_count === 1 ? "is" : "are"} statistically significant`;
  return (
    <ul className="flex list-disc flex-col gap-2 pl-5 leading-relaxed">
      {int8 && (
        <li>
          INT8 stays within a small margin of FP32 for the image models: on the CPU, INT8 top-1 is{" "}
          {int8.display.top1_delta} away from FP32, and {verdict(int8)}{" "}
          <span className="whitespace-nowrap">
            (<Term id="mcnemar-test">McNemar</Term>
          </span>{" "}
          p{" "}
          {int8.display.p_value}).
        </li>
      )}
      {npu && (
        <li>
          The NPU matches the CPU on the same INT8 file: NPU INT8 is {npu.display.top1_delta} of top-1 from CPU INT8
          (McNemar p {npu.display.p_value}), and {verdict(npu)}. The two do not compute identical outputs, so a few
          percent of individual predictions differ, in both directions.
        </li>
      )}
      {fp16 && (
        <li>
          <Term id="npu-fp16">NPU FP16</Term>, the FP32 model computed in FP16 on the NPU, is{" "}
          {fp16.display.top1_delta} from CPU FP32;{" "}
          {verdict(fp16)}.
        </li>
      )}
      <li>
        Of the {accuracy.comparisons.length} paired comparisons on this page,{" "}
        {significant.length === 0 ? (
          <>none is significant at p &lt; {accuracy.significance_level}.</>
        ) : (
          <>
            {significant.length === 1 ? "one is" : `${significant.length} are`} significant at p &lt;{" "}
            {accuracy.significance_level}: {significant.map((c) => comparisonText(c, accuracy, meta)).join("; ")}. These
            tests are not corrected for multiple comparisons: across {accuracy.comparisons.length} comparisons at this level,
            about {Math.round(accuracy.comparisons.length * accuracy.significance_level)} would fall below it by chance alone
            even if no configuration differed, so {significant.length === 1 ? "this result is" : "these results are"} weak
            evidence on {significant.length === 1 ? "its" : "their"} own.
          </>
        )}
      </li>
    </ul>
  );
}

// ---------------------------------------------------------------- scatter

function Scatter({ points, meta, accuracy }: { points: AccuracyVsSpeedData; meta: MetaData; accuracy: AccuracyData }) {
  const models: ScatterModel[] = imageModels(accuracy).map((model) => ({
    name: modelName(meta, model),
    points: points.rows
      .filter((p) => p.model === model && p.metric === "top1")
      .map((p) => ({
        cell: p.cell,
        cellName: cellName(meta, p.cell),
        latency: p.p50_ms,
        accuracy: p.value,
        accuracyText: p.display.value,
        intervalText: p.display.value_ci95,
      })),
  }));
  const series: ChartSeries[] = CELLS.map((cell) => ({ cell, name: cellName(meta, cell) }));
  return (
    <>
      <p className="text-sm text-ink-secondary">
        Each point is one model in one configuration: its <Term id="p50">p50</Term> latency at batch 1 (on a{" "}
        <Term id="log-scale">log scale</Term>) against its top-1 accuracy. Further left is faster, higher is more
        accurate. The exact values and the 95%{" "}
        <Term id="confidence-interval">confidence intervals</Term> are in the table below.
      </p>
      <AccuracyScatter
        models={models}
        series={series}
        xLabel="p50 latency at batch 1, ms (log scale)"
        yLabel="top-1 accuracy"
        description={`Scatter plot of top-1 accuracy against p50 latency at batch 1 for ${models.map((m) => m.name).join(", ")} in four configurations. The values are in the table below.`}
      />
      <p className="text-xs leading-relaxed text-ink-secondary">
        The accuracy axis does not start at zero: it spans only a few percentage points so that differences of a few
        tenths of a point are visible. The 95% confidence intervals (in the table below) are wider than the differences
        between a model’s configurations; the paired tests further down compare configurations image by image, which
        is more sensitive.
      </p>
    </>
  );
}

// ---------------------------------------------------------------- accuracy table

const TABLE_COLUMNS: { cell: Cell; normalization: "folded" | "external" }[] = [
  ...CELLS.map((cell) => ({ cell, normalization: "folded" as const })),
  { cell: "cpu_int8", normalization: "external" },
  { cell: "npu_int8", normalization: "external" },
];

function AccuracyCell({ row }: { row: ClassificationRow | undefined }) {
  if (!row) return <span className="text-ink-secondary">–</span>;
  return (
    <span>
      <span className="font-semibold">{row.display.top1}</span>
      <span className="block text-xs text-ink-secondary">{row.display.top1_ci95}</span>
      <span className="block text-xs text-ink-secondary">
        top-5 {row.display.top5} ({row.display.top5_ci95})
      </span>
      <span className="block text-xs text-ink-secondary">
        {row.display.top1_delta_vs_cpu_fp32 ?? "baseline"}
      </span>
    </span>
  );
}

function AccuracyTable({ accuracy, meta }: { accuracy: AccuracyData; meta: MetaData }) {
  const models = imageModels(accuracy);
  const columns = TABLE_COLUMNS.filter((c) => models.some((m) => classificationRow(accuracy, m, c.cell, c.normalization)));
  return (
    <>
      <p className="text-sm text-ink-secondary">
        Top-1 accuracy, its 95% confidence interval (Wilson), and the difference from the model’s CPU FP32 top-1 in{" "}
        <Term id="percentage-point">percentage points</Term>. The first four columns are the model files the latency
        results use (<Term id="folded-normalization">normalization folded</Term> into the first convolution); the
        last two are the INT8 files that expect normalized input (
        <Term id="external-normalization">external normalization</Term>). Under each value are its 95% confidence interval,{" "}
        <Term id="top-5">top-5</Term> accuracy with its interval, and the difference from CPU FP32.
      </p>
      <p className="text-sm leading-relaxed">
        All of these accuracies are measured on <Term id="imagenetv2">ImageNetV2</Term>, a test set collected to be
        harder than the original ImageNet validation images, so they are lower than the figures usually quoted for
        these models. Compare the configurations with each other, not with published ImageNet numbers.
      </p>
      <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
        <table className={`${TABLE} min-w-[52rem]`}>
          <caption className="sr-only">Top-1 accuracy per image model and configuration</caption>
          <thead>
            <tr className="border-b border-hairline text-left align-bottom text-ink-secondary">
              <th scope="col" className={TH}>
                Model
              </th>
              {columns.map((c) => (
                <th key={`${c.cell}-${c.normalization}`} scope="col" className={`${TH} text-right`}>
                  <span className="whitespace-nowrap">
                    <Swatch cell={c.cell} />
                    {cellName(meta, c.cell)}
                  </span>
                  {c.normalization === "external" && <span className="block text-xs font-normal">external norm.</span>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map((model) => (
              <tr key={model} className="border-b border-hairline align-top last:border-b-0">
                <th scope="row" className={`${TD} text-left font-medium whitespace-nowrap`}>
                  <ModelLink model={model} meta={meta} />
                </th>
                {columns.map((c) => (
                  <td key={`${c.cell}-${c.normalization}`} className={`${TD} text-right`}>
                    <AccuracyCell row={classificationRow(accuracy, model, c.cell, c.normalization)} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-secondary">
        {CELLS.map((cell) => `${cellName(meta, cell)}: ${CELL_DETAILS[cell]}`).join(". ")}.
      </p>
    </>
  );
}

// ---------------------------------------------------------------- significance

const COMPARISON_ROWS: { comparison: ComparisonName; normalization: "folded" | "external" | null }[] = [
  { comparison: "npu_int8_vs_cpu_int8", normalization: "folded" },
  { comparison: "npu_int8_vs_cpu_int8", normalization: "external" },
  { comparison: "cpu_int8_vs_cpu_fp32", normalization: "folded" },
  { comparison: "cpu_int8_vs_cpu_fp32", normalization: "external" },
  { comparison: "npu_fp16_vs_cpu_fp32", normalization: "folded" },
  { comparison: "npu_fp16_vs_cpu_fp32", normalization: "external" },
  { comparison: "int8_folded_vs_external", normalization: null },
];

function Significance({ accuracy, meta }: { accuracy: AccuracyData; meta: MetaData }) {
  const models = imageModels(accuracy);
  const images = evaluationSet(accuracy, "classification");
  return (
    <>
      <p className="text-sm text-ink-secondary">
        Two configurations compared image by image on the same {images?.display}: the top-1 difference in percentage
        points (first minus second) and McNemar’s exact test on the images that one gets right and the other wrong.
        “Significant” means p below {accuracy.significance_level}.
      </p>
      <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
        <table className={`${TABLE} min-w-[46rem]`}>
          <caption className="sr-only">Paired top-1 comparisons with McNemar tests</caption>
          <thead>
            <tr className="border-b border-hairline text-left text-ink-secondary">
              <th scope="col" className={TH}>
                Comparison
              </th>
              {models.map((m) => (
                <th key={m} scope="col" className={TH}>
                  <ModelLink model={m} meta={meta} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {COMPARISON_ROWS.map(({ comparison, normalization }) => (
              <tr key={`${comparison}-${normalization}`} className="border-b border-hairline align-top last:border-b-0">
                <th scope="row" className={`${TD} text-left font-medium`}>
                  {COMPARISON_LABELS[comparison]}
                  {normalization && (
                    <span className="block text-xs font-normal text-ink-secondary">
                      {NORMALIZATION_LABELS[normalization]}
                    </span>
                  )}
                </th>
                {models.map((m) => {
                  const c = accuracyComparison(accuracy, m, comparison, normalization);
                  return (
                    <td key={m} className={TD} title={c ? `${c.name}: ${c.question}` : undefined}>
                      {c ? (
                        <>
                          <span className="font-semibold">{c.display.top1_delta}</span>
                          <span className={`block text-xs ${c.significant ? "font-semibold" : "text-ink-secondary"}`}>
                            {c.display.verdict}
                          </span>
                          <span className="block text-xs text-ink-secondary">
                            same top-1 on {c.display.top1_agreement} of images
                          </span>
                        </>
                      ) : (
                        <span className="text-ink-secondary">–</span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

// ---------------------------------------------------------------- autoencoder

function Autoencoder({
  accuracy,
  points,
  meta,
}: {
  accuracy: AccuracyData;
  points: AccuracyVsSpeedData;
  meta: MetaData;
}) {
  const windows = evaluationSet(accuracy, "anomaly_detection");
  return (
    <>
      {detectionModels(accuracy).map((model) => {
        const notes = accuracy.notes.filter((n) => n.model === model);
        const rule = detectionRow(accuracy, model, "cpu_fp32")?.detection.threshold_rule;
        return (
          <div key={model} className="flex flex-col gap-3">
            <p className="text-sm leading-relaxed text-ink-secondary">
              The <ModelLink model={model} meta={meta} /> is an anomaly detector, not a classifier, so it has its own
              metrics (<Term id="anomaly-detection">anomaly detection</Term>): it flags a window of the{" "}
              <Term id="nab">{windows?.name ?? "NAB"}</Term> series as anomalous when its{" "}
              <Term id="reconstruction-error">reconstruction error</Term> is above a threshold,{" "}
              {rule ? (THRESHOLD_RULES[rule] ?? rule) : "chosen on validation data"}. Evaluated on the {windows?.split}{" "}
              split ({windows?.display}). <Term id="roc-auc">ROC-AUC</Term> and <Term id="pr-auc">PR-AUC</Term> rate
              the error ranking over all thresholds; <Term id="f1">F1</Term>,{" "}
              <Term id="precision-metric">precision</Term> and <Term id="recall">recall</Term> are at the threshold;
              an event counts as detected when at least one window overlapping it is flagged.
            </p>
            {notes.map((n) => (
              <div
                key={n.text}
                role="note"
                className="rounded-lg border border-hairline border-l-4 bg-surface p-4 text-sm leading-relaxed"
                style={{ borderLeftColor: "var(--ink)" }}
              >
                <p className="font-semibold">
                  Do not read the INT8 rows as a better model ({n.cells.map((c) => cellName(meta, c)).join(", ")})
                </p>
                <p className="mt-1">
                  {n.text}{" "}
                  <a href={docUrl("accuracy.md#anomaly-detection")} className="text-accent hover:text-accent-hover hover:underline">
                    Details
                  </a>
                  .
                </p>
              </div>
            ))}
            <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
              <table className={`${TABLE} min-w-[44rem]`}>
                <caption className="sr-only">Anomaly-detection metrics of {modelName(meta, model)} per configuration</caption>
                <thead>
                  <tr className="border-b border-hairline text-left text-ink-secondary">
                    <th scope="col" className={TH}>
                      Configuration
                    </th>
                    <th scope="col" className={`${TH} text-right`}>
                      ROC-AUC
                    </th>
                    <th scope="col" className={`${TH} text-right`}>
                      PR-AUC
                    </th>
                    <th scope="col" className={`${TH} text-right`}>
                      F1
                    </th>
                    <th scope="col" className={`${TH} text-right`}>
                      Precision
                    </th>
                    <th scope="col" className={`${TH} text-right`}>
                      Recall
                    </th>
                    <th scope="col" className={`${TH} text-right`}>
                      Events detected
                    </th>
                    <th scope="col" className={`${TH} text-right`}>
                      p50 at batch 1, ms
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {CELLS.map((cell) => {
                    const row = detectionRow(accuracy, model, cell);
                    if (!row) return null;
                    const point = points.rows.find((p) => p.model === model && p.cell === cell);
                    const flagged = notes.some((n) => n.cells.includes(cell));
                    return (
                      <tr key={cell} className="border-b border-hairline last:border-b-0">
                        <th scope="row" className={`${TD} text-left font-medium whitespace-nowrap`}>
                          <Swatch cell={cell} />
                          {cellName(meta, cell)}
                          {flagged && <span className="ml-1 text-ink-secondary">*</span>}
                        </th>
                        <td className={`${TD} text-right`}>{row.display.roc_auc}</td>
                        <td className={`${TD} text-right`}>{row.display.pr_auc}</td>
                        <td className={`${TD} text-right`}>{row.display.f1}</td>
                        <td className={`${TD} text-right`}>{row.display.precision}</td>
                        <td className={`${TD} text-right`}>{row.display.recall}</td>
                        <td className={`${TD} text-right`}>{row.display.events}</td>
                        <td className={`${TD} text-right`}>{exact(point?.p50_ms ?? null)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {notes.length > 0 && (
              <p className="text-xs text-ink-secondary">
                * Higher detection scores from <Term id="calibration">calibration</Term> clipping, not from a better
                model: see the note above.
              </p>
            )}
          </div>
        );
      })}
    </>
  );
}

// ---------------------------------------------------------------- page

export default function AccuracyPage() {
  const accuracy = getAccuracy();
  const points = getAccuracyVsSpeed();
  const meta = getMeta();
  const headline = getHeadline();
  const images = evaluationSet(accuracy, "classification");
  const speedup = headline.speedup_ranges.find((r) => r.speedup === "npu_int8_vs_cpu_fp32");
  const int8 = accuracySummary(accuracy, "cpu_int8_vs_cpu_fp32");
  const npu = accuracySummary(accuracy, "npu_int8_vs_cpu_int8");
  const significant = accuracy.comparisons.filter((c) => c.significant).length;

  return (
    <div className="flex flex-col gap-10">
      <section className="flex max-w-3xl flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">Accuracy vs speed</h1>
        <PlainEnglish>
          This page checks whether the speed gains cost accuracy.{" "}
          {int8 && (
            <>
              Converting the image models to <Term id="int8">INT8</Term> (<Term id="quantization">quantization</Term>)
              changes their <Term id="top-1">top-1 accuracy</Term> by {int8.display.top1_delta}
              {npu && (
                <>
                  , and the <Term id="npu">NPU</Term> running the same INT8 file differs from the{" "}
                  <Term id="cpu">CPU</Term> by {npu.display.top1_delta}
                </>
              )}
              .{" "}
            </>
          )}
          {significant === 0 ? (
            <>
              The page runs {accuracy.comparisons.length} paired statistical comparisons; each one checks two
              configurations on the same images, image by image. None of them is{" "}
              <Term id="statistical-significance">statistically significant</Term>.
            </>
          ) : (
            <>
              The page runs {accuracy.comparisons.length} paired statistical comparisons; each one checks two
              configurations on the same images, image by image. Only {significant} of them{" "}
              {significant === 1 ? "is" : "are"} <Term id="statistical-significance">statistically significant</Term>.
            </>
          )}
        </PlainEnglish>
        <p className="leading-relaxed text-ink-secondary">
          Quantizing the image models to INT8 and running them on the NPU makes them much faster
          {speedup && <>: NPU INT8 is {speedup.display} faster than CPU <Term id="fp32">FP32</Term> at batch 1</>}. This page shows what that
          costs in accuracy, measured on the {images?.split} split of {images?.name} ({images?.display}) with the same
          model files as the latency results.
        </p>
      </section>

      <Section id="takeaways" title="What the data shows">
        <div className="max-w-3xl">
          <Takeaways accuracy={accuracy} meta={meta} />
        </div>
      </Section>

      <Section id="scatter" title="Top-1 accuracy against latency">
        <Scatter points={points} meta={meta} accuracy={accuracy} />
      </Section>

      <Section id="accuracy" title="Top-1 accuracy per configuration">
        <AccuracyTable accuracy={accuracy} meta={meta} />
      </Section>

      <Section id="significance" title="Are the differences real?">
        <Significance accuracy={accuracy} meta={meta} />
      </Section>

      <Section
        id="autoencoder"
        title={`Anomaly detection: ${detectionModels(accuracy).map((m) => modelName(meta, m)).join(", ")}`}
      >
        <Autoencoder accuracy={accuracy} points={points} meta={meta} />
      </Section>
    </div>
  );
}
