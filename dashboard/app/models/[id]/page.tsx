import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";

import { LatencyChart, type ChartGroup, type ChartSeries } from "@/components/LatencyChart";
import { PageSection as Section } from "@/components/PageSection";
import { PlainEnglish } from "@/components/PlainEnglish";
import { Term } from "@/components/Term";
import { cellColor } from "@/lib/colors";
import {
  CELLS,
  SPEEDUPS,
  batchRow,
  batchRows,
  batchSizes,
  breakEven,
  cellName,
  exact,
  millis,
  finalizationRow,
  getBatch,
  getFinalization,
  getHeadline,
  getInit,
  getMeta,
  getSpikes,
  headlineRow,
  initRow,
  modelInfo,
  modelSpeedups,
  shapeText,
  spikeRows,
  type BatchData,
  type Cell,
  type FinalizationRow,
  type HeadlineData,
  type InitData,
  type InitSpread,
  type MetaData,
  type ModelInfo,
  type NpuStart,
  type Spread,
  type SpikeRow,
  type SpikesData,
} from "@/lib/data";
import { CELL_DETAILS, MODEL_TERMS, NPU_START_LABELS, SPEEDUP_LABELS, TASK_LABELS, TASK_TERMS } from "@/lib/labels";
import { docUrl } from "@/lib/site";

export const dynamicParams = false;

export function generateStaticParams(): { id: string }[] {
  return getMeta().models.map((m) => ({ id: m.model }));
}

type Params = Promise<{ id: string }>;

export async function generateMetadata({ params }: { params: Params }): Promise<Metadata> {
  const { id } = await params;
  const meta = getMeta();
  const info = modelInfo(meta, id);
  if (!info) return {};
  const sizes = batchSizes(getBatch(), info.model).join(", ");
  return {
    alternates: { canonical: `/models/${id}/` },
    title: `${info.display_name}: CPU vs NPU`,
    description:
      `${info.display_name} (${TASK_LABELS[info.task].toLowerCase()}) on the CPU and the Qualcomm NPU of a ` +
      `${meta.display.summary}: latency in four configurations, batch sizes ${sizes}, session startup and latency spikes.`,
  };
}

// Grid order of the latency matrix: rows CPU / NPU, columns FP32 (FP16 on the NPU) / INT8.
const MATRIX: Cell[] = ["cpu_fp32", "cpu_int8", "npu_fp16", "npu_int8"];
const NOT_EQUIVALENT = "†";
const ROUNDING_ONLY = "‡";

function range(s: Spread | InitSpread, unit = "ms"): string {
  return `${exact(s.min)} to ${exact(s.max)} ${unit}`;
}

function Swatch({ cell }: { cell: Cell }) {
  return (
    <span
      aria-hidden="true"
      className="mr-1.5 inline-block size-2.5 shrink-0 rounded-sm align-middle"
      style={{ background: cellColor(cell) }}
    />
  );
}

const TABLE = "tabular w-full border-collapse text-sm";
const TH = "px-3 py-2 font-medium";
const TD = "px-3 py-2";

// ---------------------------------------------------------------- latency matrix

function LatencyMatrix({ model, headline, meta }: { model: ModelInfo; headline: HeadlineData; meta: MetaData }) {
  const speedups = modelSpeedups(headline, model.model);
  return (
    <>
      <p className="text-sm text-ink-secondary">
        <Term id="p50">p50</Term> latency at batch 1: the median of {meta.repetitions}{" "}
        <Term id="repetition">repetitions</Term>, with the range across them. <Term id="latency">Latency</Term> is{" "}
        {meta.latency_scope}.
      </p>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <p className="hidden text-sm font-medium text-ink-secondary sm:block">FP32 model (FP16 compute on the NPU)</p>
        <p className="hidden text-sm font-medium text-ink-secondary sm:block">INT8 model</p>
        {MATRIX.map((cell) => {
          const row = headlineRow(headline, model.model, cell);
          return (
            <div
              key={cell}
              className="flex flex-col gap-1 rounded-lg border border-hairline border-t-4 bg-surface p-4"
              style={{ borderTopColor: cellColor(cell) }}
            >
              <p className="font-medium">
                {cellName(meta, cell)}
                <span className="block text-sm font-normal text-ink-secondary">{CELL_DETAILS[cell]}</span>
              </p>
              {row ? (
                <>
                  <p className="tabular mt-1 text-3xl font-semibold tracking-tight">
                    {exact(row.p50_ms.median)} <span className="text-base font-normal text-ink-secondary">ms</span>
                  </p>
                  <p className="tabular text-sm text-ink-secondary">
                    range across repetitions: {range(row.p50_ms)}
                  </p>
                  <p className="tabular text-sm text-ink-secondary">
                    {cell === MATRIX[0] ? <Term id="percentile">p90</Term> : "p90"} {exact(row.p90_ms.median)} ms ·
                    p99 {exact(row.p99_ms.median)} ms
                  </p>
                  {row.accelerator_ms.median !== null && (
                    <p className="tabular text-sm text-ink-secondary">
                      {cell === "npu_fp16" ? <Term id="accelerator-time">accelerator time</Term> : "accelerator time"}{" "}
                      {exact(row.accelerator_ms.median)} ms ({range(row.accelerator_ms)})
                    </p>
                  )}
                </>
              ) : (
                <p className="text-sm text-ink-secondary">not measured</p>
              )}
            </div>
          );
        })}
      </div>
      {speedups && (
        <ul className="flex flex-wrap gap-x-6 gap-y-1 text-sm">
          {SPEEDUPS.map((name) => (
            <li key={name}>
              <span className="text-ink-secondary">{SPEEDUP_LABELS[name]}:</span>{" "}
              <span className="tabular font-semibold" title={exact(speedups[name])}>
                {speedups.display[name] ?? "n/a"}
              </span>
            </li>
          ))}
        </ul>
      )}
      <p className="text-xs text-ink-secondary">
        <Term id="speedup">Speedup</Term> = CPU p50 ÷ NPU p50 (above 1×: the NPU is faster). Accelerator time is
        what the NPU itself reports
        for executing the graph, from a separate profiled pass; the rest of the p50 is spent on the host (the{" "}
        {(speedups?.npu_int8_vs_cpu_fp32 ?? 0) > 1 ? (
          <Term id="per-call-overhead">per-call overhead</Term>
        ) : (
          "per-call overhead"
        )}
        ).
      </p>
    </>
  );
}

// ---------------------------------------------------------------- batch sweep

function BatchSweep({
  model,
  batch,
  finalization,
  meta,
}: {
  model: ModelInfo;
  batch: BatchData;
  finalization: FinalizationRow | undefined;
  meta: MetaData;
}) {
  const sizes = batchSizes(batch, model.model);
  const rows = batchRows(batch, model.model);
  const anyNotEquivalent = rows.some((r) => r.batch_not_equivalent);
  const anyRounding = rows.some((r) => r.batch_rounding_only);
  const series: ChartSeries[] = CELLS.map((cell) => ({ cell, name: cellName(meta, cell) }));
  const groups: ChartGroup[] = sizes.map((size) => {
    const group: ChartGroup = { label: `Batch ${size}`, markers: {}, displays: {} };
    for (const cell of CELLS) {
      const row = batchRow(batch, model.model, cell, size);
      group[cell] = row?.throughput_samples_per_s ?? null;
      if (row && group.displays) group.displays[cell] = row.display.throughput_samples_per_s;
      if (row?.batch_not_equivalent && group.markers) {
        group.markers[cell] = {
          symbol: NOT_EQUIVALENT,
          note: "a different compiled computation from batch 1 (same accuracy)",
        };
      }
    }
    return group;
  });

  return (
    <>
      <p className="text-sm text-ink-secondary">
        <Term id="throughput">Throughput</Term> in samples per second at each{" "}
        <Term id="batch-size">batch size</Term> (higher is better), from the median p50 of the whole batch, on a{" "}
        <Term id="log-scale">log scale</Term>.
      </p>
      <LatencyChart
        groups={groups}
        series={series}
        unit="samples/s"
        height={340}
        yLabel="throughput, samples/s (log scale)"
        description={`Grouped bar chart of throughput in samples per second for ${model.display_name} at batch sizes ${sizes.join(", ")}, one bar per configuration, on a logarithmic axis. The values are in the table below.`}
      />
      <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
        <table className={`${TABLE} min-w-[40rem]`}>
          <caption className="sr-only">Latency and throughput of {model.display_name} per configuration and batch size</caption>
          <thead>
            <tr className="border-b border-hairline text-left text-ink-secondary">
              <th scope="col" className={TH}>
                Configuration
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Batch
              </th>
              <th scope="col" className={`${TH} text-right`}>
                p50 per batch, ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Per sample, ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Throughput, samples/s
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.cell}-${r.batch}`} className="border-b border-hairline last:border-b-0">
                <th scope="row" className={`${TD} text-left font-medium whitespace-nowrap`}>
                  <Swatch cell={r.cell} />
                  {cellName(meta, r.cell)}
                </th>
                <td className={`${TD} text-right`}>{r.batch}</td>
                <td className={`${TD} text-right`} title={`range across repetitions: ${range(r.p50_ms)}`}>
                  {exact(r.p50_ms.median)}
                </td>
                <td className={`${TD} text-right`}>{exact(r.per_sample_ms)}</td>
                <td className={`${TD} text-right whitespace-nowrap`} title={exact(r.throughput_samples_per_s)}>
                  {r.display.throughput_samples_per_s}
                  <span className="inline-block w-4 text-left">
                    {r.batch_not_equivalent ? ` ${NOT_EQUIVALENT}` : r.batch_rounding_only ? ` ${ROUNDING_ONLY}` : ""}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex flex-col gap-1 text-xs text-ink-secondary">
        {anyNotEquivalent && (
          <p>
            {NOT_EQUIVALENT} <Term id="batch-equivalence">Not equivalent to batch 1</Term>: the NPU compiles this batch size into a different computation,
            so its outputs differ slightly from batch 1 while its accuracy is the same (
            <a href={docUrl("npu.md#batch-size-and-int8-outputs")} className="text-accent hover:text-accent-hover hover:underline">
              why
            </a>
            ).
          </p>
        )}
        {anyRounding && (
          <p>{ROUNDING_ONLY} Outputs differ from batch 1 in the last bits only; predictions are the same.</p>
        )}
      </div>
      {finalization && (
        <p className="text-sm leading-relaxed">
          With <Term id="finalization-mode">graph finalization mode</Term> 1, NPU INT8 at batch {finalization.batch} computes the same outputs as batch 1,
          at a cost of {finalization.display.cost_ratio} in p50 ({exact(finalization.default.p50_ms.median)} ms →{" "}
          {exact(finalization.mode_1.p50_ms.median)} ms per batch). The{" "}
          <Link href="/variants/#finalization" className="text-accent hover:text-accent-hover hover:underline">
            Graph Variants page
          </Link>{" "}
          covers it in detail.
        </p>
      )}
    </>
  );
}

// ---------------------------------------------------------------- initialization

function InitValue({ value, display }: { value: InitSpread | null; display: string | null }) {
  if (!value) return <span className="text-ink-secondary">–</span>;
  return (
    <span
      title={`range across repetitions: ${range(value)}; single trials ${range({ ...value, min: value.trial_min, max: value.trial_max })}`}
    >
      {display?.replace(/ ms$/, "") ?? millis(value.median)}
      <span className="block text-xs text-ink-secondary">
        {millis(value.min)}–{millis(value.max)}
      </span>
    </span>
  );
}

function Initialization({ model, init, meta }: { model: ModelInfo; init: InitData; meta: MetaData }) {
  const starts: NpuStart[] = ["cold", "cached"];
  const cpuCells: Cell[] = ["cpu_fp32", "cpu_int8"];
  const hasBreakEven = starts.some((s) => cpuCells.some((c) => breakEven(init, model.model, s, c)));
  const set = meta.sets.init;
  return (
    <>
      <p className="text-sm text-ink-secondary">
        Time to create an inference <Term id="session">session</Term> at batch 1, in milliseconds: the median of{" "}
        {meta.repetitions} repetitions ({set.trials} trials each) with their range below it. On the NPU,{" "}
        <Term id="cold-init">cold</Term> compiles the model, <Term id="context-build">context build</Term> also
        writes the compiled graph as an EP context, and <Term id="cached-init">cached</Term> loads that context. A CPU
        session is always created from the model.
      </p>
      <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
        <table className={`${TABLE} min-w-[36rem]`}>
          <caption className="sr-only">Session initialization times of {model.display_name} in milliseconds</caption>
          <thead>
            <tr className="border-b border-hairline text-left text-ink-secondary">
              <th scope="col" className={TH}>
                Configuration
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Cold, ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Context build, ms
              </th>
              <th scope="col" className={`${TH} text-right`}>
                Cached, ms
              </th>
            </tr>
          </thead>
          <tbody>
            {CELLS.map((cell) => {
              const row = initRow(init, model.model, cell);
              if (!row) return null;
              return (
                <tr key={cell} className="border-b border-hairline align-top last:border-b-0">
                  <th scope="row" className={`${TD} text-left font-medium whitespace-nowrap`}>
                    <Swatch cell={cell} />
                    {cellName(meta, cell)}
                  </th>
                  <td className={`${TD} text-right`}>
                    <InitValue value={row.cold_ms} display={row.display.cold_ms} />
                  </td>
                  <td className={`${TD} text-right`}>
                    <InitValue value={row.context_build_ms} display={row.display.context_build_ms} />
                  </td>
                  <td className={`${TD} text-right`}>
                    <InitValue value={row.cached_ms} display={row.display.cached_ms} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {hasBreakEven && (
        <>
          <h3 className="mt-2 font-semibold">
            <Term id="break-even">Break-even</Term>
          </h3>
          <p className="text-sm text-ink-secondary">
            Batch-1 calls after which an NPU INT8 session, counting its creation, has taken less total time than a CPU
            session created from the model. “Never”: the NPU is not faster per call, so it never catches up.
          </p>
          <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
            <table className={`${TABLE} min-w-[32rem]`}>
              <caption className="sr-only">Break-even call counts of NPU INT8 against the CPU</caption>
              <thead>
                <tr className="border-b border-hairline text-left text-ink-secondary">
                  <th scope="col" className={TH}>
                    NPU INT8 session
                  </th>
                  {cpuCells.map((c) => (
                    <th key={c} scope="col" className={`${TH} text-right`}>
                      vs {cellName(meta, c)}, calls
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {starts.map((s) => (
                  <tr key={s} className="border-b border-hairline last:border-b-0">
                    <th scope="row" className={`${TD} text-left font-medium`}>
                      {NPU_START_LABELS[s]}
                    </th>
                    {cpuCells.map((c) => {
                      const b = breakEven(init, model.model, s, c);
                      return (
                        <td key={c} className={`${TD} text-right`}>
                          {b?.display ?? "n/a"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}

// ---------------------------------------------------------------- spikes

function SpikeTable({
  rows,
  meta,
  caption,
  defineTerms = false,
}: {
  rows: SpikeRow[];
  meta: MetaData;
  caption: string;
  /** Link the column headers to the glossary (on the first table of the page only). */
  defineTerms?: boolean;
}) {
  return (
    <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
      <table className={`${TABLE} min-w-[46rem]`}>
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-hairline text-left text-ink-secondary">
            <th scope="col" className={TH}>
              Configuration
            </th>
            <th scope="col" className={`${TH} text-right`}>
              Batch
            </th>
            <th scope="col" className={TH}>
              {defineTerms ? <Term id="measurement-set">Set</Term> : "Set"}
            </th>
            <th scope="col" className={TH}>
              Flagged
            </th>
            <th scope="col" className={`${TH} text-right`}>
              Spike rate
            </th>
            <th scope="col" className={`${TH} text-right`}>
              Mean shift
            </th>
            <th scope="col" className={`${TH} text-right`}>
              p50, ms
            </th>
            <th scope="col" className={`${TH} text-right`}>
              Mean, ms
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.configuration} className="border-b border-hairline last:border-b-0">
              <th scope="row" className={`${TD} text-left font-medium whitespace-nowrap`}>
                <Swatch cell={r.cell} />
                {cellName(meta, r.cell)}
                <span className="block font-mono text-xs font-normal text-ink-secondary">{r.configuration}</span>
              </th>
              <td className={`${TD} text-right`}>{r.batch}</td>
              <td className={TD}>{r.set}</td>
              <td className={`${TD} whitespace-nowrap`}>
                {r.attempts_flagged > 0 ? (
                  <span className="font-medium">
                    yes, {r.attempts_flagged} of {r.attempts}
                  </span>
                ) : (
                  <span className="text-ink-secondary">no</span>
                )}
              </td>
              <td className={`${TD} text-right`} title={`range: ${exact(r.spike_rate.min)} to ${exact(r.spike_rate.max)}`}>
                {r.display.spike_rate}
              </td>
              <td
                className={`${TD} text-right`}
                title={`range: ${exact(r.mean_shift_ratio.min)} to ${exact(r.mean_shift_ratio.max)}`}
              >
                {r.display.mean_shift_ratio}
              </td>
              <td className={`${TD} text-right`}>{exact(r.p50_ms.median)}</td>
              <td className={`${TD} text-right`}>{exact(r.mean_ms.median)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Spikes({ model, spikes, meta }: { model: ModelInfo; spikes: SpikesData; meta: MetaData }) {
  const rows = spikeRows(spikes, model.model);
  const main = rows.filter((r) => r.main);
  const others = rows.filter((r) => !r.main);
  const flagged = rows.filter((r) => r.attempts_flagged > 0).length;
  return (
    <>
      <p className="text-sm text-ink-secondary">
        A <Term id="latency-spike">spike</Term> is a single <Term id="iteration">iteration</Term> more than twice its{" "}
        <Term id="trial">trial</Term>’s median and at least 0.25 ms above it. A result is
        flagged when spikes make up more than 2% of its iterations or shift its mean by more than 5%. {flagged} of{" "}
        {rows.length} configurations of this model have at least one flagged repetition. Values are medians over the{" "}
        {meta.repetitions} repetitions. The table shows the main configurations: the batch-1 cells and the batch sweep.
      </p>
      <SpikeTable
        rows={main}
        meta={meta}
        caption={`Latency spikes of ${model.display_name}, main configurations`}
        defineTerms
      />
      {others.length > 0 && (
        <details className="group flex flex-col gap-3">
          <summary className="cursor-pointer text-sm font-medium text-accent hover:text-accent-hover hover:underline">
            Show all runs ({rows.length})
          </summary>
          <p className="mt-3 mb-3 text-sm text-ink-secondary">
            The other {others.length} runs of this model: session startup timing (the initialization set, with fewer
            iterations per trial)
            {others.some((r) => r.set === "latency") ? (
              <>
                , the INT8 files with <Term id="external-normalization">external normalization</Term>, and graph
                finalization mode 1 at batch {Math.max(...others.filter((r) => r.set === "latency").map((r) => r.batch))}.
              </>
            ) : (
              "."
            )}
          </p>
          <SpikeTable rows={others} meta={meta} caption={`Latency spikes of ${model.display_name}, other runs`} />
        </details>
      )}
      <p className="text-xs leading-relaxed text-ink-secondary">
        Spikes are reported, never removed: they stay in every published statistic and are never used to exclude
        results. They move the mean and the high percentiles, not the median, which is why p50 is the reported
        statistic. On runs whose median is a few hundredths of a millisecond the rule is very sensitive: one
        iteration of a third of a millisecond is already a spike and a 5% mean shift (
        <a href={docUrl("results.md#variability-and-spikes")} className="text-accent hover:text-accent-hover hover:underline">
          variability and spikes in the results write-up
        </a>
        ).
      </p>
    </>
  );
}

// ---------------------------------------------------------------- takeaways

function Takeaways({
  model,
  headline,
  batch,
  init,
  finalization,
  meta,
}: {
  model: ModelInfo;
  headline: HeadlineData;
  batch: BatchData;
  init: InitData;
  finalization: FinalizationRow | undefined;
  meta: MetaData;
}) {
  const s = modelSpeedups(headline, model.model);
  const p50 = (cell: Cell) => exact(headlineRow(headline, model.model, cell)?.p50_ms.median ?? null);
  const npu = headlineRow(headline, model.model, "npu_int8");
  const notEquivalent = batchRows(batch, model.model).filter((r) => r.batch_not_equivalent);
  const cachedVsFp32 = breakEven(init, model.model, "cached", "cpu_fp32");
  const coldVsFp32 = breakEven(init, model.model, "cold", "cpu_fp32");
  const npuInit = initRow(init, model.model, "npu_int8");
  const cpuInit = initRow(init, model.model, "cpu_fp32");
  const npuFaster = (s?.npu_int8_vs_cpu_fp32 ?? 0) > 1;
  const largest = batchSizes(batch, model.model).at(-1);
  const npuLargest = largest === undefined ? undefined : batchRow(batch, model.model, "npu_int8", largest);
  const cpuLargest = largest === undefined ? undefined : batchRow(batch, model.model, "cpu_fp32", largest);

  if (!npuFaster) {
    return (
      <ul className="flex list-disc flex-col gap-2 pl-5 leading-relaxed">
        <li>
          At batch 1 the NPU does not help this model: NPU INT8 takes {p50("npu_int8")} ms per call against {p50("cpu_fp32")} ms
          for CPU FP32 ({s?.display.npu_int8_vs_cpu_fp32} the CPU’s speed) and {p50("cpu_int8")} ms for CPU INT8.
        </li>
        <li>
          The model is so small that the fixed cost of each call dominates: of the {p50("npu_int8")} ms, the NPU
          itself computes for {exact(npu?.accelerator_ms.median ?? null)} ms; the rest is per-call overhead on the
          host.
        </li>
        {cachedVsFp32?.calls === null && (
          <li>
            Because it is not faster per call, an NPU session never makes up its startup: {npuInit?.display.cold_ms} cold
            or {npuInit?.display.cached_ms} from a cached context, against {cpuInit?.display.cold_ms} for a CPU FP32 session.
          </li>
        )}
        {npuLargest &&
          cpuLargest &&
          npuLargest.throughput_samples_per_s > cpuLargest.throughput_samples_per_s && (
            <li>
              Larger batches spread the per-call cost over more samples: at batch {largest}, NPU INT8 processes{" "}
              {npuLargest.display.throughput_samples_per_s} samples/s against{" "}
              {cpuLargest.display.throughput_samples_per_s} for CPU FP32.
            </li>
          )}
      </ul>
    );
  }

  return (
    <ul className="flex list-disc flex-col gap-2 pl-5 leading-relaxed">
      <li>
        At batch 1, NPU INT8 is {s?.display.npu_int8_vs_cpu_fp32} faster than CPU FP32 ({p50("npu_int8")} ms against{" "}
        {p50("cpu_fp32")} ms) and {s?.display.npu_int8_vs_cpu_int8} faster than CPU INT8 ({p50("cpu_int8")} ms).
      </li>
      <li>
        <Term id="npu-fp16">NPU FP16</Term>, the FP32 model computed in FP16 on the NPU, takes {p50("npu_fp16")} ms:{" "}
        {s?.display.npu_fp16_vs_cpu_fp32} faster than CPU FP32. The NPU has no FP32 arithmetic, so this is not an FP32
        result.
      </li>
      {notEquivalent.length > 0 && (
        <li>
          {notEquivalent.map((r) => `${cellName(meta, r.cell)} at batch ${r.batch}`).join(", ")}{" "}
          {notEquivalent.length === 1 ? "computes" : "compute"} slightly different outputs than batch 1, with the same
          accuracy
          {finalization && <>; graph finalization mode 1 restores the batch-1 outputs at a cost of {finalization.display.cost_ratio} in p50</>}.
        </li>
      )}
      {cachedVsFp32 && coldVsFp32 && (
        <li>
          Counting session startup, an NPU INT8 session loaded from a cached EP context is ahead of CPU FP32 after{" "}
          {cachedVsFp32.display} calls; compiled from the model, after {coldVsFp32.display} calls.
        </li>
      )}
    </ul>
  );
}

// ---------------------------------------------------------------- summary

const TASK_PLAIN: Record<ModelInfo["task"], string> = {
  image_classification: "names what a photo shows",
  anomaly_detection: "flags unusual stretches of a temperature series",
};

function Summary({
  model,
  headline,
  batch,
  init,
}: {
  model: ModelInfo;
  headline: HeadlineData;
  batch: BatchData;
  init: InitData;
}) {
  const s = modelSpeedups(headline, model.model);
  const npuFaster = (s?.npu_int8_vs_cpu_fp32 ?? 0) > 1;
  const cached = breakEven(init, model.model, "cached", "cpu_fp32");
  const largest = batchSizes(batch, model.model).at(-1);
  const npuLargest = largest === undefined ? undefined : batchRow(batch, model.model, "npu_int8", largest);
  const cpuLargest = largest === undefined ? undefined : batchRow(batch, model.model, "cpu_fp32", largest);
  const batchesHelp =
    npuLargest !== undefined &&
    cpuLargest !== undefined &&
    npuLargest.throughput_samples_per_s > cpuLargest.throughput_samples_per_s;
  return (
    <PlainEnglish>
      {model.task === "anomaly_detection" && "The "}
      <Term id={MODEL_TERMS[model.model]}>{model.display_name}</Term> is{" "}
      {/^[aeiou]/i.test(TASK_LABELS[model.task]) ? "an " : "a "}
      <Term id={TASK_TERMS[model.task]}>{TASK_LABELS[model.task].toLowerCase()}</Term>: it {TASK_PLAIN[model.task]}.{" "}
      {npuFaster ? (
        <>
          Run as a compact <Term id="int8">INT8</Term> model on the <Term id="npu">NPU</Term>, each call is{" "}
          {s?.display.npu_int8_vs_cpu_fp32} faster than the original <Term id="fp32">FP32</Term> model on the{" "}
          <Term id="cpu">CPU</Term>
          {cached?.display && cached.calls !== null && (
            <>; the NPU takes longer to start, but once its compiled model is cached it is ahead after {cached.display}{" "}
            calls</>
          )}
          .
        </>
      ) : (
        <>
          On the <Term id="npu">NPU</Term>, as an <Term id="int8">INT8</Term> model, it runs one call at{" "}
          {s?.display.npu_int8_vs_cpu_fp32} the speed of the <Term id="fp32">FP32</Term> model on the{" "}
          <Term id="cpu">CPU</Term>: the model is so small that the fixed{" "}
          <Term id="per-call-overhead">cost of each NPU call</Term> outweighs its arithmetic.
          {batchesHelp && <> Only when many windows are processed per call does the NPU pull ahead.</>}
        </>
      )}
    </PlainEnglish>
  );
}

// ---------------------------------------------------------------- page

export default async function ModelPage({ params }: { params: Params }) {
  const { id } = await params;
  const meta = getMeta();
  const model = modelInfo(meta, id);
  if (!model) notFound();
  const headline = getHeadline();
  const batch = getBatch();
  const init = getInit();
  const spikes = getSpikes();
  const finalization = finalizationRow(getFinalization(), model.model);

  return (
    <div className="flex flex-col gap-10">
      <section className="flex max-w-3xl flex-col gap-3">
        <p className="text-sm">
          <Link href="/models/" className="text-accent hover:text-accent-hover hover:underline">
            Models
          </Link>{" "}
          <span className="text-ink-secondary">/</span>
        </p>
        <h1 className="text-3xl font-semibold tracking-tight">{model.display_name}</h1>
        <Summary model={model} headline={headline} batch={batch} init={init} />
        <p className="text-ink-secondary">{TASK_LABELS[model.task]}</p>
        <dl className="tabular grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
          {model.inputs.map((t) => (
            <div key={`in-${t.name}`} className="contents">
              <dt className="text-ink-secondary">Input</dt>
              <dd>
                <span className="font-mono">{t.name}</span> {t.dtype}, {shapeText(t.shape)} (batch 1)
              </dd>
            </div>
          ))}
          {model.outputs.map((t) => (
            <div key={`out-${t.name}`} className="contents">
              <dt className="text-ink-secondary">Output</dt>
              <dd>
                <span className="font-mono">{t.name}</span> {t.dtype}, {shapeText(t.shape)}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      <Section id="takeaways" title="What the data shows">
        <div className="max-w-3xl">
          <Takeaways
            model={model}
            headline={headline}
            batch={batch}
            init={init}
            finalization={finalization}
            meta={meta}
          />
        </div>
      </Section>

      <Section id="latency" title="Latency at batch 1">
        <LatencyMatrix model={model} headline={headline} meta={meta} />
      </Section>

      <Section id="batch" title="Batch sizes">
        <BatchSweep model={model} batch={batch} finalization={finalization} meta={meta} />
      </Section>

      <Section id="initialization" title="Session initialization">
        <Initialization model={model} init={init} meta={meta} />
      </Section>

      <Section id="spikes" title="Latency spikes">
        <Spikes model={model} spikes={spikes} meta={meta} />
      </Section>
    </div>
  );
}
