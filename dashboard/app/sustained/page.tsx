import type { Metadata } from "next";
import Link from "next/link";

import { PlainEnglish } from "@/components/PlainEnglish";
import { RunLegend, SustainedChart, type SustainedLine } from "@/components/SustainedChart";
import { Term } from "@/components/Term";
import { cellColor } from "@/lib/colors";
import {
  cellName,
  getMeta,
  getSustained,
  modelName,
  sustainedSummary,
  type MetaData,
  type Provider,
  type SustainedData,
  type SustainedRow,
} from "@/lib/data";
import { docUrl } from "@/lib/site";

export function generateMetadata(): Metadata {
  const meta = getMeta();
  const sustained = getSustained();
  const models = [...new Set(sustained.rows.map((r) => modelName(meta, r.model)))].join(", ");
  return {
    title: "Sustained load",
    description:
      `${models} run continuously on the CPU and the NPU of a ${meta.display.processor}: how latency changes over ` +
      `minutes, why, and how the benchmark keeps it out of the burst-latency results.`,
  };
}

const PROVIDERS: Provider[] = ["cpu", "npu"];
const TABLE = "tabular w-full border-collapse text-sm";
const TH = "px-3 py-2 font-medium";
const TD = "px-3 py-2";

/** What each suite of the published dataset is called on this page. */
const RUN_NAMES: Record<string, string> = { full: "Full run", full_topup: "Top-up run" };

function runName(suiteName: string): string {
  return RUN_NAMES[suiteName] ?? suiteName;
}

function Section({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-heading`} className="flex scroll-mt-20 flex-col gap-3">
      <h2 id={`${id}-heading`} className="text-xl font-semibold tracking-tight">
        {title}
      </h2>
      {children}
    </section>
  );
}

function DocLink({ page, children }: { page: string; children: React.ReactNode }) {
  return (
    <a href={docUrl(page)} className="text-accent hover:underline">
      {children}
    </a>
  );
}

function legs(sustained: SustainedData, provider: Provider): SustainedRow[] {
  return sustained.rows.filter((r) => r.provider === provider);
}

/**
 * Axis layout only: both processors' value axes span the same range relative to their
 * own first window (from 5% below the lowest first window to `top` times it), so a rise
 * of a given percentage has the same height in both panels.
 */
function valueAxis(rows: SustainedRow[], top: number): { domain: [number, number]; ticks: number[] } {
  const first = Math.min(...rows.map((r) => r.first_window_p50_ms));
  const ticks = [0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3].filter((f) => f <= top + 1e-9).map((f) => f * first);
  return { domain: [0.95 * first, top * first], ticks };
}

function Charts({ meta, sustained }: { meta: MetaData; sustained: SustainedData }) {
  const longest = Math.max(...sustained.rows.flatMap((r) => r.windows.map((w) => w.end_s)));
  const step = sustained.rows[0]?.window_s ?? longest;
  const timeTicks = Array.from({ length: Math.round(longest / step) + 1 }, (_, i) => i * step);
  const peak = Math.max(
    ...sustained.rows.flatMap((r) => {
      const first = Math.min(...legs(sustained, r.provider).map((l) => l.first_window_p50_ms));
      return r.windows.map((w) => w.p50_ms / first);
    }),
  );
  const top = Math.ceil((peak + 0.01) * 20) / 20;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      {PROVIDERS.map((provider) => {
        const rows = legs(sustained, provider);
        const leg = rows[0];
        if (!leg) return null;
        const axis = valueAxis(rows, top);
        const lines: SustainedLine[] = rows.map((r) => ({
          name: runName(r.suite_name),
          drift: r.display.drift_ratio,
          points: r.windows.map((w) => ({ end_s: w.end_s, p50_ms: w.p50_ms, time: w.display.time, p50: w.display.p50_ms })),
        }));
        return (
          <figure key={provider} className="flex min-w-0 flex-col gap-2">
            <figcaption className="font-medium">
              <span
                aria-hidden="true"
                className="mr-1.5 inline-block size-2.5 rounded-sm align-middle"
                style={{ background: cellColor(leg.cell) }}
              />
              {modelName(meta, leg.model)}, {cellName(meta, leg.cell)}, {leg.display.duration}
            </figcaption>
            <RunLegend cell={leg.cell} lines={lines} />
            <SustainedChart
              cell={leg.cell}
              lines={lines}
              timeTicks={timeTicks}
              yDomain={axis.domain}
              yTicks={axis.ticks}
              description={`${modelName(meta, leg.model)}, ${cellName(meta, leg.cell)}, p50 latency per ${leg.display.window} window. ${rows
                .map((r) => `${runName(r.suite_name)}: ${r.windows.map((w) => w.display.p50_ms).join(", ")}`)
                .join(". ")}.`}
            />
          </figure>
        );
      })}
    </div>
  );
}

export default function SustainedPage() {
  const meta = getMeta();
  const sustained = getSustained();
  const cpu = sustainedSummary(sustained, "cpu");
  const npu = sustainedSummary(sustained, "npu");
  const cpuLeg = legs(sustained, "cpu")[0];
  const npuLeg = legs(sustained, "npu")[0];
  const model = cpuLeg ? modelName(meta, cpuLeg.model) : "";
  const { thermal } = sustained;

  return (
    <div className="flex flex-col gap-10">
      <section className="flex flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">Sustained load</h1>
        <PlainEnglish>
          This page shows what happens when a model runs without a break for minutes. {model} got slower on the CPU as
          time went on (the last recorded half minute against the first: {cpu?.display.drift_ratio}), while on the NPU it stayed
          almost the same ({npu?.display.drift_ratio}).
        </PlainEnglish>
      </section>

      <Section id="burst" title="Burst vs sustained">
        <p className="leading-relaxed">
          The main results on this site are <Term id="burst-latency">burst latency</Term>: each measurement starts after
          an idle pause, from a machine checked to be cooled down and recovered. Real applications may instead run a
          model continuously for minutes. That is <Term id="sustained-load">sustained load</Term>, and it answers a
          different question: how latency holds up, not how fast a rested machine is.
        </p>
        <p className="leading-relaxed">
          The two are measured separately because mixing them would make the published numbers depend on how hot the
          device happened to be when each one was taken. The change under continuous load is recorded as a fact about
          the device; it never decides whether a result is published (
          <DocLink page="methodology.md#burst-vs-sustained-latency">methodology</DocLink>).
        </p>
      </Section>

      <Section id="results" title="What happened">
        <p className="leading-relaxed">
          Before each of the two benchmark runs behind this site, {model} ran continuously: {cpuLeg?.display.duration}{" "}
          on the <Term id="cpu">CPU</Term> with the <Term id="fp32">FP32</Term> model, then {npuLeg?.display.duration}{" "}
          on the <Term id="npu">NPU</Term> with the <Term id="int8">INT8</Term> model. Each point below is the{" "}
          <Term id="p50">p50</Term> latency of one {cpuLeg?.display.window} window.
        </p>
        <Charts meta={meta} sustained={sustained} />
        <p className="text-xs text-ink-secondary">
          The two panels have different millisecond scales, but both axes cover the same range relative to their first
          window, so the same percentage rise looks the same. The axes do not start at zero. Window times count the
          time spent inside model calls; an incomplete last window is not recorded.
        </p>
        <div className="overflow-x-auto rounded-lg border border-hairline bg-surface">
          <table className={TABLE}>
            <caption className="sr-only">First and last window of each continuous run</caption>
            <thead>
              <tr className="border-b border-hairline text-left">
                <th scope="col" className={TH}>
                  Configuration, run
                </th>
                <th scope="col" className={`${TH} text-right`}>
                  Change
                </th>
                <th scope="col" className={`${TH} text-right`}>
                  First window p50
                </th>
                <th scope="col" className={`${TH} text-right`}>
                  Last window p50
                </th>
              </tr>
            </thead>
            <tbody>
              {PROVIDERS.flatMap((p) => legs(sustained, p)).map((row) => (
                <tr key={`${row.suite}-${row.label}`} className="border-b border-hairline last:border-0">
                  <td className={TD}>
                    <span className="whitespace-nowrap">{cellName(meta, row.cell)}</span>
                    <span className="block text-xs whitespace-nowrap text-ink-secondary">{runName(row.suite_name)}</span>
                  </td>
                  <td className={`${TD} text-right font-medium`}>{row.display.drift_ratio}</td>
                  <td className={`${TD} text-right whitespace-nowrap`}>{row.display.first_window_p50_ms}</td>
                  <td className={`${TD} text-right whitespace-nowrap`}>{row.display.last_window_p50_ms}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section id="why" title="Why the CPU slows down">
        <p className="leading-relaxed">
          The most likely explanation is <Term id="throttling">throttling</Term>: when a chip heats up, the system lowers
          its <Term id="clock-speed">clock speed</Term> to stay within temperature and power limits. It is the{" "}
          <Term id="frequency-scaling">dynamic frequency scaling</Term> of a computer architecture course: the same
          instructions, fewer cycles per second, so each call takes longer.
        </p>
        <p className="leading-relaxed">
          That cause is not proven here. What the data shows is the CPU’s latency rising steadily, window after window,
          in both runs. Temperatures and clock speeds were not recorded, so the measurements cannot confirm why. The
          NPU was also run for less time ({npuLeg?.display.duration} against {cpuLeg?.display.duration}), so its flat
          line says nothing about longer runs.
        </p>
      </Section>

      <Section id="protection" title="How the benchmark protects against this">
        <ul className="flex list-disc flex-col gap-2 pl-5 leading-relaxed">
          <li>
            A <Term id="thermal-probe">thermal probe</Term>, a short fixed workload on the CPU, sets a baseline at the
            start, before anything heats the machine. After the continuous runs, the benchmark waits until the probe{" "}
            <Term id="thermal-recovery">recovers</Term> to that baseline before timing anything.
          </li>
          <li>
            During a long suite the probe repeats between runs. A run that started while the machine had not recovered
            is not published.
          </li>
          <li>
            The tolerance is one-sided: a probe fails only if it is more than {thermal.display.tolerance_ratio}{" "}
            <em>slower</em> than the baseline. Heat only makes a machine slower, so a faster probe is no sign of a hot
            one.
          </li>
          {thermal.display.final_faster && (
            <li>
              The first CPU probe of a session was slower than later ones: in both runs, the probe after the last
              measurement was {thermal.display.final_faster} faster than the baseline (
              {thermal.suites.map((s, i) => (
                <span key={s.suite}>
                  {i > 0 && "; "}
                  {runName(s.suite_name).toLowerCase()} {s.display.baseline_p50_ms} then {s.display.final_p50_ms}
                </span>
              ))}
              ). The cause is unconfirmed.
            </li>
          )}
        </ul>
        <p className="text-sm text-ink-secondary">
          More on the thermal checks:{" "}
          <Link href="/methodology/#heat" className="text-accent hover:underline">
            Methodology page
          </Link>
          .
        </p>
      </Section>

      <Section id="meaning" title="What it means">
        <p className="leading-relaxed">
          For continuous work, the NPU’s speed was more predictable: its latency at the end was close to its latency at
          the start, while the CPU’s was not. A CPU workload that runs for minutes can be slower than the burst numbers
          on the model pages. This adds to the “the work is sustained” point in the{" "}
          <Link href="/start/#verdict-heading" className="text-accent hover:underline">
            CPU or NPU verdict
          </Link>
          .
        </p>
        <p className="leading-relaxed">
          This is one model on one device, a {meta.display.summary}, for a few minutes at a time. Other laptops, with
          different cooling, firmware and power limits, and longer runs may behave differently.
        </p>
      </Section>
    </div>
  );
}
