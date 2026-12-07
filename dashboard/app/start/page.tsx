import type { Metadata } from "next";
import Link from "next/link";

import { LatencyChart, type ChartGroup, type ChartSeries } from "@/components/LatencyChart";
import { PlainEnglish } from "@/components/PlainEnglish";
import { Term } from "@/components/Term";
import { Verdict } from "@/components/Verdict";
import {
  CELLS,
  accuracySummary,
  cellName,
  evaluationSet,
  getAccuracy,
  getHeadline,
  getMeta,
  headlineModels,
  headlineRow,
  modelName,
  shapeText,
  type MetaData,
} from "@/lib/data";
import { glossaryEntry } from "@/lib/glossary";
import { MODEL_TERMS, TASK_LABELS, TASK_TERMS } from "@/lib/labels";
import { REPO_URL } from "@/lib/site";

export const metadata: Metadata = {
  alternates: { canonical: "/start/" },
  title: "Start here",
  description:
    "A plain-English walkthrough of EdgeBench: what it measures, the four models, how a laptop’s CPU and NPU differ, " +
    "why number precision matters, how the measurements were made, and when each processor wins.",
};

function Section({
  id,
  step,
  title,
  children,
}: {
  id: string;
  step: number;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} aria-labelledby={`${id}-heading`} className="flex max-w-3xl scroll-mt-20 flex-col gap-3">
      <h2 id={`${id}-heading`} className="flex items-baseline gap-3 text-xl font-semibold tracking-tight">
        <span aria-hidden="true" className="font-mono text-base text-ink-secondary">
          {step}
        </span>
        {title}
      </h2>
      {children}
    </section>
  );
}

/** One row of the bit diagram: a bar of bits, split into labelled fields. */
interface BitField {
  name: string;
  bits: number;
  fill: string;
  opacity: number;
}

const BAR = 28; // bar height, px
const WIDEST = 32; // bits in the widest format: every bar is drawn to this scale

const SIGN: Omit<BitField, "bits"> = { name: "sign", fill: "var(--ink)", opacity: 0.85 };
const EXPONENT: Omit<BitField, "bits"> = { name: "exponent", fill: "var(--accent-fill)", opacity: 1 };
const MANTISSA: Omit<BitField, "bits"> = { name: "mantissa", fill: "var(--accent-fill)", opacity: 0.4 };
const INTEGER: Omit<BitField, "bits"> = { name: "integer", fill: "var(--ink-secondary)", opacity: 0.55 };

/** Bit layouts of the three formats (IEEE 754 binary32 and binary16; an 8-bit integer). */
const FORMATS: { format: string; fields: BitField[]; caption: string }[] = [
  {
    format: "FP32",
    fields: [
      { ...SIGN, bits: 1 },
      { ...EXPONENT, bits: 8 },
      { ...MANTISSA, bits: 23 },
    ],
    caption: "1 sign + 8 exponent + 23 mantissa = 32 bits",
  },
  {
    format: "FP16",
    fields: [
      { ...SIGN, bits: 1 },
      { ...EXPONENT, bits: 5 },
      { ...MANTISSA, bits: 10 },
    ],
    caption: "1 sign + 5 exponent + 10 mantissa = 16 bits",
  },
  {
    format: "INT8",
    fields: [{ ...INTEGER, bits: 8 }],
    caption: "8-bit whole number, multiplied by a shared scale factor",
  },
];

function bitsLabel(format: string, fields: BitField[]): string {
  const total = fields.reduce((n, f) => n + f.bits, 0);
  const parts = fields.map((f) => `${f.bits} ${f.name} bit${f.bits === 1 ? "" : "s"}`);
  return `${format}, ${total} bits: ${parts.join(", ")}`;
}

/**
 * The three number formats drawn to one scale, one square per bit. Each bar is an SVG with its own
 * text alternative; the format names and captions are page text, so they stay readable at any width.
 */
function PrecisionDiagram() {
  return (
    <figure className="flex max-w-2xl flex-col gap-4">
      {FORMATS.map(({ format, fields, caption }) => {
        const total = fields.reduce((n, f) => n + f.bits, 0);
        let start = 0;
        return (
          <div key={format} className="grid grid-cols-[3.25rem_1fr] items-center gap-x-3 gap-y-1">
            <span className="font-semibold">{format}</span>
            <svg
              role="img"
              aria-label={bitsLabel(format, fields)}
              viewBox={`0 0 ${total} 1`}
              preserveAspectRatio="none"
              height={BAR}
              style={{ width: `${(total / WIDEST) * 100}%` }}
            >
              {fields.map((field) => {
                const first = start;
                start += field.bits;
                return Array.from({ length: field.bits }, (_, i) => (
                  <rect
                    key={`${field.name}-${i}`}
                    x={first + i}
                    y={0}
                    width={1}
                    height={1}
                    fill={field.fill}
                    fillOpacity={field.opacity}
                    stroke="var(--surface)"
                    strokeWidth={1.5}
                    vectorEffect="non-scaling-stroke"
                  />
                ));
              })}
            </svg>
            <span className="col-start-2 text-sm text-ink-secondary">{caption}</span>
          </div>
        );
      })}
      <figcaption className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-secondary">
        {[SIGN, EXPONENT, MANTISSA, INTEGER].map((field) => (
          <span key={field.name} className="inline-flex items-center gap-1.5">
            <svg aria-hidden="true" width="12" height="12" viewBox="0 0 12 12">
              <rect width="12" height="12" fill={field.fill} fillOpacity={field.opacity} />
            </svg>
            {field.name}
          </span>
        ))}
        <span>One square = one bit, same scale for all three formats.</span>
      </figcaption>
    </figure>
  );
}

function Models({ meta }: { meta: MetaData }) {
  const accuracy = getAccuracy();
  const images = evaluationSet(accuracy, "classification");
  const windows = evaluationSet(accuracy, "anomaly_detection");
  const definedTasks = new Set<string>();
  return (
    <>
      <p className="leading-relaxed">
        A <Term id="model">model</Term> is a trained neural network: a fixed sequence of arithmetic layers plus the
        numbers (weights) learned during training. Running it on an input to get an answer is called{" "}
        <Term id="inference">inference</Term>. EdgeBench times inference for four models; their input is a{" "}
        <Term id="tensor">tensor</Term>, a block of numbers with a fixed shape.
      </p>
      <ul className="flex flex-col gap-3">
        {meta.models.map((m) => {
          const firstOfTask = !definedTasks.has(m.task);
          definedTasks.add(m.task);
          const input = m.inputs[0];
          return (
            <li key={m.model} className="rounded-md border border-hairline bg-surface px-4 py-3 leading-relaxed">
              <Link href={`/models/${m.model}/`} className="font-semibold text-accent hover:text-accent-hover hover:underline">
                {m.display_name}
              </Link>{" "}
              <span className="text-sm text-ink-secondary">
                (
                {firstOfTask ? (
                  <Term id={TASK_TERMS[m.task]}>{TASK_LABELS[m.task].toLowerCase()}</Term>
                ) : (
                  TASK_LABELS[m.task].toLowerCase()
                )}
                {input && (
                  <>
                    , input <span className="font-mono">{shapeText(input.shape)}</span>
                  </>
                )}
                )
              </span>
              : {glossaryEntry(MODEL_TERMS[m.model]).short}
            </li>
          );
        })}
      </ul>
      {images && windows && (
        <p className="text-sm leading-relaxed text-ink-secondary">
          The image models are checked for accuracy on {images.display} from{" "}
          <Term id="imagenetv2">ImageNetV2</Term>; the autoencoder on {windows.display} of a machine’s temperature
          readings from <Term id="nab">NAB</Term>.
        </p>
      )}
    </>
  );
}

export default function StartHere() {
  const meta = getMeta();
  const headline = getHeadline();
  const accuracy = getAccuracy();
  const vsFp32 = headline.speedup_ranges.find((r) => r.speedup === "npu_int8_vs_cpu_fp32");
  const quantized = accuracySummary(accuracy, "cpu_int8_vs_cpu_fp32");
  const onNpu = accuracySummary(accuracy, "npu_int8_vs_cpu_int8");
  const images = evaluationSet(accuracy, "classification");
  const latency = meta.sets.latency;

  const series: ChartSeries[] = CELLS.map((cell) => ({ cell, name: cellName(meta, cell) }));
  const groups: ChartGroup[] = headlineModels(headline).map((model) => {
    const group: ChartGroup = { label: modelName(meta, model) };
    for (const cell of CELLS) group[cell] = headlineRow(headline, model, cell)?.p50_ms.median ?? null;
    return group;
  });

  return (
    <div className="flex flex-col gap-12">
      <section className="flex max-w-3xl flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">Start here</h1>
        <PlainEnglish>
          This page explains, step by step and without assuming any machine-learning background, what EdgeBench
          measures and how to read its results. The short version: on this laptop the <Term id="npu">NPU</Term>, a
          processor built for neural networks, runs the image models
          {vsFp32 ? ` ${vsFp32.display}` : ""} faster than the <Term id="cpu">CPU</Term>, but the CPU still wins for
          tiny models and for programs that only make a few calls.
        </PlainEnglish>
      </section>

      <Section id="what" step={1} title="What EdgeBench is">
        <p className="leading-relaxed">
          EdgeBench is an open-source benchmark for Windows laptops with a Qualcomm{" "}
          <Term id="snapdragon">Snapdragon</Term> chip. It runs the same machine-learning models on the laptop’s CPU and
          on its NPU, through <Term id="onnx-runtime">ONNX Runtime</Term>, and measures how long each one takes. The
          measurements here come from a {meta.display.summary}.
        </p>
        <p className="leading-relaxed">
          Every number on this site is produced the same way, from the same model files, and the code, the models’
          recipes and every raw measurement are public on{" "}
          <a href={REPO_URL} className="text-accent hover:text-accent-hover hover:underline">
            GitHub
          </a>
          , so anyone can check or rerun them.
        </p>
      </Section>

      <Section id="models" step={2} title="Models and inference">
        <Models meta={meta} />
      </Section>

      <Section id="processors" step={3} title="CPU vs NPU">
        <p className="leading-relaxed">
          The <span className="font-semibold">CPU</span> is the laptop’s general-purpose processor, the {meta.display.processor}. It
          runs everything: the operating system, the browser, and here the model, using {latency.threads} of its cores (
          <Term id="cpu-threads">CPU threads</Term>). It can compute in full <Term id="fp32">FP32</Term> precision.
        </p>
        <p className="leading-relaxed">
          The <span className="font-semibold">NPU</span> is a separate processor on the same chip, Qualcomm’s{" "}
          <Term id="hexagon-htp">Hexagon HTP</Term>
          {meta.qnn.htp_arch ? ` (architecture ${meta.qnn.htp_arch})` : ""}. It is built to do the multiply-and-add
          arithmetic of neural networks on many values at once, in low precision. ONNX Runtime reaches it through
          Qualcomm’s <Term id="qnn">QNN</Term> <Term id="execution-provider">execution provider</Term>. It computes in{" "}
          <Term id="int8">INT8</Term> or <Term id="fp16">FP16</Term>, not FP32: an FP32 model on the NPU is computed in
          FP16 (<Term id="npu-fp16">NPU FP16</Term>).
        </p>
        <p className="leading-relaxed">
          The NPU is a coprocessor, much like a graphics card: the CPU prepares each call, hands the input over and
          collects the result. That hand-over costs roughly the same for every call, whatever the model (the{" "}
          <Term id="per-call-overhead">per-call overhead</Term>). Every NPU result on this site ran the whole model on the
          NPU; a run that could not would have stopped with an error rather than quietly moving parts of the model back
          to the CPU.
        </p>
      </Section>

      <Section id="precision" step={4} title="Why number precision matters">
        <p className="leading-relaxed">
          Models are trained with <Term id="floating-point">floating-point</Term> numbers. FP32 uses 32 bits per number;
          FP16 uses 16, with fewer bits for the scale (<Term id="exponent">exponent</Term>) and for the digits (
          <Term id="mantissa">mantissa</Term>). INT8 stores each number as an 8-bit whole number plus a scale factor
          shared by many values; converting a trained model to it is called{" "}
          <Term id="quantization">quantization</Term>.
        </p>
        <PrecisionDiagram />
        <p className="leading-relaxed">
          Smaller numbers mean less data to move and simpler arithmetic, which is exactly what the NPU is built for. The
          price is precision: an INT8 model is a close approximation of the original, not a copy.
          {quantized && images && (
            <>
              {" "}
              Measured on {images.display}, quantizing the image models to INT8 changed their{" "}
              <Term id="top-1">top-1 accuracy</Term> by {quantized.display.top1_delta.replace(/ points$/, "")}{" "}
              <Term id="percentage-point">points</Term> on the CPU
              {onNpu && <>, and running the INT8 model on the NPU instead of the CPU changed it by {onNpu.display.top1_delta}</>}
              .{" "}
              {quantized.significant_count + (onNpu?.significant_count ?? 0) === 0 && (
                <>
                  None of these differences is <Term id="statistical-significance">statistically significant</Term>.{" "}
                </>
              )}
            </>
          )}{" "}
          <Link href="/accuracy/" className="text-accent hover:text-accent-hover hover:underline">
            See accuracy vs speed
          </Link>
          .
        </p>
      </Section>

      <Section id="method" step={5} title="How we measured">
        <p className="leading-relaxed">
          Each configuration (one model, one processor, one precision) was run by the same benchmarking tool, which
          creates a <Term id="session">session</Term>, warms it up, times many calls, and checks where the model actually ran. The runs were
          spread out and interleaved, so that a slow moment of the machine does not land on one configuration only.
        </p>
        <ul className="flex list-disc flex-col gap-1.5 pl-5 leading-relaxed">
          <li>
            Only the model’s own work is timed: {meta.latency_scope}. Turning a photo into the model’s input is not
            included.
          </li>
          <li>
            Each <Term id="latency">latency</Term> is a <Term id="p50">median (p50)</Term>: {latency.iterations} timed
            calls in each of {latency.trials} <Term id="trial">trials</Term>, after {latency.warmup} untimed <Term id="warm-up">warm-up</Term>
            calls, and the whole run repeated {meta.repetitions} times.
          </li>
          <li>
            The laptop was {meta.power.source === "ac" ? "plugged in" : `on ${meta.power.source} power`}, in the Windows
            power mode “{meta.power.power_mode}”, with background activity checked before and during every run.
          </li>
          <li>Starting a session (loading and preparing the model) is measured separately from running it.</li>
        </ul>
        <p className="text-sm text-ink-secondary">
          Full method, checks and limitations:{" "}
          <Link href="/methodology/#timed" className="text-accent hover:text-accent-hover hover:underline">
            Methodology page
          </Link>
          .
        </p>
      </Section>

      <Section id="results" step={6} title="Results at a glance">
        <p className="leading-relaxed">
          Lower bars are faster. The axis uses a <Term id="log-scale">log scale</Term>: each gridline is ten times the
          one below it, so a bar one gridline lower is ten times faster. Exact values are in the table on the{" "}
          <Link href="/" className="text-accent hover:text-accent-hover hover:underline">
            home page
          </Link>
          .
        </p>
        <LatencyChart
          groups={groups}
          series={series}
          yLabel="p50 latency, ms (log scale)"
          description="Grouped bar chart of p50 latency at batch 1 per model for CPU FP32, CPU INT8, NPU INT8 and NPU FP16, on a logarithmic axis. The values are in the table on the home page."
        />
      </Section>

      <div className="max-w-5xl">
        <Verdict
          skipTerms={["per-call-overhead", "imagenetv2", "top-1", "percentage-point", "statistical-significance", "session"]}
          step={7}
        />
      </div>

      <Section id="next" step={8} title="Where to go next">
        <ul className="flex flex-col gap-2 leading-relaxed">
          <li>
            <Link href="/models/" className="font-semibold text-accent hover:text-accent-hover hover:underline">
              Models
            </Link>
            : one page per model, with every configuration, batch size and startup time.
          </li>
          <li>
            <Link href="/accuracy/" className="font-semibold text-accent hover:text-accent-hover hover:underline">
              Accuracy vs Speed
            </Link>
            : what the faster configurations cost in accuracy.
          </li>
          <li>
            <Link href="/variants/" className="font-semibold text-accent hover:text-accent-hover hover:underline">
              Graph Variants
            </Link>
            : the same model built two ways, and why the faster build is the one measured.
          </li>
          <li>
            <Link href="/sustained/" className="font-semibold text-accent hover:text-accent-hover hover:underline">
              Sustained Load
            </Link>
            : what happens when a model runs continuously for minutes.
          </li>
          <li>
            <Link href="/how-its-built/#tools" className="font-semibold text-accent hover:text-accent-hover hover:underline">
              How it’s built
            </Link>
            : the tools and why, from the model libraries to this website.
          </li>
          <li>
            <Link href="/glossary/" className="font-semibold text-accent hover:text-accent-hover hover:underline">
              Glossary
            </Link>
            : every term on this site, in plain words.
          </li>
          <li>
            <a href={REPO_URL} className="font-semibold text-accent hover:text-accent-hover hover:underline">
              GitHub
            </a>
            : the code, the model recipes and the raw data, to check or rerun everything.
          </li>
        </ul>
      </Section>
    </div>
  );
}
