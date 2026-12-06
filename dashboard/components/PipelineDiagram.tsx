/**
 * The pipeline from models to website as an inline SVG: seven stages, each with its main tools.
 * Two drawings of the same stages: a vertical one below the `lg` breakpoint (readable at phone width) and a
 * horizontal one above it. Colors come from the page's CSS variables through Tailwind's fill/stroke utilities, so
 * both color schemes work. The stage list is also given in text by the sections of the page, so the drawing is
 * described, not required.
 */

interface Stage {
  title: string;
  /** The title broken over at most two lines in the horizontal drawing, where a box is narrow. */
  lines: [string] | [string, string];
  /** Main tools, one short line each. */
  tools: [string, string];
  /** The section of the page that explains the stage. */
  anchor: string;
}

const STAGES: Stage[] = [
  { title: "Get models", lines: ["Get models"], tools: ["PyTorch · timm", "Keras (Colab)"], anchor: "get-models" },
  { title: "Export to ONNX", lines: ["Export to ONNX"], tools: ["PyTorch · ONNX", "NumPy checks"], anchor: "export" },
  { title: "Quantize", lines: ["Quantize"], tools: ["ONNX Runtime", "NumPy"], anchor: "quantize" },
  { title: "Benchmark", lines: ["Benchmark"], tools: ["C++ engine · CMake", "ORT CPU · QNN NPU"], anchor: "benchmark" },
  { title: "Evaluate accuracy", lines: ["Evaluate", "accuracy"], tools: ["Python · NumPy", "ORT CPU · QNN NPU"], anchor: "accuracy" },
  { title: "Aggregate and publish", lines: ["Aggregate", "and publish"], tools: ["pandas · schemas", "GitHub Actions"], anchor: "publish" },
  { title: "Website", lines: ["Website"], tools: ["Next.js · Recharts", "TypeScript · Vercel"], anchor: "website" },
];

const LABEL = STAGES.map((s, i) => `${i + 1}. ${s.title} (${s.tools.join(", ")})`).join("; then ");
const DESCRIPTION = `Pipeline in seven stages, in order: ${LABEL}.`;

const BOX = "fill-surface stroke-hairline";
const TITLE = "fill-ink text-[14px] font-semibold";
const TOOL = "fill-ink-secondary text-[12px]";
const NUMBER = "fill-accent-fill text-[12px] font-semibold";
const ARROW = "stroke-ink-secondary fill-none";

function Vertical() {
  const w = 320;
  const h = 62;
  const gap = 24;
  const total = STAGES.length * h + (STAGES.length - 1) * gap;
  return (
    <svg
      role="img"
      aria-label={DESCRIPTION}
      viewBox={`0 0 ${w} ${total}`}
      width="100%"
      className="mx-auto block max-w-[22rem] lg:hidden"
    >
      {STAGES.map((s, i) => {
        const y = i * (h + gap);
        return (
          <g key={s.title}>
            <rect x="1" y={y + 1} width={w - 2} height={h - 2} rx="8" strokeWidth="1.5" className={BOX} />
            <text x="16" y={y + 24} className={NUMBER}>
              {i + 1}
            </text>
            <text x="34" y={y + 24} className={TITLE}>
              {s.title}
            </text>
            <text x="34" y={y + 41} className={TOOL}>
              {s.tools[0]}
            </text>
            <text x="34" y={y + 55} className={TOOL}>
              {s.tools[1]}
            </text>
            {i < STAGES.length - 1 && (
              <path
                d={`M${w / 2} ${y + h + 2} V${y + h + gap - 7} m-5 -5 l5 5 l5 -5`}
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                className={ARROW}
              />
            )}
          </g>
        );
      })}
    </svg>
  );
}

function Horizontal() {
  const w = 148;
  const h = 96;
  const gap = 20;
  const total = STAGES.length * w + (STAGES.length - 1) * gap;
  return (
    <svg
      role="img"
      aria-label={DESCRIPTION}
      viewBox={`0 0 ${total} ${h}`}
      width="100%"
      className="hidden lg:block"
    >
      {STAGES.map((s, i) => {
        const x = i * (w + gap);
        return (
          <g key={s.title}>
            <rect x={x + 1} y="1" width={w - 2} height={h - 2} rx="8" strokeWidth="1.5" className={BOX} />
            <text x={x + 12} y="24" className={NUMBER}>
              {i + 1}
            </text>
            {s.lines.map((line, n) => (
              <text key={line} x={x + 28} y={24 + n * 16} className={TITLE}>
                {line}
              </text>
            ))}
            <text x={x + 12} y="64" className={TOOL}>
              {s.tools[0]}
            </text>
            <text x={x + 12} y="81" className={TOOL}>
              {s.tools[1]}
            </text>
            {i < STAGES.length - 1 && (
              <path
                d={`M${x + w + 2} ${h / 2} H${x + w + gap - 2} m-5 -5 l5 5 l-5 5`}
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                className={ARROW}
              />
            )}
          </g>
        );
      })}
    </svg>
  );
}

export function PipelineDiagram() {
  return (
    <figure className="flex flex-col gap-2">
      <Vertical />
      <Horizontal />
      <figcaption className="text-sm text-ink-secondary">
        Each stage’s output is the next stage’s input. The sections below follow the stages in order.
      </figcaption>
    </figure>
  );
}

/** Stage names and their section anchors, for the numbered headings of the page. */
export const STAGE_ANCHORS = STAGES.map((s) => ({ title: s.title, anchor: s.anchor }));
