"use client";

import { CartesianGrid, Cell as Mark, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";

import { ChartLegend, type ChartSeries } from "@/components/LatencyChart";
import { cellColor } from "@/lib/colors";
import type { Cell } from "@/lib/data";

/** One point: a model in one configuration, with the data's own values and display strings. */
export interface ScatterPoint {
  cell: Cell;
  cellName: string;
  /** Batch-1 p50 latency, ms (x). */
  latency: number;
  /** Accuracy as a ratio (y). */
  accuracy: number;
  accuracyText: string;
  intervalText: string | null;
}

export interface ScatterModel {
  name: string;
  points: ScatterPoint[];
}

/** Marker shapes, one per model in order (drawn by Recharts and in the legend below). */
const SHAPES = ["circle", "triangle", "square", "diamond"] as const;
type Shape = (typeof SHAPES)[number];

function ShapeIcon({ shape }: { shape: Shape }) {
  const common = { fill: "none", stroke: "var(--ink)", strokeWidth: 1.5 };
  return (
    <svg aria-hidden="true" width="14" height="14" viewBox="0 0 14 14" className="shrink-0">
      {shape === "circle" && <circle cx="7" cy="7" r="5" {...common} />}
      {shape === "triangle" && <polygon points="7,1.5 12.5,12 1.5,12" {...common} />}
      {shape === "square" && <rect x="2" y="2" width="10" height="10" {...common} />}
      {shape === "diamond" && <polygon points="7,1 13,7 7,13 1,7" {...common} />}
    </svg>
  );
}

interface Props {
  models: ScatterModel[];
  series: ChartSeries[];
  xLabel: string;
  yLabel: string;
  description: string;
  height?: number;
}

/**
 * Axis layout only: a log x-axis with ticks at 1-2-5 steps within the data's
 * decades, and a tight y-axis in whole percentage points around the values.
 */
function axes(models: ScatterModel[]) {
  const points = models.flatMap((m) => m.points);
  const xs = points.map((p) => p.latency);
  const ys = points.map((p) => p.accuracy);
  // 1-2-5 steps from the decade below the fastest point to the decade above the slowest,
  // trimmed to the steps just outside the data.
  const steps: number[] = [];
  const low = Math.floor(Math.log10(Math.min(...xs)));
  const high = Math.ceil(Math.log10(Math.max(...xs)));
  for (let e = low; e <= high; e += 1) {
    for (const step of [1, 2, 5]) steps.push(Number((step * 10 ** e).toPrecision(1)));
  }
  const xMin = steps.filter((s) => s <= Math.min(...xs)).at(-1) ?? steps[0] ?? 0.1;
  const xMax = steps.find((s) => s >= Math.max(...xs)) ?? steps.at(-1) ?? 10;
  const xTicks = steps.filter((s) => s >= xMin && s <= xMax);
  const yMin = Math.floor(Math.min(...ys) * 100 - 0.5) / 100;
  const yMax = Math.ceil(Math.max(...ys) * 100 + 0.5) / 100;
  const yTicks: number[] = [];
  for (let v = Math.round(yMin * 100); v <= Math.round(yMax * 100); v += 1) yTicks.push(v / 100);
  return { x: { domain: [xMin, xMax] as [number, number], ticks: xTicks }, y: { domain: [yMin, yMax] as [number, number], ticks: yTicks } };
}

function xTickLabel(value: number): string {
  return value >= 1 ? String(value) : value.toPrecision(1);
}

/** Tick text only: the axis is in percent, the data in ratios. */
function yTickLabel(value: number): string {
  return `${Math.round(value * 100)}%`;
}

interface TooltipPayload {
  payload?: ScatterPoint & { model: string };
}

function PointTooltip({ active, payload }: { active?: boolean; payload?: readonly TooltipPayload[] }) {
  const point = active ? payload?.[0]?.payload : undefined;
  if (!point) return null;
  return (
    <div className="rounded-md border border-hairline bg-surface px-3 py-2 text-sm shadow-md">
      <p className="font-medium">{point.model}</p>
      <p className="mb-1 flex items-center">
        <span
          aria-hidden="true"
          className="mr-1.5 inline-block size-2.5 rounded-sm"
          style={{ background: cellColor(point.cell) }}
        />
        {point.cellName}
      </p>
      <table className="tabular">
        <tbody>
          <tr>
            <td className="pr-3 text-ink-secondary">p50 latency</td>
            <td className="text-right">{String(point.latency)} ms</td>
          </tr>
          <tr>
            <td className="pr-3 text-ink-secondary">Top-1</td>
            <td className="text-right">{point.accuracyText}</td>
          </tr>
          {point.intervalText && (
            <tr>
              <td className="pr-3 text-ink-secondary">95% CI</td>
              <td className="text-right">{point.intervalText}</td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

/** Accuracy against batch-1 latency: color = configuration, shape = model. */
export function AccuracyScatter({ models, series, xLabel, yLabel, description, height = 400 }: Props) {
  const axis = axes(models);
  return (
    <figure className="flex flex-col gap-3">
      <div className="flex flex-col gap-2">
        <ChartLegend series={series} />
        <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-ink-secondary">
          {models.map((m, i) => (
            <li key={m.name} className="flex items-center gap-1.5">
              <ShapeIcon shape={SHAPES[i % SHAPES.length] ?? "circle"} />
              {m.name}
            </li>
          ))}
        </ul>
      </div>
      <div role="img" aria-label={description} className="w-full" style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 12, right: 16, bottom: 28, left: 16 }}>
            <CartesianGrid stroke="var(--hairline)" />
            <XAxis
              type="number"
              dataKey="latency"
              scale="log"
              domain={axis.x.domain}
              ticks={axis.x.ticks}
              allowDataOverflow
              tickFormatter={xTickLabel}
              tickLine={false}
              axisLine={{ stroke: "var(--axis)" }}
              tick={{ fill: "var(--ink-secondary)", fontSize: 12 }}
              label={{
                value: xLabel,
                position: "insideBottom",
                offset: -18,
                style: { fill: "var(--ink-secondary)", fontSize: 12 },
              }}
            />
            <YAxis
              type="number"
              dataKey="accuracy"
              domain={axis.y.domain}
              ticks={axis.y.ticks}
              allowDataOverflow
              tickFormatter={yTickLabel}
              tickLine={false}
              axisLine={false}
              tick={{ fill: "var(--ink-secondary)", fontSize: 12 }}
              width={48}
              label={{
                value: yLabel,
                angle: -90,
                position: "insideLeft",
                offset: -6,
                style: { fill: "var(--ink-secondary)", fontSize: 12, textAnchor: "middle" },
              }}
            />
            <ZAxis range={[160, 160]} />
            <Tooltip
              cursor={{ stroke: "var(--hairline)" }}
              content={(props) => (
                <PointTooltip active={props.active} payload={props.payload as readonly TooltipPayload[] | undefined} />
              )}
            />
            {models.map((m, i) => (
              <Scatter
                key={m.name}
                name={m.name}
                data={m.points.map((p) => ({ ...p, model: m.name }))}
                shape={SHAPES[i % SHAPES.length]}
                isAnimationActive={false}
              >
                {m.points.map((p) => (
                  <Mark key={p.cell} fill={cellColor(p.cell)} stroke="var(--surface)" strokeWidth={1} />
                ))}
              </Scatter>
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}
