"use client";

import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { cellColor } from "@/lib/colors";
import type { Cell } from "@/lib/data";

export interface ChartSeries {
  cell: Cell;
  name: string;
}

/** One group of bars: a model, with one latency per series (null: not measured). */
export type ChartGroup = { label: string } & Partial<Record<Cell, number | null>>;

interface Props {
  groups: ChartGroup[];
  series: ChartSeries[];
  /** Axis label, including the unit and the statistic. */
  yLabel: string;
  /** Short text description of the chart for screen readers. */
  description: string;
}

/**
 * The log axis's extent and ticks: from the power of ten below the smallest
 * value up to a little above the largest, with a tick at every power of ten.
 * (Axis layout only; the plotted values are the data's own.)
 */
function logAxis(groups: ChartGroup[], series: ChartSeries[]): { domain: [number, number]; ticks: number[] } {
  const values = groups.flatMap((g) => series.map((s) => g[s.cell])).filter((v): v is number => !!v && v > 0);
  if (values.length === 0) return { domain: [0.1, 10], ticks: [0.1, 1, 10] };
  const bottom = 10 ** Math.floor(Math.log10(Math.min(...values)));
  const top = Math.max(Math.max(...values) * 1.5, bottom * 10);
  const ticks = [];
  for (let t = bottom; t <= top; t *= 10) ticks.push(Number(t.toPrecision(1)));
  return { domain: [bottom, top], ticks };
}

/** Splits a category label into short lines ("Conv1D autoencoder" -> two lines) so narrow charts stay readable. */
function labelLines(label: string): string[] {
  return label.split(" ").flatMap((word) => {
    const cut = word.indexOf("-");
    return word.length > 10 && cut > 0 ? [word.slice(0, cut + 1), word.slice(cut + 1)] : [word];
  });
}

function CategoryTick({ x, y, payload }: { x?: number | string; y?: number | string; payload?: { value?: string } }) {
  const lines = labelLines(String(payload?.value ?? ""));
  return (
    <text x={Number(x)} y={Number(y)} textAnchor="middle" fill="var(--ink-secondary)" fontSize={12}>
      {lines.map((line, i) => (
        <tspan key={i} x={Number(x)} dy={i === 0 ? 12 : 14}>
          {line}
        </tspan>
      ))}
    </text>
  );
}

function tickLabel(value: number): string {
  return value >= 1 ? String(value) : value.toPrecision(1);
}

interface TooltipEntry {
  dataKey?: string | number;
  value?: number | string | null;
}

function ChartTooltip({
  active,
  label,
  payload,
  series,
}: {
  active?: boolean;
  label?: string | number;
  payload?: readonly TooltipEntry[];
  series: ChartSeries[];
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-hairline bg-surface px-3 py-2 text-sm shadow-md">
      <p className="mb-1 font-medium">{label}</p>
      <table className="tabular">
        <tbody>
          {series.map((s) => {
            const entry = payload.find((p) => p.dataKey === s.cell);
            if (!entry || entry.value === null || entry.value === undefined) return null;
            return (
              <tr key={s.cell}>
                <td className="pr-3">
                  <span
                    aria-hidden="true"
                    className="mr-1.5 inline-block size-2.5 rounded-sm align-middle"
                    style={{ background: cellColor(s.cell) }}
                  />
                  {s.name}
                </td>
                <td className="text-right">{String(entry.value)} ms</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function ChartLegend({ series }: { series: ChartSeries[] }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-ink-secondary">
      {series.map((s) => (
        <li key={s.cell} className="flex items-center gap-1.5">
          <span aria-hidden="true" className="inline-block size-3 rounded-sm" style={{ background: cellColor(s.cell) }} />
          {s.name}
        </li>
      ))}
    </ul>
  );
}

/** Grouped bars per model, one bar per configuration, on a logarithmic latency axis. */
export function LatencyChart({ groups, series, yLabel, description }: Props) {
  const axis = logAxis(groups, series);
  return (
    <figure className="flex flex-col gap-3">
      <ChartLegend series={series} />
      <div role="img" aria-label={description} className="h-[380px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={groups} margin={{ top: 8, right: 8, bottom: 8, left: 16 }} barGap={2} barCategoryGap="18%">
            <CartesianGrid vertical={false} stroke="var(--hairline)" />
            <XAxis
              dataKey="label"
              tickLine={false}
              axisLine={{ stroke: "var(--axis)" }}
              tick={<CategoryTick />}
              height={44}
              interval={0}
            />
            <YAxis
              scale="log"
              domain={axis.domain}
              ticks={axis.ticks}
              allowDataOverflow
              tickFormatter={tickLabel}
              tickLine={false}
              axisLine={false}
              tick={{ fill: "var(--ink-secondary)", fontSize: 12 }}
              width={56}
              label={{
                value: yLabel,
                angle: -90,
                position: "insideLeft",
                offset: -6,
                style: { fill: "var(--ink-secondary)", fontSize: 12, textAnchor: "middle" },
              }}
            />
            <Tooltip
              cursor={{ fill: "var(--hairline)", opacity: 0.4 }}
              content={(props) => (
                <ChartTooltip
                  active={props.active}
                  label={props.label}
                  payload={props.payload as readonly TooltipEntry[] | undefined}
                  series={series}
                />
              )}
            />
            {series.map((s) => (
              <Bar
                key={s.cell}
                dataKey={s.cell}
                name={s.name}
                fill={cellColor(s.cell)}
                radius={[4, 4, 0, 0]}
                isAnimationActive={false}
              />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}
