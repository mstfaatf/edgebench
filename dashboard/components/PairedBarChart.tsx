"use client";

import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { CategoryTick } from "@/components/LatencyChart";
import { cellColor } from "@/lib/colors";
import type { Cell } from "@/lib/data";

/**
 * One category (a model, or a finalization mode) with two values to compare,
 * the display strings the tooltip shows for them, and an optional note
 * (for example the difference between the two, as the data formats it).
 */
export interface PairedGroup {
  label: string;
  a: number;
  b: number;
  aDisplay: string;
  bDisplay: string;
  note?: string;
}

interface Props {
  groups: PairedGroup[];
  /** The configuration whose color both bars use. */
  cell: Cell;
  /** Names of the two series: `a` is drawn as an outlined bar, `b` as a solid one. */
  names: { a: string; b: string };
  /** Axis label, including the unit and the statistic. */
  yLabel: string;
  /** Short text description of the chart for screen readers. */
  description: string;
  /** Unit shown after each value in the tooltip. */
  unit?: string;
  height?: number;
  /** Largest value the axis must show, to give several small charts the same scale (default: this chart's largest). */
  yMax?: number;
  /** Show the legend above the chart (off when several small charts share one legend). */
  legend?: boolean;
}

/** The two bar styles: outlined (series a) and solid (series b), both in the configuration's color. */
export function PairedSwatch({ cell, outlined }: { cell: Cell; outlined: boolean }) {
  const color = cellColor(cell);
  return (
    <span
      aria-hidden="true"
      className="inline-block size-3 shrink-0 rounded-sm border-2"
      style={{ borderColor: color, background: outlined ? "transparent" : color }}
    />
  );
}

export function PairedLegend({ cell, names }: { cell: Cell; names: { a: string; b: string } }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-ink-secondary">
      <li className="flex items-center gap-1.5">
        <PairedSwatch cell={cell} outlined />
        {names.a}
      </li>
      <li className="flex items-center gap-1.5">
        <PairedSwatch cell={cell} outlined={false} />
        {names.b}
      </li>
    </ul>
  );
}

function PairedTooltip({
  active,
  label,
  groups,
  cell,
  names,
  unit,
}: {
  active?: boolean;
  label?: string | number;
  groups: PairedGroup[];
  cell: Cell;
  names: { a: string; b: string };
  unit: string;
}) {
  const group = groups.find((g) => g.label === label);
  if (!active || !group) return null;
  return (
    <div className="rounded-md border border-hairline bg-surface px-3 py-2 text-sm shadow-md">
      <p className="mb-1 font-medium">{group.label}</p>
      <table className="tabular">
        <tbody>
          {(["a", "b"] as const).map((key) => (
            <tr key={key}>
              <td className="pr-3">
                <span className="mr-1.5 inline-flex align-middle">
                  <PairedSwatch cell={cell} outlined={key === "a"} />
                </span>
                {names[key]}
              </td>
              <td className="text-right">
                {key === "a" ? group.aDisplay : group.bDisplay} {unit}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {group.note && <p className="mt-1 max-w-64 text-xs text-ink-secondary">{group.note}</p>}
    </div>
  );
}

/**
 * Round axis ticks from zero: a step of 1, 2 or 5 times a power of ten giving at most five
 * intervals, up to the first tick at or above the largest value. (Axis layout only; the
 * plotted values are the data's own.)
 */
function linearTicks(max: number): number[] {
  if (!(max > 0)) return [0, 1];
  const raw = max / 5;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? 10 * power;
  const ticks = [0];
  while (ticks[ticks.length - 1]! < max) ticks.push(Number((ticks.length * step).toPrecision(6)));
  return ticks;
}

/** Two bars per category on a linear axis from zero: an outlined one (a) and a solid one (b). */
export function PairedBarChart({
  groups,
  cell,
  names,
  yLabel,
  description,
  unit = "ms",
  height = 300,
  yMax,
  legend = true,
}: Props) {
  const color = cellColor(cell);
  const ticks = linearTicks(Math.max(yMax ?? 0, ...groups.flatMap((g) => [g.a, g.b])));
  return (
    <figure className="flex flex-col gap-3">
      {legend && <PairedLegend cell={cell} names={names} />}
      <div role="img" aria-label={description} className="w-full" style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={groups} margin={{ top: 8, right: 8, bottom: 8, left: 16 }} barGap={4} barCategoryGap="24%">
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
              domain={[0, ticks[ticks.length - 1] ?? 1]}
              ticks={ticks}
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
            <Tooltip
              cursor={{ fill: "var(--hairline)", opacity: 0.4 }}
              content={(props) => (
                <PairedTooltip
                  active={props.active}
                  label={props.label}
                  groups={groups}
                  cell={cell}
                  names={names}
                  unit={unit}
                />
              )}
            />
            <Bar
              dataKey="a"
              name={names.a}
              fill={color}
              fillOpacity={0.15}
              stroke={color}
              strokeWidth={2}
              radius={[4, 4, 0, 0]}
              isAnimationActive={false}
            />
            <Bar dataKey="b" name={names.b} fill={color} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}
