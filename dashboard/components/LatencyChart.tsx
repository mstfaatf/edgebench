"use client";

import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { cellColor } from "@/lib/colors";
import type { Cell } from "@/lib/data";

export interface ChartSeries {
  cell: Cell;
  name: string;
}

/** A mark drawn above one bar, with the note the tooltip shows for it. */
export interface BarMarker {
  symbol: string;
  note: string;
}

/**
 * One group of bars (a model, or a batch size), with one value per series
 * (null: not measured), optional markers on individual bars and optional
 * display strings the tooltip shows instead of the plotted number.
 */
export type ChartGroup = {
  label: string;
  markers?: Partial<Record<Cell, BarMarker>>;
  displays?: Partial<Record<Cell, string>>;
} & Partial<Record<Cell, number | null>>;

interface Props {
  groups: ChartGroup[];
  series: ChartSeries[];
  /** Axis label, including the unit and the statistic. */
  yLabel: string;
  /** Short text description of the chart for screen readers. */
  description: string;
  /** Unit shown after each value in the tooltip. */
  unit?: string;
  /** Chart height in pixels. */
  height?: number;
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
  if (label.length <= 10) return [label];
  return label.split(" ").flatMap((word) => {
    const cut = word.indexOf("-");
    return word.length > 10 && cut > 0 ? [word.slice(0, cut + 1), word.slice(cut + 1)] : [word];
  });
}

export function CategoryTick({ x, y, payload }: { x?: number | string; y?: number | string; payload?: { value?: string } }) {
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

const compact = new Intl.NumberFormat("en", { notation: "compact" });

/** Axis tick text only ("0.1", "10", "100k"); values themselves are shown as the data gives them. */
function tickLabel(value: number): string {
  if (value >= 1000) return compact.format(value);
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
  groups,
  unit,
}: {
  active?: boolean;
  label?: string | number;
  payload?: readonly TooltipEntry[];
  series: ChartSeries[];
  groups: ChartGroup[];
  unit: string;
}) {
  if (!active || !payload?.length) return null;
  const group = groups.find((g) => g.label === label);
  const markers = group?.markers ?? {};
  const displays = group?.displays ?? {};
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
                <td className="text-right">
                  {displays[s.cell] ?? String(entry.value)} {unit}
                  {markers[s.cell] && <span className="ml-1">{markers[s.cell]?.symbol}</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {series
        .map((s) => markers[s.cell])
        .filter((m): m is BarMarker => !!m)
        .filter((m, i, all) => all.findIndex((o) => o.symbol === m.symbol) === i)
        .map((m) => (
          <p key={m.symbol} className="mt-1 max-w-64 text-xs text-ink-secondary">
            {m.symbol} {m.note}
          </p>
        ))}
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

/** The marker above a bar, if its group has one for this series. */
function MarkerLabel({
  x,
  y,
  width,
  index,
  cell,
  groups,
}: {
  x?: number | string;
  y?: number | string;
  width?: number | string;
  index?: number;
  cell: Cell;
  groups: ChartGroup[];
}) {
  const marker = index === undefined ? undefined : groups[index]?.markers?.[cell];
  if (!marker) return null;
  return (
    <text
      x={Number(x) + Number(width) / 2}
      y={Number(y) - 6}
      textAnchor="middle"
      fill="var(--ink)"
      fontSize={14}
      fontWeight={600}
    >
      {marker.symbol}
    </text>
  );
}

/** Grouped bars, one bar per configuration, on a logarithmic axis. */
export function LatencyChart({ groups, series, yLabel, description, unit = "ms", height = 380 }: Props) {
  const axis = logAxis(groups, series);
  const hasMarkers = groups.some((g) => g.markers && Object.keys(g.markers).length > 0);
  return (
    <figure className="flex flex-col gap-3">
      <ChartLegend series={series} />
      <div role="img" aria-label={description} className="w-full" style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={groups}
            margin={{ top: hasMarkers ? 20 : 8, right: 8, bottom: 8, left: 16 }}
            barGap={2}
            barCategoryGap="18%"
          >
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
                  groups={groups}
                  unit={unit}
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
              >
                {hasMarkers && (
                  <LabelList
                    dataKey={s.cell}
                    content={(props) => (
                      <MarkerLabel
                        x={props.x}
                        y={props.y}
                        width={props.width}
                        index={props.index}
                        cell={s.cell}
                        groups={groups}
                      />
                    )}
                  />
                )}
              </Bar>
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}
