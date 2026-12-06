"use client";

import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { cellColor } from "@/lib/colors";
import type { Cell } from "@/lib/data";

/** One run (suite) of a sustained-load leg: its windows as the data records them. */
export interface SustainedLine {
  name: string;
  drift: string;
  points: { end_s: number; p50_ms: number; time: string; p50: string }[];
}

/** The first line is solid, later ones dashed. */
const DASHES = [undefined, "6 4"];

export function RunLegend({ cell, lines }: { cell: Cell; lines: SustainedLine[] }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-ink-secondary">
      {lines.map((line, i) => (
        <li key={line.name} className="flex items-center gap-1.5">
          <svg aria-hidden="true" width="28" height="8">
            <line x1="0" y1="4" x2="28" y2="4" stroke={cellColor(cell)} strokeWidth="2" strokeDasharray={DASHES[i]} />
          </svg>
          {line.name}: {line.drift}
        </li>
      ))}
    </ul>
  );
}

function RunTooltip({ active, label, lines }: { active?: boolean; label?: string | number; lines: SustainedLine[] }) {
  if (!active) return null;
  const found = lines.flatMap((line) => {
    const point = line.points.find((p) => p.end_s === Number(label));
    return point ? [{ name: line.name, point }] : [];
  });
  if (found.length === 0) return null;
  return (
    <div className="rounded-md border border-hairline bg-surface px-3 py-2 text-sm shadow-md">
      <p className="mb-1 font-medium">{found[0]?.point.time}</p>
      {found.map(({ name, point }) => (
        <p key={name} className="tabular">
          {name}: {point.p50}
        </p>
      ))}
    </div>
  );
}

/**
 * p50 latency per window against measured time, one line per run. The caller sets the
 * time axis and the value range (so two processors can be drawn to the same proportions).
 */
export function SustainedChart({
  cell,
  lines,
  timeTicks,
  yDomain,
  yTicks,
  description,
}: {
  cell: Cell;
  lines: SustainedLine[];
  timeTicks: number[];
  yDomain: [number, number];
  yTicks: number[];
  description: string;
}) {
  const times = [...new Set(lines.flatMap((l) => l.points.map((p) => p.end_s)))].sort((a, b) => a - b);
  const data = times.map((end_s) => ({
    end_s,
    ...Object.fromEntries(lines.map((l, i) => [`run${i}`, l.points.find((p) => p.end_s === end_s)?.p50_ms])),
  }));
  return (
    <div role="img" aria-label={description} className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 20, left: 8 }}>
          <CartesianGrid vertical={false} stroke="var(--hairline)" />
          <XAxis
            dataKey="end_s"
            type="number"
            domain={[0, timeTicks[timeTicks.length - 1] ?? 0]}
            ticks={timeTicks}
            tickLine={false}
            axisLine={{ stroke: "var(--axis)" }}
            tick={{ fill: "var(--ink-secondary)", fontSize: 12 }}
            label={{
              value: "Measured time (s), at the end of each window",
              position: "insideBottom",
              offset: -14,
              style: { fill: "var(--ink-secondary)", fontSize: 12 },
            }}
          />
          <YAxis
            domain={yDomain}
            ticks={yTicks}
            allowDataOverflow
            tickFormatter={(v: number) => String(Number(v.toPrecision(3)))}
            tickLine={false}
            axisLine={false}
            tick={{ fill: "var(--ink-secondary)", fontSize: 12 }}
            width={56}
            label={{
              value: "p50 latency (ms)",
              angle: -90,
              position: "insideLeft",
              style: { fill: "var(--ink-secondary)", fontSize: 12, textAnchor: "middle" },
            }}
          />
          <Tooltip content={(props) => <RunTooltip active={props.active} label={props.label} lines={lines} />} />
          {lines.map((line, i) => (
            <Line
              key={line.name}
              dataKey={`run${i}`}
              name={line.name}
              stroke={cellColor(cell)}
              strokeWidth={2}
              strokeDasharray={DASHES[i]}
              dot={{ r: 4, fill: cellColor(cell), stroke: "var(--surface)", strokeWidth: 2, strokeDasharray: "0" }}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
