/**
 * One color per configuration (cell), used by every chart and legend on the
 * site. Defined only here; components refer to them through CSS variables
 * (`cellColor("npu_int8")` -> `var(--cell-npu-int8)`), so light and dark mode
 * switch in one place.
 *
 * The four hues are categorical slots in a fixed order (blue, orange, aqua,
 * yellow), stepped separately for the light and the dark surface. The set was
 * checked for color-vision-deficiency separation and lightness on both
 * surfaces. In light mode three of them are below 3:1 contrast against white,
 * so a chart using them always has a legend and the same values in a table.
 */

import { CELLS, type Cell } from "@/lib/data";

export const CELL_COLORS: Record<Cell, { light: string; dark: string }> = {
  cpu_fp32: { light: "#257de0", dark: "#338ced" },
  cpu_int8: { light: "#f47230", dark: "#e76624" },
  npu_int8: { light: "#00b894", dark: "#00a888" },
  npu_fp16: { light: "#f2a600", dark: "#d28e05" },
};

function variableName(cell: Cell): string {
  return `--cell-${cell.replace("_", "-")}`;
}

/** The CSS color of a cell, for SVG fills and swatches. */
export function cellColor(cell: Cell): string {
  return `var(${variableName(cell)})`;
}

/** The stylesheet that defines the cell colors (light, and dark by system preference). */
export function cellColorStyles(): string {
  const declarations = (mode: "light" | "dark") =>
    CELLS.map((cell) => `${variableName(cell)}: ${CELL_COLORS[cell][mode]};`).join(" ");
  return `:root { ${declarations("light")} } @media (prefers-color-scheme: dark) { :root { ${declarations("dark")} } }`;
}
