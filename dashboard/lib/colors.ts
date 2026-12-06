/**
 * One color per configuration (cell), used by every chart and legend on the
 * site. Defined only here; components refer to them through CSS variables
 * (`cellColor("npu_int8")` -> `var(--cell-npu-int8)`), so light and dark mode
 * switch in one place.
 *
 * The four hues (blue, gold, teal, violet) are stepped separately for the
 * light and the dark surface so that each is at least 3:1 against the page and
 * the card background in both modes, and they stay apart under protan, deutan
 * and tritan simulation (lightness differs where hue alone would not). None is
 * red, pink or orange, so the brand accent is never mistaken for a configuration.
 */

import { CELLS, type Cell } from "@/lib/data";

export const CELL_COLORS: Record<Cell, { light: string; dark: string }> = {
  cpu_fp32: { light: "#16479a", dark: "#3f86ec" },
  cpu_int8: { light: "#a87800", dark: "#e8b030" },
  npu_int8: { light: "#00806e", dark: "#20c0a4" },
  npu_fp16: { light: "#a86ee6", dark: "#c9a3ff" },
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
