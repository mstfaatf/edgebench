// Writes the raster brand images into public/brand/ (and public/favicon.ico) from the master logo
// public/brand/edgebench-logo.svg: the PNG icons, the touch icon and the 1200 x 630 social preview.
// The preview's headline number is the NPU speedup range from data/headline.json, never typed here.
// Run by `npm run dev` and `npm run build` (predev / prebuild); the outputs are generated, not committed.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { createElement as h } from "react";
import { ImageResponse } from "next/og.js";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const brandDir = path.join(root, "public", "brand");
mkdirSync(brandDir, { recursive: true });

const BRAND = "#e80244";
const logo = `data:image/svg+xml;base64,${readFileSync(path.join(brandDir, "edgebench-logo.svg")).toString("base64")}`;

async function png(element, width, height) {
  return Buffer.from(await new ImageResponse(element, { width, height }).arrayBuffer());
}

/** The logo centred in a square; `margin` is a fraction of the side, `background` optional. */
function icon(size, { margin, background }) {
  const inner = Math.round(size * (1 - 2 * margin));
  return png(
    h(
      "div",
      { style: { width: "100%", height: "100%", display: "flex", alignItems: "center", justifyContent: "center", background: background ?? "transparent" } },
      h("img", { src: logo, width: inner, height: inner }),
    ),
    size,
    size,
  );
}

/** An ICO file holding the given PNG images (PNG-compressed entries, supported by every current browser). */
function ico(images) {
  const header = Buffer.alloc(6 + 16 * images.length);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(images.length, 4);
  let offset = header.length;
  images.forEach(({ size, data }, i) => {
    const e = 6 + 16 * i;
    header.writeUInt8(size >= 256 ? 0 : size, e);
    header.writeUInt8(size >= 256 ? 0 : size, e + 1);
    header.writeUInt16LE(1, e + 4);
    header.writeUInt16LE(32, e + 6);
    header.writeUInt32LE(data.length, e + 8);
    header.writeUInt32LE(offset, e + 12);
    offset += data.length;
  });
  return Buffer.concat([header, ...images.map((i) => i.data)]);
}

const headline = JSON.parse(readFileSync(path.join(root, "data", "headline.json"), "utf8"));
const range = headline.speedup_ranges.find((r) => r.speedup === "npu_int8_vs_cpu_fp32" && r.group === "image_classification");
if (!range) throw new Error("data/headline.json has no NPU INT8 vs CPU FP32 range for the image models");

const social = h(
  "div",
  {
    style: {
      width: "100%", height: "100%", display: "flex", flexDirection: "column", justifyContent: "space-between",
      padding: 72, background: "#fdfdfd", color: "#191919", borderLeft: `24px solid ${BRAND}`,
    },
  },
  h(
    "div",
    { style: { display: "flex", alignItems: "center", gap: 36 } },
    h("img", { src: logo, width: 150, height: 147 }),
    h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      h("div", { style: { fontSize: 88, letterSpacing: -2 } }, "EdgeBench"),
      h("div", { style: { fontSize: 34, color: "#5c5c5c" } }, "CPU vs NPU ML inference on Windows on Snapdragon"),
    ),
  ),
  h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 12 } },
    h("div", { style: { fontSize: 150, color: BRAND, letterSpacing: -4, lineHeight: 1 } }, range.display),
    h("div", { style: { fontSize: 36 } }, "faster on the NPU (INT8) than on the CPU (FP32), image models"),
  ),
);

const png32 = await icon(32, { margin: 0 });
const png48 = await icon(48, { margin: 0 });
const out = {
  "icon-32.png": png32,
  "icon-192.png": await icon(192, { margin: 0.04 }),
  "icon-512.png": await icon(512, { margin: 0.04 }),
  // iOS fills transparency with black, so the touch icon has a solid light background.
  "apple-touch-icon.png": await icon(180, { margin: 0.14, background: "#ffffff" }),
  "og-image.png": await png(social, 1200, 630),
};
for (const [name, data] of Object.entries(out)) writeFileSync(path.join(brandDir, name), data);
writeFileSync(path.join(root, "public", "favicon.ico"), ico([{ size: 32, data: png32 }, { size: 48, data: png48 }]));
console.log(`wrote ${Object.keys(out).length} brand images and favicon.ico (social image: ${range.display})`);
