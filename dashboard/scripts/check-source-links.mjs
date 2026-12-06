// Checks the repository links of the website (lib/source-links.ts): every linked file or directory exists in
// the repository, and every documentation link names a page that exists and an anchor that is one of its
// headings. Also fails if a key of the module is never used by any page or component, so the module does not
// collect dead entries. Run from dashboard/ (npm run check-source-links); needs Node 22.18 or later, which runs
// lib/source-links.ts directly.
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { DOC_LINKS, SOURCE_FILES, siteDataSchemaPath } from "../lib/source-links.ts";

const dashboard = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const root = resolve(dashboard, "..");
const problems = [];

// ---- source files and directories
for (const [key, path] of Object.entries(SOURCE_FILES)) {
  const full = join(root, path);
  if (!existsSync(full)) {
    problems.push(`SOURCE_FILES.${key}: ${path} does not exist`);
    continue;
  }
  const isDirectory = statSync(full).isDirectory();
  if (path.endsWith("/") !== isDirectory) {
    problems.push(`SOURCE_FILES.${key}: ${path} is ${isDirectory ? "a directory, so it must end in /" : "a file, so it must not end in /"}`);
  }
}

// ---- the schema of every site data file (linked from the Downloads page)
for (const name of readdirSync(join(dashboard, "data")).filter((n) => n.endsWith(".json"))) {
  const doc = JSON.parse(readFileSync(join(dashboard, "data", name), "utf8"));
  const path = siteDataSchemaPath(doc.dataset, doc.site_data_version);
  if (!existsSync(join(root, path))) problems.push(`data/${name}: its schema ${path} does not exist`);
}

// ---- documentation pages and anchors (GitHub's rules: lower case, punctuation dropped, spaces to hyphens)
function slug(heading) {
  return heading
    .replace(/`/g, "")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .replace(/\s/g, "-");
}

function anchors(file) {
  const seen = new Map();
  const result = new Set();
  let inFence = false;
  for (const line of readFileSync(file, "utf8").split(/\r?\n/)) {
    if (/^\s*```/.test(line)) inFence = !inFence;
    if (inFence) continue;
    const m = /^#{1,6}\s+(.*?)\s*#*\s*$/.exec(line);
    if (!m) continue;
    const base = slug(m[1]);
    const n = seen.get(base) ?? 0;
    seen.set(base, n + 1);
    result.add(n === 0 ? base : `${base}-${n}`);
  }
  return result;
}

const anchorCache = new Map();
for (const [key, link] of Object.entries(DOC_LINKS)) {
  const [page, anchor] = link.split("#");
  const file = join(root, "docs", page);
  if (!existsSync(file)) {
    problems.push(`DOC_LINKS.${key}: docs/${page} does not exist`);
    continue;
  }
  if (anchor === undefined) continue;
  if (!anchorCache.has(file)) anchorCache.set(file, anchors(file));
  if (!anchorCache.get(file).has(anchor)) problems.push(`DOC_LINKS.${key}: docs/${page} has no heading #${anchor}`);
}

// ---- every key is used somewhere in the site's code
function sourceFiles(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) out.push(...sourceFiles(full));
    else if (/\.tsx?$/.test(name) && !full.endsWith("source-links.ts")) out.push(full);
  }
  return out;
}

const code = ["app", "components", "lib"]
  .flatMap((d) => sourceFiles(join(dashboard, d)))
  .map((f) => readFileSync(f, "utf8"))
  .join("\n");
// A source file is used as a quoted string ("key") that is not a documentation key; a documentation link is used as
// doc: "key" or doc="key".
for (const key of Object.keys(SOURCE_FILES)) {
  const used = new RegExp(String.raw`(?<!doc: )(?<!doc=)(?<!doc=\{)["']${key}["']`).test(code);
  if (!used) problems.push(`SOURCE_FILES.${key} is never used by a page or component`);
}
for (const key of Object.keys(DOC_LINKS)) {
  const used = new RegExp(String.raw`doc(?::\s*|=\{?)["']${key}["']`).test(code);
  if (!used) problems.push(`DOC_LINKS.${key} is never used by a page or component`);
}

console.log(
  `${Object.keys(SOURCE_FILES).length} repository paths, ${Object.keys(DOC_LINKS).length} documentation links checked`,
);
if (problems.length > 0) {
  for (const p of problems) console.error(`error: ${p}`);
  process.exit(1);
}
console.log("source links OK");
