// Checks that the static export serves exactly the site data files, byte for byte: every data/<name>.json has
// out/data/<name>.json with identical content, and out/data/ holds nothing else. Run from dashboard/ after
// `npm run build` (npm run check-served-data).
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const dashboard = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(dashboard, "data");
const served = join(dashboard, "out", "data");
const problems = [];

const wanted = readdirSync(source).filter((name) => name.endsWith(".json"));
let present;
try {
  present = readdirSync(served);
} catch {
  console.error("error: out/data/ does not exist (run npm run build first)");
  process.exit(1);
}
for (const name of wanted) {
  if (!present.includes(name)) {
    problems.push(`out/data/${name} is missing`);
    continue;
  }
  if (!readFileSync(join(source, name)).equals(readFileSync(join(served, name)))) {
    problems.push(`out/data/${name} differs from data/${name}`);
  }
}
for (const name of present) if (!wanted.includes(name)) problems.push(`out/data/${name} has no counterpart in data/`);

console.log(`${wanted.length} data files compared with out/data/`);
if (problems.length > 0) {
  for (const p of problems) console.error(`error: ${p}`);
  process.exit(1);
}
console.log("served data OK");
