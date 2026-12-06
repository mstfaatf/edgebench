// Copies the site data files (data/*.json) into public/data/ so the static export serves them at /data/<name>.json.
// public/data/ is generated and not committed: data/ stays the only copy in the repository. Runs before `next dev`
// and `next build` (npm run predev / prebuild), from dashboard/.
import { copyFileSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const dashboard = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(dashboard, "data");
const target = join(dashboard, "public", "data");

rmSync(target, { recursive: true, force: true });
mkdirSync(target, { recursive: true });
const names = readdirSync(source).filter((name) => name.endsWith(".json"));
for (const name of names) copyFileSync(join(source, name), join(target, name));
console.log(`copied ${names.length} data files to public/data/`);
