// Validates every file in dashboard/data/ against its schema in
// schemas/site-data/<dataset>.v<site_data_version>.schema.json.
//
// Each data file names its dataset and schema version; the file name must be
// <dataset>.json and a schema must exist for that version. Exit 0 when all
// files are valid, 1 otherwise.

import { readFileSync, readdirSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import Ajv2020 from "ajv/dist/2020.js";

const here = dirname(fileURLToPath(import.meta.url));
const dataDir = resolve(here, "..", "data");
const schemaDir = resolve(here, "..", "..", "schemas", "site-data");

const ajv = new Ajv2020({ allErrors: true, strict: true });
const files = readdirSync(dataDir).filter((f) => f.endsWith(".json")).sort();
let failures = 0;

if (files.length === 0) {
  console.error(`error: no JSON files in ${dataDir}`);
  process.exit(1);
}

for (const file of files) {
  const doc = JSON.parse(readFileSync(join(dataDir, file), "utf8"));
  const problems = [];
  const expected = file.replace(/\.json$/, "");
  if (doc.dataset !== expected) problems.push(`dataset is '${doc.dataset}', expected '${expected}'`);
  const schemaPath = join(schemaDir, `${expected}.v${doc.site_data_version}.schema.json`);
  if (!existsSync(schemaPath)) {
    problems.push(`no schema for version ${doc.site_data_version} (${schemaPath})`);
  } else {
    const validate = ajv.compile(JSON.parse(readFileSync(schemaPath, "utf8")));
    if (!validate(doc)) {
      for (const e of validate.errors ?? []) problems.push(`${e.instancePath || "/"}: ${e.message}`);
    }
  }
  if (problems.length) {
    failures += 1;
    console.error(`FAIL ${file}`);
    for (const p of problems) console.error(`  ${p}`);
  } else {
    console.log(`ok   ${file} (${expected} ${doc.site_data_version})`);
  }
}

console.log(`${files.length - failures} of ${files.length} data files follow their schemas`);
process.exit(failures ? 1 : 0);
