// Checks the glossary (lib/glossary.ts): unique ids and terms, slug ids, every `related` id an entry, no
// empty group. The page build runs the same check; this script reports every problem and the entry counts.
// Node strips the TypeScript types of lib/glossary.ts itself (Node 22.18 or later).
import { GLOSSARY, GLOSSARY_GROUPS, glossaryProblems } from "../lib/glossary.ts";

const problems = glossaryProblems(GLOSSARY);
for (const g of GLOSSARY_GROUPS) {
  const n = GLOSSARY.filter((e) => e.group === g.id).length;
  console.log(`${String(n).padStart(3)}  ${g.title}`);
}
console.log(`${String(GLOSSARY.length).padStart(3)}  entries`);
if (problems.length > 0) {
  for (const p of problems) console.error(`error: ${p}`);
  process.exit(1);
}
console.log("glossary OK");
