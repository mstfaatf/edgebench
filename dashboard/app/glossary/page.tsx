import type { Metadata } from "next";
import Link from "next/link";

import { GLOSSARY_GROUPS, glossaryEntry, glossaryGroupEntries, type GlossaryEntry } from "@/lib/glossary";

export const metadata: Metadata = {
  alternates: { canonical: "/glossary/" },
  title: "Glossary",
  description:
    "Plain-language definitions of the terms used on EdgeBench: number formats (FP32, FP16, INT8), CPU and NPU, " +
    "the tools behind the benchmark, latency percentiles, session startup, the models and accuracy metrics, and " +
    "the graph variants measured.",
};

function Entry({ entry }: { entry: GlossaryEntry }) {
  return (
    <article id={entry.id} className="glossary-entry flex flex-col gap-2 rounded-lg border border-hairline bg-surface p-4">
      <h3 className="text-lg font-semibold tracking-tight">
        <a href={`#${entry.id}`} className="hover:underline">
          {entry.term}
        </a>
      </h3>
      {entry.aliases && entry.aliases.length > 0 && (
        <p className="text-xs text-ink-secondary">Also: {entry.aliases.join(", ")}</p>
      )}
      <p className="font-medium leading-relaxed">{entry.short}</p>
      <p className="leading-relaxed text-ink-secondary">{entry.long}</p>
      {entry.toolCard && (
        <p className="text-sm">
          <Link href={`/how-its-built/#tool-${entry.id}`} className="text-accent hover:text-accent-hover hover:underline">
            How EdgeBench uses {entry.term} (How it’s built)
          </Link>
        </p>
      )}
      {entry.analogy && (
        <aside className="rounded-md border-l-4 border-hairline bg-page px-3 py-2 text-sm leading-relaxed">
          <span className="font-medium">Analogy: </span>
          {entry.analogy}
        </aside>
      )}
      {entry.related && entry.related.length > 0 && (
        <p className="text-sm">
          <span className="text-ink-secondary">Related: </span>
          {entry.related.map((id, i) => (
            <span key={id}>
              {i > 0 && ", "}
              <a href={`#${id}`} className="text-accent hover:text-accent-hover hover:underline">
                {glossaryEntry(id).term}
              </a>
            </span>
          ))}
        </p>
      )}
    </article>
  );
}

export default function GlossaryPage() {
  return (
    <div className="flex flex-col gap-10">
      <section className="flex max-w-3xl flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight">Glossary</h1>
        <p className="leading-relaxed text-ink-secondary">
          The terms used on this site, in plain language, for readers who know how computers work but not how
          machine-learning models are deployed. Terms with a dotted underline on other pages open a short definition
          from this list. The definitions describe how EdgeBench uses each term; the measurements themselves are on
          the other pages.
        </p>
        <nav aria-label="Glossary groups">
          <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
            {GLOSSARY_GROUPS.map((g) => (
              <li key={g.id}>
                <a href={`#group-${g.id}`} className="text-accent hover:text-accent-hover hover:underline">
                  {g.title}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      </section>

      {GLOSSARY_GROUPS.map((g) => (
        <section key={g.id} aria-labelledby={`group-${g.id}`} className="flex flex-col gap-3">
          <h2 id={`group-${g.id}`} className="glossary-entry text-xl font-semibold tracking-tight">
            {g.title}
          </h2>
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            {glossaryGroupEntries(g.id).map((entry) => (
              <Entry key={entry.id} entry={entry} />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}
