import { DOC_LINKS, SOURCE_FILES, type DocKey, type SourceKey } from "@/lib/source-links";
import { REPO_URL, docUrl } from "@/lib/site";

const LINK = "text-accent hover:text-accent-hover underline-offset-2 hover:underline";

/** The GitHub address of a repository file or directory named in lib/source-links.ts. */
export function sourceUrl(key: SourceKey, ref = "main"): string {
  const path = SOURCE_FILES[key];
  return `${REPO_URL}/${path.endsWith("/") ? "tree" : "blob"}/${ref}/${path.replace(/\/$/, "")}`;
}

/** One repository path as a link; the path itself is the link text. */
export function SourceFile({ file }: { file: SourceKey }) {
  return (
    <a href={sourceUrl(file)} className={`${LINK} font-mono text-[0.9em] break-words`}>
      {SOURCE_FILES[file]}
    </a>
  );
}

/** A repository path as a link that opens it at a given tag or branch; the path is the link text. */
export function SourceFileAt({ file, at }: { file: SourceKey; at: string }) {
  return (
    <a href={sourceUrl(file, at)} className={`${LINK} font-mono text-[0.9em] break-words`}>
      {SOURCE_FILES[file]}
    </a>
  );
}

/** A list of repository files, each linked, under a short label. */
export function SourceFiles({ files, label = "Key files" }: { files: SourceKey[]; label?: string }) {
  return (
    <div className="text-sm">
      <p className="font-medium text-ink-secondary">{label}</p>
      <ul className="mt-1 flex flex-col gap-1">
        {files.map((f) => (
          <li key={f} className="min-w-0">
            <SourceFile file={f} />
          </li>
        ))}
      </ul>
    </div>
  );
}

/** A link to a documentation page of the repository (docs/…), named in lib/source-links.ts. */
export function DocLink({ doc, children }: { doc: DocKey; children: React.ReactNode }) {
  return (
    <a href={docUrl(DOC_LINKS[doc])} className={LINK}>
      {children}
    </a>
  );
}

/** "Read more: <doc link>" line closing a section. */
export function ReadMore({ docs }: { docs: { doc: DocKey; label: string }[] }) {
  return (
    <p className="text-sm text-ink-secondary">
      Full detail on GitHub:{" "}
      {docs.map((d, i) => (
        <span key={d.doc}>
          {i > 0 && ", "}
          <DocLink doc={d.doc}>{d.label}</DocLink>
        </span>
      ))}
      .
    </p>
  );
}
