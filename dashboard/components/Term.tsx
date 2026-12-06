import { TermPopover } from "@/components/TermPopover";
import { glossaryEntry, type GlossaryId } from "@/lib/glossary";

/**
 * A glossary term in running text: <Term id="int8">INT8</Term>. Activating it shows the entry's short
 * definition and a link to /glossary#id. Use it on the first meaningful use of a term on a page.
 * Only the entry's short text reaches the browser; the glossary itself stays on the server.
 */
export function Term({ id, children }: { id: GlossaryId; children?: React.ReactNode }) {
  const entry = glossaryEntry(id);
  return (
    <TermPopover id={entry.id} term={entry.term} short={entry.short}>
      {children ?? entry.term}
    </TermPopover>
  );
}
