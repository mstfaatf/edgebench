/**
 * The short plain-language summary at the top of a page: what the page shows and its main point.
 * Set apart by an accent border and slightly larger text; it carries no label.
 */
export function PlainEnglish({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-hairline border-l-4 border-l-accent-fill bg-surface px-4 py-3">
      <p className="text-lg leading-relaxed">{children}</p>
    </div>
  );
}
