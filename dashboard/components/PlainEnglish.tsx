/** The short plain-language summary at the top of a page: what the page shows and its main point. */
export function PlainEnglish({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-hairline border-l-4 border-l-accent bg-surface px-4 py-3">
      <p className="text-xs font-semibold tracking-wide text-ink-secondary uppercase">In plain English</p>
      <p className="mt-1 leading-relaxed">{children}</p>
    </div>
  );
}
