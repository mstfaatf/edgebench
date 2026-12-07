/**
 * The range a value varied over, as small text under the value. Ranges used to appear only as hover titles, which
 * touch screens and keyboards cannot reach; this keeps them in the page text. The visually hidden "range" word
 * gives screen readers the meaning of the two numbers.
 */
export function RangeNote({ children }: { children: React.ReactNode }) {
  return (
    <span className="relative block text-xs font-normal text-ink-secondary">
      <span className="sr-only">range </span>
      {children}
    </span>
  );
}
