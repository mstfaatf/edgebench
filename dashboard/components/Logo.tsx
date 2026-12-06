/** The EdgeBench mark, inline so it takes the brand fill in both color schemes. Decorative: the wordmark sits next to it. */
export function Logo({ className }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      data-brand-logo
      focusable="false"
      viewBox="98 108 1058 1040"
      className={className}
      fill="var(--accent-fill)"
    >
      <g>
        {[298, 412, 530, 647, 765, 878].map((x, i) => {
          const w = [77, 76, 75, 75, 74, 77][i] ?? 75;
          return (
            <g key={x}>
              <rect x={x} y="108" width={w} height="160" rx={w / 2} />
              <rect x={x} y="990" width={w} height="158" rx={w / 2} />
            </g>
          );
        })}
        {[313, 430, 546, 662, 778, 894].map((y, i) => {
          const h = i === 4 ? 69 : 67;
          return (
            <g key={y}>
              <rect x="98" y={y} width="170" height={h} rx={h / 2} />
              <rect x="986" y={y} width="170" height={h} rx={h / 2} />
            </g>
          );
        })}
      </g>
      <path
        fillRule="evenodd"
        d="M302,215H952A95,95 0 0 1 1047,310V950A95,95 0 0 1 952,1045H302A95,95 0 0 1 207,950V310A95,95 0 0 1 302,215ZM333,331H450V451H333ZM333,508H450V600H333ZM333,655H450V745H333ZM333,802H450V920H333ZM505,331H599V451H505ZM505,508H599V600H505ZM505,655H599V745H505ZM505,802H599V920H505ZM655,331H748V451H655ZM655,508H748V600H655ZM655,655H748V745H655ZM655,802H748V920H655ZM804,331H921V451H804ZM804,508H921V600H804ZM804,655H921V745H804ZM804,802H921V920H804Z"
      />
    </svg>
  );
}
