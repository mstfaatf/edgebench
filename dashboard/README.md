# dashboard

The EdgeBench results website: a static [Next.js](https://nextjs.org/) site
(App Router, TypeScript, Tailwind CSS, Recharts) that shows the published CPU
vs NPU measurements, live at <https://edgebench-npu.vercel.app/>. It has no backend: `npm run build` exports plain HTML, CSS
and JavaScript to `out/`.

## Data

The site reads the JSON files in `data/` at build time. They are generated from
the published results by `scripts/build_site_data.py` and are never edited by
hand; CI checks that they match what the builder produces. Every dataset and
field is described in [docs/site-data.md](../docs/site-data.md), and each file
follows its schema in [`schemas/site-data/`](../schemas/site-data/).

The site displays values exactly as the data holds them. It does not compute,
aggregate or round results: speedups, their ranges, accuracies, deltas, p-values,
throughputs and their display strings come from the builder. The model pages are generated at build time from the
models listed in `data/meta.json`; there is no model list in the code. To
change what is shown, change the builder (and the
dataset's schema version), then regenerate:

```powershell
.\.venv\Scripts\python.exe scripts\build_site_data.py     # from the repository root
```

Code layout:

| Path | Content |
|---|---|
| `lib/data.ts` | TypeScript types mirroring the schemas, typed loaders (each checks the dataset name and schema version it expects) and lookups. All pages read data through it. |
| `lib/labels.ts` | Wording for the data's identifiers (task, configuration details, speedup and comparison names). |
| `lib/colors.ts` | The one color per configuration (CPU FP32, CPU INT8, NPU INT8, NPU FP16) for light and dark mode, used by every chart. Each is at least 3:1 against the page and card backgrounds in both modes, none is red, pink or orange (the accent), and they stay apart under color-vision-deficiency simulation. |
| `app/globals.css` | The theme tokens: page, surface, ink and the brand accent (`--accent` for text, `--accent-hover`, `--accent-fill` for fills, borders and focus rings, `--on-accent` for text on a fill; Tailwind names `accent`, `accent-hover`, `accent-fill`, `on-accent`). Components use only these tokens. |
| `public/brand/` | The master logo (`edgebench-logo.svg`, plus a 512 px PNG). `scripts/generate-brand-images.mjs` writes the icons, the touch icon, `favicon.ico` and the 1200 x 630 social preview next to it before every dev start and build; those are generated and not committed. The preview's headline number is the NPU speedup range from `data/headline.json`. |
| `lib/site.ts` | Repository link, dataset tag, navigation. |
| `lib/glossary.ts` | The glossary: one plain-language definition per term (`id`, `term`, `aliases`, `group`, `short`, `long`, optional `analogy` and `related` ids, and `toolCard` for a tool with a card on the How it's built page, whose "What it is" text is the entry's `short`). Definitions follow the docs and hold no measurements. An unknown `related` id is a type error; duplicate ids or terms fail the build and `npm run check-glossary`. |
| `components/` | Shared components: the grouped bar chart used for latency and throughput, the per-window latency lines of the sustained-load page (`SustainedChart.tsx`), a paired bar chart (`PairedBarChart.tsx`: two values per category in one configuration's color, outlined against solid, on a linear axis), the accuracy-against-latency scatter plot, the summary box at the top of each page (`PlainEnglish.tsx`: accent border, larger text, no label), the logo (`Logo.tsx`, inline SVG), the "CPU or NPU? When each one wins" verdict (`Verdict.tsx`, shown on the home page and the Start here page; every number is a display string from the data), the main navigation (`SiteNav.tsx`: an inline list from 1280 px up, where all ten items fit on one line, below that a menu button whose panel takes focus and closes on Escape, a click outside, focus leaving it or a page change), and `<Term id="...">`, which underlines a glossary term in running text and opens its short definition (click, tap, Enter or Space; Escape or a click outside closes it) with a link to the glossary. `id` must be a glossary id, so an unknown term is a type error. |
| `app/` | Pages and the shared layout: the home page (`page.tsx`), the Start here walkthrough (`start/page.tsx`), the models index (`models/page.tsx`), one page per model (`models/[id]/page.tsx`), accuracy against speed (`accuracy/page.tsx`), graph variants (`variants/page.tsx`: folded against external normalization and graph finalization mode 1), sustained load (`sustained/page.tsx`) the methodology (`methodology/page.tsx`), how it is built (`how-its-built/page.tsx`: the pipeline diagram, the tools section from `components/ToolsSection.tsx` with an at-a-glance table and one card per tool, and the stages with their source files), the downloads page (`downloads/page.tsx`: the published dataset, the data files, the commands to check the results, license) and the glossary (`glossary/page.tsx`, one anchor per entry, e.g. `/glossary#int8`) and the about page (`about/page.tsx`: the author, why and what, credits, a suggested citation; the author's details are in `lib/site.ts`). |
| `scripts/validate-data.mjs` | Checks every file in `data/` against its schema. |
| `lib/source-links.ts` | Every repository file and documentation page (with anchor) the site links to, by key. Pages refer to keys, never to written paths. |
| `scripts/check-source-links.mjs` | Fails if a linked file or directory does not exist, a documentation anchor is not a heading of its page, or a key is unused. Needs Node 22.18 or later. |
| `scripts/copy-data.mjs` | Copies `data/*.json` into `public/data/` before `npm run dev` and `npm run build`, so the export serves them at `/data/<name>.json`. `public/data/` is generated and not committed. |
| `scripts/generate-brand-images.mjs` | Renders the PNG icons, the touch icon, `favicon.ico` and the social preview image from the master logo and the data (see `public/brand/`). |
| `scripts/check-served-data.mjs` | After a build: fails unless `out/data/` holds exactly the files of `data/`, byte for byte. |
| `scripts/check-glossary.mjs` | Checks the glossary (unique ids and terms, every `related` id exists, no empty group) and prints the entries per group. Needs Node 22.18 or later, which runs `lib/glossary.ts` directly. |

## Running locally

Node.js 20.9 or later (`.nvmrc` names the version CI uses). From this directory:

```powershell
npm ci                    # install the locked dependencies
npm run dev               # development server on http://localhost:3000
npm run build             # static export to out/
npx serve@14 out          # serve the export on http://localhost:3000 (or any static file server)
```

Checks (CI runs all of them, see `.github/workflows/dashboard.yml`):

```powershell
npm run validate-data     # data/ against schemas/site-data/
npm run check-glossary    # lib/glossary.ts
npm run check-source-links  # lib/source-links.ts against the repository
npm run check-served-data # out/data/ is identical to data/ (after npm run build)
npm run lint              # ESLint with Next.js's rules
npm run typecheck         # tsc --noEmit
npm run build
```

## Deployment

The site is deployed on [Vercel](https://vercel.com/) as a static export, with
the project's root directory set to `dashboard`. Vercel runs `npm run build`
and serves `out/`; every push to `main` deploys again, so the site always shows
the data committed on `main`.
