# dashboard

The EdgeBench results website: a static [Next.js](https://nextjs.org/) site
(App Router, TypeScript, Tailwind CSS, Recharts) that shows the published CPU
vs NPU measurements. It has no backend: `npm run build` exports plain HTML, CSS
and JavaScript to `out/`.

## Data

The site reads the JSON files in `data/` at build time. They are generated from
the published results by `scripts/build_site_data.py` and are never edited by
hand; CI checks that they match what the builder produces. Every dataset and
field is described in [docs/site-data.md](../docs/site-data.md), and each file
follows its schema in [`schemas/site-data/`](../schemas/site-data/).

The site displays values exactly as the data holds them. It does not compute,
aggregate or round results: speedups, their ranges and their display strings
come from the builder. To change what is shown, change the builder (and the
dataset's schema version), then regenerate:

```powershell
.\.venv\Scripts\python.exe scripts\build_site_data.py     # from the repository root
```

Code layout:

| Path | Content |
|---|---|
| `lib/data.ts` | TypeScript types mirroring the schemas, typed loaders (each checks the dataset name and schema version it expects) and lookups. All pages read data through it. |
| `lib/colors.ts` | The one color per configuration (CPU FP32, CPU INT8, NPU INT8, NPU FP16) for light and dark mode, used by every chart. |
| `lib/site.ts` | Repository link, dataset tag, navigation. |
| `components/` | Shared components (the latency bar chart). |
| `app/` | Pages and the shared layout. |
| `scripts/validate-data.mjs` | Checks every file in `data/` against its schema. |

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
npm run lint              # ESLint with Next.js's rules
npm run typecheck         # tsc --noEmit
npm run build
```

## Deployment

The site is deployed on [Vercel](https://vercel.com/) as a static export, with
the project's root directory set to `dashboard`. Vercel runs `npm run build`
and serves `out/`; every push to `main` deploys again, so the site always shows
the data committed on `main`.
