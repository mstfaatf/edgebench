# dashboard

Static Next.js dashboard for browsing benchmark results from
`benchmarks/results/`. Not yet initialized.

`data/` holds the datasets the site reads: JSON files built from the published
results by `scripts/build_site_data.py` (do not edit them by hand; CI checks they
are current). Every dataset and field: [docs/site-data.md](../docs/site-data.md).
