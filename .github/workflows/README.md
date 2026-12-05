# .github/workflows

- `ci.yml`: continuous integration (Python validator and hygiene check on Linux,
  Windows x64 and ARM64 builds with the `unit` and `ort` tests, the `npu` tests on
  ARM64, which must all skip there, x64 coverage).
  Described in [docs/setup.md](../../docs/setup.md#continuous-integration).
- `dashboard.yml`: the results website in `dashboard/` (site data against its
  schemas, lint, type-check, static build); runs when the site, its data or
  schemas, the data builder or the workflow change.
  Described in [docs/setup.md](../../docs/setup.md#continuous-integration).
