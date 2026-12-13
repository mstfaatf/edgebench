## What this changes and why

## Checklist

See [CONTRIBUTING.md](../CONTRIBUTING.md) for the commands.

- [ ] The change is in scope: Windows on Snapdragon, CPU and Qualcomm NPU.
- [ ] Python checks pass: `pytest` for the touched tests, `validate_results.py --strict`, `verify_provenance.py`, `build_site_data.py --check`, `build_results_tables.py --check`, `check_doc_numbers.py`, `check_links.py`, `check_hygiene.py`.
- [ ] C++ changes build with `/W4 /WX` and `ctest -L "unit|ort"` passes; NPU tests were run on a Snapdragon device, or this change does not touch them.
- [ ] Dashboard changes pass `validate-data`, `check-glossary`, `check-source-links`, `lint`, `typecheck`, `build` and `check-served-data`.
- [ ] New behavior has tests; new C++ test suites are named for their label (`...Models`, `...Npu`).
- [ ] Documentation is updated (`docs/cli.md` for options, `docs/results-schema.md` and a schema version bump for result changes, `docs/site-data.md` for site data).
- [ ] Site numbers come from `scripts/build_site_data.py`, not from TypeScript.
- [ ] `benchmarks/results/published/` is not changed (share results from another device in an issue).
- [ ] Commit messages describe the change; no generated or downloaded files are committed.
