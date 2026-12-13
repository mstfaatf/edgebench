# Contributing to EdgeBench

Thanks for your interest. This guide covers what the project is (and is not),
how to set up and check your changes, and how to add a model, add an execution
provider or share results from your own device. It links to the detailed
documentation instead of repeating it.

## Scope

EdgeBench benchmarks **CPU vs NPU inference on Windows on Snapdragon**
(Windows 11 ARM64, ONNX Runtime CPU and Qualcomm QNN execution providers). It
has been tested on one device, a Surface Laptop 7 with a Snapdragon X Plus; the
published numbers come from that laptop only.

Out of scope, so please do not open pull requests for them:

- Intel or AMD CPUs and NPUs, and x64 measurements (an x64 build exists only so
  continuous integration can run the tests; results from it are not
  representative).
- Linux, macOS and Android.
- NPUs that are not Qualcomm's, and GPU execution.
- Other inference runtimes than ONNX Runtime.

Bug fixes, tests, documentation, new models, support for other Snapdragon
devices and results from other Snapdragon devices are welcome. For anything
larger than a fix, please open an issue first so we can agree on the approach.

## Development setup

You need Windows 11 on Snapdragon, Visual Studio 2022 or newer with the C++
workload and the ARM64 build tools, PowerShell, and a **native ARM64** Python
3.12 (an x64 Python runs under emulation and gives wrong results; the scripts
refuse to run there). [docs/setup.md](docs/setup.md) has every step:

1. Python environment: [docs/setup.md#python](docs/setup.md#python), then
   `scripts\check_env.py` to confirm it.
2. Dependencies and build: [docs/setup.md#building-the-c-tools](docs/setup.md#building-the-c-tools)
   (`scripts\fetch_deps.ps1`, then `cmake --preset arm64-release` and
   `cmake --build --preset arm64-release` from a Visual Studio developer shell).
3. Data and models, only if you work on models or accuracy:
   [docs/setup.md#preparing-data-and-models](docs/setup.md#preparing-data-and-models).
4. `edgebench doctor` checks the machine ([docs/cli.md](docs/cli.md),
   [docs/npu.md](docs/npu.md)).

Scripts that run models or measure the machine require native ARM64 and exit
with code 2 otherwise. Tools that only read files (the validators, the site
data builder) run on any OS.

## Running the checks

Run these before opening a pull request. They are what
[continuous integration](docs/setup.md#continuous-integration) runs; the
workflow files are `.github/workflows/ci.yml` and
`.github/workflows/dashboard.yml`.

**Python and repository checks** (from the repository root, in the `.venv`;
any OS works with `requirements-ci.txt`):

```powershell
python -m pytest scripts/tests
python scripts/validate_results.py --strict docs/examples benchmarks/results/published
python scripts/validate_accuracy.py benchmarks/results/published/accuracy
python scripts/verify_provenance.py
python scripts/check_matrix.py benchmarks/results/published/latency --no-table
python scripts/build_site_data.py --check
python scripts/build_results_tables.py --check
python scripts/check_doc_numbers.py
python scripts/check_links.py
python scripts/check_hygiene.py
```

CI runs a fixed list of test files rather than the whole folder (some tests
need prepared models and skip without them); the exact list is in
[docs/setup.md](docs/setup.md#continuous-integration).

**C++ build and tests** (from a Visual Studio developer shell; see
[docs/setup.md#test-labels](docs/setup.md#test-labels)):

```powershell
cmake --build --preset arm64-release
ctest --preset arm64-release -L "unit|ort" --output-on-failure --parallel 4
```

CI builds with `/W4 /WX`, so warnings fail the build. Tests carry a label for
what they need. `unit` and `ort` need nothing but the build and run
everywhere. `models` needs the exported models and skips without them. `npu`
needs a Snapdragon NPU: these tests skip, with a reason, on machines without
Qualcomm hardware (CI requires that they all skip there) and run one at a time
on a machine with one. A full `ctest --preset arm64-release -j4
--output-on-failure` on a Snapdragon laptop with the models prepared takes
about ten minutes. Name new test suites so they get the right label: suites
ending in `Models` or `Npu` get `models` or `npu`, all others `ort`.

**Dashboard checks** (from `dashboard/`, Node version in `dashboard/.nvmrc`):

```powershell
npm ci
npm run validate-data
npm run check-glossary
npm run check-source-links
npm run lint
npm run typecheck
npm run build
npm run check-served-data
```

The Dashboard workflow also greps the exported pages; the checks are listed in
[docs/setup.md](docs/setup.md#continuous-integration).

## Code layout

| Folder | What is in it |
|---|---|
| `engine/` | The C++ engine: `edgebench_core` library, the `edgebench` CLI and its tests ([docs/architecture.md](docs/architecture.md)) |
| `tools/` | Diagnostics: `ort_probe`, the QNN rejection check |
| `scripts/` | Python: dependency fetch, model export and quantization, accuracy evaluation, validators, the site data builder; `scripts/common/` holds the shared modules and `scripts/tests/` the tests |
| `models/` | The model manifest and the committed autoencoder source; model files are made locally |
| `datasets/` | Manifests of the evaluation and calibration data (the data is downloaded) |
| `schemas/` | JSON Schemas, one file per version, for results, accuracy, doctor, suite, recipe and site-data files |
| `benchmarks/` | Suite configurations (`configs/`) and results: `results/published/` is committed and hashed, `results/local/` is ignored |
| `dashboard/` | The static results website (Next.js) and its data (`dashboard/data/`) |
| `docs/` | Documentation: [setup](docs/setup.md), [CLI](docs/cli.md), [NPU](docs/npu.md), [methodology](docs/methodology.md), [site data](docs/site-data.md), [results schema](docs/results-schema.md) |
| `cmake/` | CMake modules and the pinned ONNX Runtime and QNN bundle (`bundle-pins.json`) |
| `notebooks/` | The Colab notebook that trains the autoencoder |

## Adding a model

The pipeline is: export FP32, fold the normalization into the first
convolution, quantize to INT8 QDQ, write recipes and the manifest, make the
reference outputs, measure accuracy. [docs/models.md](docs/models.md) describes
each step and [docs/setup.md](docs/setup.md#preparing-data-and-models) has the
commands.

1. Add a `ModelSpec` to `MODELS` in `scripts/common/model_registry.py`: the
   torchvision constructor or timm architecture, the weights pinned by SHA-256
   (and, for timm, Hugging Face revision), and the mean and std the weights
   were trained with. Models that cannot be exported on this machine (trained
   elsewhere) are imported instead; see the autoencoder in
   [docs/autoencoder.md](docs/autoencoder.md).
2. Export, fold and quantize it (all three accept `--model <name>`):

   ```powershell
   .\.venv\Scripts\python.exe scripts\export_models.py --model <name>
   .\.venv\Scripts\python.exe scripts\fold_models.py --model <name>
   .\.venv\Scripts\python.exe scripts\quantize_models.py --model <name>
   ```

3. Regenerate the recipe sidecars and commit the updated `models/manifest.json`.
   Recipes live next to each model file (`<name>.recipe.json`) and are built
   from the ONNX metadata; the manifest is the committed index with each file's
   SHA-256 and lineage ([docs/models.md](docs/models.md#recipes-and-the-manifest)):

   ```powershell
   .\.venv\Scripts\python.exe scripts\model_recipes.py
   .\.venv\Scripts\python.exe scripts\model_recipes.py --check
   ```

4. A new model must pass these checks before it is accepted:
   - `export_models.py --verify`, `fold_models.py --verify` and
     `quantize_models.py --verify` re-create every file in memory and must find
     it byte-identical to the manifest.
   - Fixed shapes, the logit tolerance against PyTorch and the batch-size
     checks that the export scripts run ([docs/models.md](docs/models.md#checks)).
   - Bit-identical outputs: `scripts\make_references.py` writes the reference
     outputs (CPU and NPU), and the C++ engine must reproduce every one bit for
     bit (`ReferenceModels`, `ReferenceModelsNpu`; [docs/models.md](docs/models.md#reference-outputs)).
     `make_references.py --check` fails on missing or stale references.
   - Accuracy: `scripts/eval_accuracy.py` plans a run for every model in the
     registry; run it for the new model (`--only <run id>`). INT8 and NPU
     results are compared with the FP32 CPU result on the same images, with
     confidence intervals and a paired test ([docs/accuracy.md](docs/accuracy.md)).
   - Batch equivalence: `make_references.py --batch-equivalence` records whether
     batch sizes above 1 compute the same outputs as batch 1.
5. If the model should appear on the website, add it to the suite
   configurations and the site data builder (see Site changes below); a model
   without published latency results is not shown.

## Adding an execution provider

The engine has no plugin system. A provider is a C++ class compiled into
`edgebench_core`, and adding one means editing a few files.

1. Implement `Provider` (`engine/include/edgebench/provider.hpp`): select the
   execution provider device (exactly one candidate), build the ONNX Runtime
   session options, fill `ProviderDescription` with every option that was set,
   and implement `create_session` and `record_placement`. `CpuProvider`
   (`cpu_provider.hpp`) is the shortest example; `QnnProvider`
   (`qnn_provider.hpp`) shows strict mode, backend checks and the
   context cache. Sessions share `OrtBenchSession`.
2. Register it: add a value to `ProviderKind` and `parse_provider()` in
   `run_config`, and a case in `make_provider()`.
3. Timing, statistics and result export only use `Provider::describe()` and
   `BenchSession`, so they need no change. The result schema records the
   provider, its options and where every node ran; if you need new fields, that
   is a schema version bump ([docs/results-schema.md](docs/results-schema.md)).

The design is described in [docs/architecture.md](docs/architecture.md#adding-a-provider).
Expected tests: unit tests for option parsing and error classification
(pure functions, no hardware), `ort`-label tests that run `edgebench run` with
the provider on the fixture models, and tests for the failure paths (provider
not available, unsupported node, backend missing), each with its exit code
([docs/cli.md](docs/cli.md) lists the exit-path tests). Tests that need the
hardware go in suites ending in `Npu` (or a new label added in
`engine/CMakeLists.txt`) and must skip with a reason where the hardware is
absent. If it computes in a numerically different way, compare its outputs with
saved reference outputs the way `ReferenceModelsNpu` does.

## Sharing results from another device

Results from other Snapdragon devices are welcome, but **do not open a pull
request that adds them to `benchmarks/results/published/`**. The published
data is a tagged dataset whose files are hashed (`provenance.json`,
`scripts/verify_provenance.py`) and licensed as one unit, so it is changed only
by the maintainers.

Instead, run the suite on your device and open an issue using the "Device
results" template, with the local results JSON attached:

1. Set up as described above and run `edgebench doctor`; it should pass.
2. Run the spot check, which repeats eight published configurations, and
   compare it with the published results ([docs/suite.md](docs/suite.md#checking-a-rerun-against-the-published-results)):

   ```powershell
   .\build\arm64-release\bin\Release\edgebench.exe suite benchmarks\configs\spot_check.json
   .\.venv\Scripts\python.exe scripts\compare_with_published.py benchmarks\results\local\suites\<spot_check directory>
   ```

   For the complete experiment use `benchmarks\configs\full.json` (about five
   hours).
3. The suite's pre-flight gate decides whether the results are valid for
   publication: AC power, the Windows "Best performance" power mode, sleep
   timeouts longer than the run, an idle machine, a passing `doctor`, and a
   thermal baseline that the machine returns to before the runs
   ([docs/suite.md](docs/suite.md#pre-flight-gate)). Close other applications
   first. A suite that did not pass the gate is marked not publishable; share
   it anyway if you say so in the issue.
4. Attach the result files from `runs\<id>\*.json` (not `*_latest.json`) of the
   suite directory, or the whole suite directory zipped, and the
   `suite-manifest.json`. Check each file with
   `python scripts\validate_results.py <file>`. (`--strict` also fails on the
   `result_not_publishable` warning, so it only passes for suites that passed
   the gate.)

## Site changes

The website only displays data; it never computes it. Every number on a page
comes from `dashboard/data/*.json`, which `scripts/build_site_data.py`
generates from the published results. Do not compute statistics, ratios or
formatted numbers in TypeScript.

- A new number, range or formatted string (a "display string") is added in the
  builder, which also writes it to the data file. Changing the shape of a
  dataset bumps that dataset's schema version: add the new schema file in
  `schemas/site-data/` (keep the old one) and update `DATASET_VERSIONS`, the
  loaders in `dashboard/lib/data.ts` and [docs/site-data.md](docs/site-data.md).
- Regenerate the data with `python scripts\build_site_data.py` (and
  `build_results_tables.py` if README or `docs/results.md` tables change), then
  run the dashboard checks above.
- Pages open with a short plain-English summary under the title, wrap jargon in
  a glossary term (`<Term id="...">`) on its first use on the page (add the
  entry to `dashboard/lib/glossary.ts` first; see [dashboard/README.md](dashboard/README.md)),
  and take every number from the data, never typed into a page or the glossary.
- Links to repository files and documentation anchors go through
  `dashboard/lib/source-links.ts`; `check-source-links` verifies them.

## Commits and pull requests

- Write the commit message as a short imperative summary of what changed
  ("Add --htp-vtcm-mb to set the QNN HTP VTCM size for NPU runs"), then a
  paragraph on why if it is not obvious. One logical change per commit.
- Keep process talk out of code, comments, documentation and commit messages:
  no phase or task numbers, no names of tools that helped, no attribution
  trailers. `scripts/check_hygiene.py` checks this, including the commit
  messages of your branch.
- Do not commit generated or downloaded files (`build/`, `models/` files,
  `data/`, `third_party/`, `benchmarks/results/local/`); `.gitignore` already
  excludes them.

Before you open a pull request, check that:

- [ ] the checks above pass for the parts you changed (the pull request
      template repeats this list);
- [ ] new behavior has tests, and new C++ suites are named for their label;
- [ ] documentation is updated (CLI options in `docs/cli.md`, schema changes in
      `docs/results-schema.md`) and `check_links.py` and `check_doc_numbers.py` pass;
- [ ] you did not change `benchmarks/results/published/`;
- [ ] numbers in text come from data, not typed from memory.

## Licensing

EdgeBench's code is released under the [MIT License](LICENSE). The published
benchmark data in `benchmarks/results/published/` and `dashboard/data/` is
licensed under [CC BY 4.0](benchmarks/results/published/LICENSE). By
contributing you agree that your contribution is accepted under the same terms:
code and documentation under MIT, and any data you contribute under CC BY 4.0.
Third-party components keep their own licenses
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); do not commit files from
them.
