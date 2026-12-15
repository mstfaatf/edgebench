/**
 * Every repository file and documentation page the site links to, in one place.
 *
 * Pages refer to these by key (<SourceFiles keys={[...]} />, docLink("...")), never by a path written in the page,
 * so `npm run check-source-links` can verify that every path exists in the repository and every documentation
 * anchor exists in its page. A moved or renamed file therefore fails CI instead of leaving a dead link.
 *
 * This module has no imports and uses only syntax Node can run directly (like glossary.ts), so the check
 * script imports it as it is.
 */

/** Paths relative to the repository root. A trailing slash marks a directory. */
export const SOURCE_FILES = {
  // ---------------------------------------------------------------- models: PyTorch
  exportModels: "scripts/export_models.py",
  onnxExport: "scripts/common/onnx_export.py",
  modelRegistry: "scripts/common/model_registry.py",
  modelManifest: "models/manifest.json",
  modelRecipe: "scripts/common/model_recipe.py",
  // ---------------------------------------------------------------- models: folding and INT8
  foldModels: "scripts/fold_models.py",
  onnxFold: "scripts/common/onnx_fold.py",
  quantizeModels: "scripts/quantize_models.py",
  onnxQuantize: "scripts/common/onnx_quantize.py",
  onnxPrune: "scripts/common/onnx_prune.py",
  // ---------------------------------------------------------------- the autoencoder
  trainNotebook: "notebooks/train_autoencoder.ipynb",
  notebooksReadme: "notebooks/README.md",
  autoencoderDesign: "scripts/common/autoencoder.py",
  autoencoderPipeline: "scripts/common/autoencoder_pipeline.py",
  prepareAutoencoder: "scripts/prepare_autoencoder.py",
  onnxCleanup: "scripts/common/onnx_cleanup.py",
  autoencoderSource: "models/sources/conv1d_autoencoder/",
  // ---------------------------------------------------------------- data, NumPy
  getData: "scripts/get_data.py",
  preprocess: "scripts/common/preprocess.py",
  timeseries: "scripts/common/timeseries.py",
  splitManifest: "datasets/nab-machine-temperature/splits.json",
  imagenetV2Manifest: "datasets/imagenetv2-matched-frequency/eval-full.tsv",
  calibrationManifest: "datasets/imagenette/calibration.tsv",
  makeReferences: "scripts/make_references.py",
  referenceOutputs: "scripts/common/reference_outputs.py",
  referenceModelsTest: "engine/tests/reference_models_test.cpp",
  batchEquivalenceSummary: "models/batch_equivalence.json",
  // ---------------------------------------------------------------- ONNX Runtime and the QNN execution provider
  bundlePins: "cmake/bundle-pins.json",
  fetchDeps: "scripts/fetch_deps.ps1",
  ortLoader: "engine/src/ort_loader.cpp",
  cpuProvider: "engine/src/cpu_provider.cpp",
  ortBenchSession: "engine/src/ort_bench_session.cpp",
  qnnProvider: "engine/src/qnn_provider.cpp",
  qnnEp: "engine/src/qnn_ep.cpp",
  npuOptions: "engine/src/npu_options.cpp",
  epContextCache: "engine/src/ep_context_cache.cpp",
  qnnProfile: "engine/src/qnn_profile.cpp",
  ortQnnPython: "scripts/common/ort_qnn.py",
  // ---------------------------------------------------------------- the C++ engine
  rootCmake: "CMakeLists.txt",
  cmakePresets: "CMakePresets.json",
  engineCmake: "engine/CMakeLists.txt",
  providerHeader: "engine/include/edgebench/provider.hpp",
  benchSessionHeader: "engine/include/edgebench/bench_session.hpp",
  benchmark: "engine/src/benchmark.cpp",
  stats: "engine/src/stats.cpp",
  scheduler: "engine/src/scheduler.cpp",
  suite: "engine/src/suite.cpp",
  suiteConfig: "engine/src/suite_config.cpp",
  suiteGate: "engine/src/suite_gate.cpp",
  resultJson: "engine/src/result_json.cpp",
  doctor: "engine/src/doctor.cpp",
  // ---------------------------------------------------------------- measurements and publishing
  fullSuiteConfig: "benchmarks/configs/full.json",
  topUpSuiteConfig: "benchmarks/configs/full_topup.json",
  resultsSchema: "schemas/benchmark-result.v1.2.0.schema.json",
  publishedLatency: "benchmarks/results/published/latency/",
  provenance: "benchmarks/results/published/latency/provenance.json",
  publishedAccuracy: "benchmarks/results/published/accuracy/",
  publishSuites: "scripts/publish_suites.py",
  validateResults: "scripts/validate_results.py",
  validateSuite: "scripts/validate_suite.py",
  checkMatrix: "scripts/check_matrix.py",
  evalAccuracy: "scripts/eval_accuracy.py",
  evalAnomaly: "scripts/eval_anomaly.py",
  accuracyStats: "scripts/common/accuracy_stats.py",
  anomalyStats: "scripts/common/anomaly_stats.py",
  imagenetEval: "scripts/common/imagenet_eval.py",
  // ---------------------------------------------------------------- site data and the website
  buildSiteData: "scripts/build_site_data.py",
  buildResultsTables: "scripts/build_results_tables.py",
  siteDataSchemas: "schemas/site-data/",
  publishedResults: "benchmarks/results/published/latency/results/",
  publishedSuites: "benchmarks/results/published/latency/suites/",
  spotCheckConfig: "benchmarks/configs/spot_check.json",
  compareWithPublished: "scripts/compare_with_published.py",
  verifyProvenance: "scripts/verify_provenance.py",
  requirementsCi: "requirements-ci.txt",
  contributing: "CONTRIBUTING.md",
  license: "LICENSE",
  dataLicense: "benchmarks/results/published/LICENSE",
  thirdPartyNotices: "THIRD_PARTY_NOTICES.md",
  siteData: "dashboard/data/",
  dashboardPackage: "dashboard/package.json",
  dashboardNextConfig: "dashboard/next.config.ts",
  dashboardData: "dashboard/lib/data.ts",
  dashboardStyles: "dashboard/app/globals.css",
  dashboardCharts: "dashboard/components/LatencyChart.tsx",
  dashboardValidateData: "dashboard/scripts/validate-data.mjs",
  dashboardReadme: "dashboard/README.md",
  dashboardTsconfig: "dashboard/tsconfig.json",
  dashboardGlossary: "dashboard/lib/glossary.ts",
  dashboardSourceLinks: "dashboard/lib/source-links.ts",
  dashboardScatter: "dashboard/components/AccuracyScatter.tsx",
  dashboardSustainedChart: "dashboard/components/SustainedChart.tsx",
  // ---------------------------------------------------------------- continuous integration
  ciWorkflow: ".github/workflows/ci.yml",
  dashboardWorkflow: ".github/workflows/dashboard.yml",
  coverageSummary: "scripts/coverage_summary.py",
  checkHygiene: "scripts/check_hygiene.py",
  checkLinks: "scripts/check_links.py",
  checkDocNumbers: "scripts/check_doc_numbers.py",
  // ---------------------------------------------------------------- Python environment and tests
  requirements: "requirements.txt",
  pyproject: "pyproject.toml",
  platformGuard: "scripts/common/platform_guard.py",
  checkEnv: "scripts/check_env.py",
  scriptsTests: "scripts/tests/",
  engineTests: "engine/tests/",
  // ---------------------------------------------------------------- top-level folders (the repository map)
  dirBenchmarks: "benchmarks/",
  dirCmake: "cmake/",
  dirDashboard: "dashboard/",
  dirDatasets: "datasets/",
  dirDocs: "docs/",
  dirEngine: "engine/",
  dirGithub: ".github/",
  dirMl: "ml/",
  dirModels: "models/",
  dirNotebooks: "notebooks/",
  dirSchemas: "schemas/",
  dirScripts: "scripts/",
  dirTools: "tools/",
} as const;

export type SourceKey = keyof typeof SOURCE_FILES;

/**
 * Repository files that are planned but do not exist yet. They are not checked or linked; when the
 * file is added, move its entry into SOURCE_FILES and link it from the page that names it.
 */
export const PLANNED_SOURCE_FILES = {
  citation: "CITATION.cff",
} as const;

/**
 * Documentation pages, optionally with an anchor ("methodology.md#spikes"), relative to docs/.
 * The check script verifies the page exists and that the anchor is a heading in it.
 */
export const DOC_LINKS = {
  methodology: "methodology.md",
  methodologyWhatIsTimed: "methodology.md#what-is-timed",
  methodologyFiles: "methodology.md#which-model-file-each-published-result-uses",
  methodologyInit: "methodology.md#initialization-and-the-ep-context-cache",
  methodologyAccelerator: "methodology.md#accelerator-time",
  methodologyTrials: "methodology.md#trial-structure",
  methodologyStatistics: "methodology.md#statistics",
  methodologySpikes: "methodology.md#spikes",
  methodologySystemState: "methodology.md#system-state",
  methodologyBurst: "methodology.md#burst-vs-sustained-latency",
  methodologyNotClaimed: "methodology.md#what-edgebench-does-not-claim",
  suite: "suite.md",
  suiteRunOrder: "suite.md#run-order",
  suiteRunIds: "suite.md#run-ids",
  suiteGate: "suite.md#pre-flight-gate",
  suiteThermal: "suite.md#thermal-baseline-and-recovery",
  suiteInFlight: "suite.md#in-flight-check",
  suiteManifest: "suite.md#the-manifest",
  suitePublishing: "suite.md#publishing-suite-results",
  suiteSpotCheck: "suite.md#checking-a-rerun-against-the-published-results",
  siteDataPublished: "site-data.md#published-latency-results",
  siteDataSets: "site-data.md#the-two-measurement-sets",
  siteDataAggregation: "site-data.md#how-values-are-aggregated",
  resultsLimitations: "results.md#limitations-and-open-questions",
  resultsSpikes: "results.md#variability-and-spikes",
  resultsReproducing: "results.md#reproducing",
  accuracy: "accuracy.md",
  accuracyCaveats: "accuracy.md#caveats",
  accuracyPaired: "accuracy.md#paired-comparisons",
  accuracyAnomaly: "accuracy.md#anomaly-detection",
  autoencoder: "autoencoder.md",
  modelsReference: "models.md#reference-outputs",
  modelsFolded: "models.md#normalization-folded-models",
  modelsInt8: "models.md#int8-qdq-models",
  modelsRecipes: "models.md#recipes-and-the-manifest",
  npu: "npu.md",
  npuCache: "npu.md#ep-context-cache",
  npuStrict: "npu.md#strict-mode",
  npuBatch: "npu.md#batch-size-and-int8-outputs",
  npuFolded: "npu.md#folded-and-external-int8-latency",
  resultsSchema: "results-schema.md",
  architecture: "architecture.md",
  architectureProvider: "architecture.md#provider",
  setup: "setup.md",
  setupCi: "setup.md#continuous-integration",
  setupPython: "setup.md#2-create-the-virtual-environment",
  setupModels: "setup.md#preparing-data-and-models",
  setupBuild: "setup.md#building-the-c-tools",
  siteDataBuild: "site-data.md#inputs-and-output",
  setupDependencies: "setup.md#3-install-dependencies",
  setupTestLabels: "setup.md#test-labels",
  setupX64: "setup.md#x64-and-ninja-builds-cpu-only",
  autoencoderColab: "autoencoder.md#why-training-happens-in-colab",
  feasibilityOverhead: "feasibility.md#73-host-overhead-breakdown",
} as const;

export type DocKey = keyof typeof DOC_LINKS;

/**
 * The repository path of the JSON schema a site data file follows ("headline", "1.1.0"). The check script
 * verifies it exists for every file in dashboard/data/.
 */
export function siteDataSchemaPath(dataset: string, version: string): string {
  return `schemas/site-data/${dataset}.v${version}.schema.json`;
}
