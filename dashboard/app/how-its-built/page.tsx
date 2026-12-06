import type { Metadata } from "next";
import Link from "next/link";

import { PageSection as Section } from "@/components/PageSection";
import { PipelineDiagram } from "@/components/PipelineDiagram";
import { PlainEnglish } from "@/components/PlainEnglish";
import { DocLink, SourceFile, SourceFiles } from "@/components/SourceLinks";
import { Term } from "@/components/Term";
import { getMeta } from "@/lib/data";
import type { SourceKey } from "@/lib/source-links";

export function generateMetadata(): Metadata {
  return {
    alternates: { canonical: "/how-its-built/" },
    title: "How it’s built",
    description:
      "The pipeline behind the benchmark, from pretrained models to this website: which tool does each stage " +
      "(PyTorch, Keras, NumPy, ONNX Runtime, the Qualcomm QNN execution provider, a C++ engine, pandas, GitHub Actions, " +
      "Next.js) and the source files that show it.",
  };
}

const LINK = "text-accent hover:text-accent-hover underline-offset-2 hover:underline";

/** One tool in one stage: what it does here and why, and the files that show it. */
function Tool({
  name,
  files,
  children,
}: {
  name: React.ReactNode;
  files: SourceKey[];
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-2 rounded-lg border border-hairline bg-surface px-4 py-3">
      <h3 className="font-semibold">{name}</h3>
      <div className="flex flex-col gap-2 leading-relaxed">{children}</div>
      <SourceFiles files={files} />
    </div>
  );
}

const FOLDERS: { dir: SourceKey; holds: React.ReactNode }[] = [
  {
    dir: "dirBenchmarks",
    holds: "Suite configurations (configs/) and results. The published results are committed; local runs are not.",
  },
  { dir: "dirCmake", holds: "CMake modules and the pinned versions and checksums of the native dependencies." },
  { dir: "dirDashboard", holds: "This website: the Next.js project and the data files it shows." },
  {
    dir: "dirDatasets",
    holds:
      "Manifests of which images and time-series windows are used for calibration and evaluation. The data itself is " +
      "downloaded by a script and not committed.",
  },
  { dir: "dirDocs", holds: "Documentation: setup, command line, methodology, results, accuracy, schemas." },
  { dir: "dirEngine", holds: "The C++ benchmark engine: headers, sources and tests." },
  { dir: "dirGithub", holds: "GitHub Actions workflows." },
  {
    dir: "dirMl",
    holds: "Short notes on where each model-preparation step lives; the code itself is in scripts/.",
  },
  {
    dir: "dirModels",
    holds:
      "The model manifest, the batch-equivalence summary and the autoencoder’s committed source files. Exported and " +
      "quantized model files are generated locally and not committed.",
  },
  { dir: "dirNotebooks", holds: "The Google Colab notebook that trains the autoencoder." },
  { dir: "dirSchemas", holds: "JSON schemas for results, suites, accuracy, model recipes, health reports and the site data." },
  {
    dir: "dirScripts",
    holds:
      "Python tooling: data download, model export and quantization, accuracy evaluation, validators, publishing and the " +
      "site-data builder, with their tests.",
  },
  { dir: "dirTools", holds: "Small diagnostic programs used while checking that the NPU path works." },
];

export default function HowItsBuiltPage() {
  const meta = getMeta();

  return (
    <div className="flex flex-col gap-10">
      <div className="flex flex-col gap-4">
        <h1 className="text-3xl font-semibold tracking-tight">How it’s built</h1>
        <PlainEnglish>
          The benchmark is a pipeline of seven stages: get trained models, convert them to one common file format, shrink
          them to 8-bit numbers, time them on the CPU and the NPU with a purpose-built C++ program, measure how accurate
          they are, combine the results into published data files, and show those files on this website. This page names
          the tool behind each stage and links to the source files that prove it. Setup steps for reproducing it are in the{" "}
          <DocLink doc="setup">setup guide</DocLink>.
        </PlainEnglish>
      </div>

      <PipelineDiagram />

      <Section id="get-models" title="1. Get models">
        <p className="leading-relaxed">
          The three image classifiers come as published pretrained weights. The fourth model, a small autoencoder for
          time-series anomaly detection, is trained from scratch. A download script fetches the datasets (a small image
          set for calibration, ImageNetV2 for evaluation, and a machine-temperature series) and checks each download
          against a recorded <Term id="sha-256">SHA-256</Term>.
        </p>
        <div className="flex flex-col gap-4">
          <Tool name={<Term id="pytorch">PyTorch</Term>} files={["modelRegistry", "onnxExport", "getData"]}>
            <p>
              Loads the weights of MobileNetV2 and ResNet-18 (through torchvision) and EfficientNet-Lite0 (through timm).
              Each weight file is verified by SHA-256 and each model’s preprocessing constants are checked against the ones
              the library itself reports. PyTorch was used because the models are published as PyTorch weights, and it runs
              natively on Windows on Arm.
            </p>
          </Tool>
          <Tool
            name={<Term id="tensorflow-keras">TensorFlow and Keras</Term>}
            files={["trainNotebook", "notebooksReadme", "autoencoderDesign", "autoencoderSource"]}
          >
            <p>
              Train the Conv1D autoencoder. TensorFlow has no native build for Windows on Arm, so training runs in a notebook
              in Google Colab; only the exported ONNX files and their reference outputs come back to the repository, and
              TensorFlow is never installed on the benchmark machine. The notebook builds its Keras model from the same
              architecture definition the repository’s own tests use, and converts it to ONNX with tf2onnx at each batch
              size. Details: <DocLink doc="autoencoder">the autoencoder write-up</DocLink>.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="export" title="2. Export to ONNX">
        <p className="leading-relaxed">
          Every model is converted to <Term id="onnx">ONNX</Term>, a model file format that <Term id="onnx-runtime">ONNX Runtime</Term> can
          run on both the CPU and the NPU, with fixed input shapes (the NPU needs them) and one file per batch size.
        </p>
        <div className="flex flex-col gap-4">
          <Tool name="PyTorch export and checks" files={["exportModels", "onnxExport", "modelManifest", "modelRecipe"]}>
            <p className="text-sm text-ink-secondary">
              Recipes and the manifest: <DocLink doc="modelsRecipes">how every file’s provenance is recorded</DocLink>.
            </p>
            <p>
              PyTorch’s ONNX exporter writes each file. The exported model is then run in ONNX Runtime and its outputs compared
              with PyTorch’s on a set of real images, and the file’s checksum, size and settings are written to a manifest that
              also records which file was made from which.
            </p>
          </Tool>
          <Tool name={<>ONNX graph edits (<Term id="folded-normalization">folding</Term>)</>} files={["foldModels", "onnxFold", "onnxPrune"]}>
            <p>
              The folded variants are produced by rewriting the ONNX graph itself with the <code>onnx</code> Python package and NumPy:
              the normalization is merged into the first convolution and the image border is padded with the channel mean, so the
              result matches the original model while taking plain pixels. A separate step removes unused nodes left behind by quantization.
            </p>
          </Tool>
          <Tool
            name="The autoencoder’s graph"
            files={["autoencoderPipeline", "prepareAutoencoder", "onnxCleanup"]}
          >
            <p>
              The files from Colab are checked against pinned checksums, and the converter’s layer-by-layer graph is rewritten into
              a shorter equivalent one that gives bit-identical results. This part is plain ONNX and NumPy code; it needs no TensorFlow.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="quantize" title="3. Quantize to INT8">
        <p className="leading-relaxed">
          <Term id="quantization">Quantization</Term> turns the 32-bit models into 8-bit ones. The NPU runs these directly, and
          they are smaller and faster on the CPU too.
        </p>
        <div className="flex flex-col gap-4">
          <Tool
            name={
              <>
                ONNX Runtime’s quantization tools (<Term id="per-channel-quantization">per-channel</Term> recipe)
              </>
            }
            files={["quantizeModels", "onnxQuantize", "calibrationManifest"]}
          >
            <p className="text-sm text-ink-secondary">
              The recipe in full: <DocLink doc="modelsInt8">INT8 QDQ models</DocLink>.
            </p>
            <p>
              Each model is prepared with ONNX Runtime’s QNN-specific configuration (<code>get_qnn_qdq_config</code>, per-channel,
              signed 8-bit weights) and quantized with <code>quantize_static</code> into the <Term id="qdq">QDQ</Term> form the
              NPU’s execution provider accepts. The <Term id="calibration">calibration</Term> data is a fixed list of images read as
              NumPy arrays; the batch-4 and batch-8 files reuse the batch-1 ranges, so all batch sizes quantize the same way.
            </p>
          </Tool>
          <Tool name={<Term id="numpy">NumPy</Term>} files={["preprocess", "timeseries", "makeReferences", "referenceOutputs"]}>
            <p>
              The shared preprocessing (resize, crop, scale), the time-series windows and their normalization, and the generated
              inputs are NumPy code, so the same arrays feed the quantizer, the accuracy evaluation and the reference outputs.
              The reference outputs saved for every model file are what the C++ engine’s results are later compared with.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="benchmark" title="4. Benchmark on the CPU and the NPU">
        <p className="leading-relaxed">
          The timing is done by <code>edgebench</code>, a C++ program. Its commands run one configuration, run a whole experiment
          plan (a suite) with its pre-flight checks, and check the machine (<code>doctor</code>). The{" "}
          <Link href="/methodology/" className={LINK}>
            Methodology page
          </Link>{" "}
          describes what it measures; this section is about how it is built.
        </p>
        <div className="flex flex-col gap-4">
          <Tool
            name={
              <>
                C++ engine and <Term id="cmake">CMake</Term>
              </>
            }
            files={["rootCmake", "cmakePresets", "engineCmake", "providerHeader", "benchSessionHeader", "benchmark", "stats", "suite", "suiteConfig", "suiteGate", "scheduler", "resultJson", "doctor"]}
          >
            <p>
              The engine separates what depends on the device from what does not. A <code>Provider</code> interface (implemented by a
              CPU provider and an NPU provider) configures ONNX Runtime for one device and creates a session; everything after that — the
              inputs, the timed call, the statistics, the result file — is shared, so both devices are timed by the same code. The
              feasibility study also measured less host overhead per call from C++ than from Python, which is why the timed path is
              C++. CMake builds it for Windows on Arm and, as a CPU-only build, for ordinary 64-bit Windows so the tests can run on
              standard hosted machines. Dependency versions and checksums are pinned in one file shared by the build and the fetch script.
            </p>
            <p className="text-sm text-ink-secondary">
              Design notes: <DocLink doc="architecture">engine architecture</DocLink>, <DocLink doc="architectureProvider">the provider interface</DocLink>,{" "}
              <DocLink doc="suite">experiment suites</DocLink>.
            </p>
          </Tool>
          <Tool
            name={<><Term id="onnx-runtime">ONNX Runtime</Term> and its <Term id="cpu">CPU</Term> provider</>}
            files={["ortLoader", "cpuProvider", "ortBenchSession", "bundlePins", "fetchDeps"]}
          >
            <p>
              ONNX Runtime {meta.onnxruntime} runs every model. The engine loads it from an explicit path and refuses a different version,
              so a copy installed elsewhere on the machine can never be picked up by accident; the Python tooling uses the same version.
              On the CPU it uses ONNX Runtime’s built-in CPU execution provider with an explicit thread count.
            </p>
          </Tool>
          <Tool
            name={<>Qualcomm <Term id="qnn">QNN</Term> <Term id="execution-provider">execution provider</Term> (the <Term id="npu">NPU</Term>)</>}
            files={["qnnProvider", "qnnEp", "npuOptions", "epContextCache", "qnnProfile", "ortQnnPython"]}
          >
            <p>
              The QNN execution provider {meta.qnn.ep_version} (QNN SDK {meta.qnn.sdk_version}) is a plug-in library registered at run time.
              The engine selects the NPU by device type and requires exactly one, sets the provider options (performance mode, FP16
              compute for the NPU FP16 configuration), and runs in <Term id="strict-mode">strict mode</Term> so no part of a model falls back
              to the CPU. Compiled graphs are saved and reloaded as <Term id="cached-init">EP contexts</Term>, keyed by everything they
              depend on, and a separate profiled session reads the NPU’s own execution time from the profile the backend writes. The Python
              scripts that evaluate accuracy also drive the NPU through this provider, using Qualcomm’s <code>onnxruntime-qnn</code> package.
            </p>
            <p className="text-sm text-ink-secondary">
              Details: <DocLink doc="npu">NPU runs</DocLink>.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="accuracy" title="5. Evaluate accuracy">
        <p className="leading-relaxed">
          Speed means little if the answers are wrong, so every model file is also scored, on the CPU and on the NPU.
        </p>
        <div className="flex flex-col gap-4">
          <Tool
            name="Python, NumPy and ONNX Runtime"
            files={["evalAccuracy", "evalAnomaly", "imagenetEval", "accuracyStats", "anomalyStats", "publishedAccuracy"]}
          >
            <p>
              The evaluation scripts run each file in ONNX Runtime (the CPU provider, and the QNN provider in strict mode), turn the
              outputs into predictions with NumPy, and compute accuracy with confidence intervals and paired significance tests. The
              statistics are small stdlib-only modules, so CI can test them anywhere. Results are written as schema-checked files.
            </p>
          </Tool>
          <Tool name={<><Term id="bit-identical">Bit-identical</Term> checks (C++ against Python)</>} files={["referenceModelsTest", "referenceOutputs", "batchEquivalenceSummary"]}>
            <p>
              A C++ test runs every model file through the engine’s own provider code and compares the outputs byte for byte with the
              saved Python references, on the CPU and on the NPU. This is what lets accuracy measured in Python stand for the engine
              that was timed.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="publish" title="6. Aggregate and publish">
        <p className="leading-relaxed">
          The measured results are checked, merged, and turned into the data files this website shows.
        </p>
        <div className="flex flex-col gap-4">
          <Tool name="Merging runs (Python standard library)" files={["publishSuites", "validateResults", "validateSuite", "checkMatrix", "provenance", "resultsSchema"]}>
            <p>
              The publishing script selects exactly three attempts per configuration whose own result is publishable, copies them byte
              for byte, and writes the <Term id="provenance">provenance</Term> file with the checksum of every file. It uses only the
              Python standard library, not pandas. Validators check every result against its <Term id="json-schema">schema</Term>.
            </p>
          </Tool>
          <Tool name={<Term id="pandas">pandas</Term>} files={["buildSiteData", "siteDataSchemas", "siteData", "buildResultsTables"]}>
            <p>
              One script reads the published results and their latency files into a table of attempts, groups it by model and
              configuration, takes medians and ranges over the repeated attempts, and writes the website’s data files, each checked
              against a versioned schema. It also writes the display strings (such as “14.2×”), so the website never calculates a
              number. A second script generates the tables of the results write-up from the same data, so the two cannot disagree.
            </p>
          </Tool>
          <Tool
            name={<><Term id="continuous-integration">GitHub Actions</Term> (continuous integration)</>}
            files={["ciWorkflow", "dashboardWorkflow", "coverageSummary", "checkHygiene", "checkLinks", "checkDocNumbers"]}
          >
            <p>
              On every push, one workflow validates the published results, rebuilds the site data and the results tables and fails if
              they differ from what is committed, and checks the documentation (links, quoted numbers). Build jobs compile the engine
              on 64-bit Windows and on Windows on Arm with warnings treated as errors, run its tests (the NPU tests are skipped on
              GitHub’s machines, which have no NPU), run the health check, and a coverage job reports test coverage. A second workflow
              checks the website. No measurement runs in CI.
            </p>
            <p className="text-sm text-ink-secondary">
              Details: <DocLink doc="setupCi">continuous integration</DocLink>.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="website" title="7. The website">
        <div className="flex flex-col gap-4">
          <Tool
            name={
              <>
                Next.js, TypeScript, Tailwind CSS and Recharts, deployed on Vercel
              </>
            }
            files={["dashboardPackage", "dashboardNextConfig", "dashboardData", "dashboardValidateData", "dashboardStyles", "dashboardCharts", "dashboardReadme"]}
          >
            <p>
              This site is a <Term id="static-export">static export</Term> of a Next.js project written in TypeScript and styled with
              Tailwind CSS; the charts are drawn with Recharts. At build time, typed loaders read the data files and fail the build if a
              file’s dataset name or version is not the one the code expects, and a check validates every file against its schema. Pages
              show the data as it is, with the display strings the data holds. The static files are deployed on Vercel.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="repo-map" title="Repository map">
        <p className="leading-relaxed">
          The top-level folders of the repository, each linked to its contents on GitHub.
        </p>
        <div className="overflow-x-auto">
          <table className="tabular w-full border-collapse text-sm">
            <caption className="sr-only">Top-level folders of the repository</caption>
            <thead>
              <tr className="border-b border-hairline text-left">
                <th scope="col" className="px-3 py-2 font-medium">
                  Folder
                </th>
                <th scope="col" className="px-3 py-2 font-medium">
                  What it holds
                </th>
              </tr>
            </thead>
            <tbody>
              {FOLDERS.map((f) => (
                <tr key={f.dir} className="border-b border-hairline align-top last:border-0">
                  <td className="px-3 py-2 whitespace-nowrap">
                    <SourceFile file={f.dir} />
                  </td>
                  <td className="px-3 py-2">{f.holds}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
    </div>
  );
}
