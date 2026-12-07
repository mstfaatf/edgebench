import type { Metadata } from "next";
import Link from "next/link";

import { PageSection as Section } from "@/components/PageSection";
import { PipelineDiagram } from "@/components/PipelineDiagram";
import { PlainEnglish } from "@/components/PlainEnglish";
import { DocLink, SourceFile, SourceFiles } from "@/components/SourceLinks";
import { Term } from "@/components/Term";
import { ToolLink, ToolsSection } from "@/components/ToolsSection";
import { getMeta } from "@/lib/data";
import type { GlossaryId } from "@/lib/glossary";
import type { SourceKey } from "@/lib/source-links";

export function generateMetadata(): Metadata {
  return {
    alternates: { canonical: "/how-its-built/" },
    title: "How it’s built",
    description:
      "The pipeline behind the benchmark, from pretrained models to this website, and the tools it uses: what Python, " +
      "C++, PyTorch, TensorFlow and Keras, NumPy, pandas, ONNX, ONNX Runtime, Qualcomm’s QNN execution provider, CMake, " +
      "the test and CI tools, Next.js and the other website tools are, what each one does here and why it was used, " +
      "with the source files that show it.",
  };
}

const LINK = "text-accent hover:text-accent-hover underline-offset-2 hover:underline";

/** One step of a stage: what is done and how, the tools it uses (linked to their cards) and the files that show it. */
function Tool({
  name,
  tools,
  files,
  children,
}: {
  name: React.ReactNode;
  tools: GlossaryId[];
  files: SourceKey[];
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-2 rounded-lg border border-hairline bg-surface px-4 py-3">
      <h3 className="font-semibold">{name}</h3>
      <p className="text-sm text-ink-secondary">
        {tools.length === 1 ? "Tool: " : "Tools: "}
        {tools.map((id, i) => (
          <span key={id}>
            {i > 0 && ", "}
            <ToolLink id={id} />
          </span>
        ))}
      </p>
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
          they are, combine the results into published data files, and show those files on this website. This page first
          explains, in plain words, what each tool in the pipeline is and why it was used, then walks through the stages
          with links to the source files that prove it. Setup steps for reproducing it are in the{" "}
          <DocLink doc="setup">setup guide</DocLink>.
        </PlainEnglish>
      </div>

      <PipelineDiagram />

      <ToolsSection meta={meta} />

      <Section id="get-models" title="1. Get models">
        <p className="leading-relaxed">
          The three image classifiers come as published pretrained weights. The fourth model, a small autoencoder for
          time-series <Term id="anomaly-detection">anomaly detection</Term>, is trained from scratch. A download script fetches the datasets (a small image
          set for calibration, <Term id="imagenetv2">ImageNetV2</Term> for evaluation, and a machine-temperature series) and checks each download
          against a recorded checksum.
        </p>
        <div className="flex flex-col gap-4">
          <Tool name="The image models" tools={["pytorch", "python"]} files={["modelRegistry", "onnxExport", "getData"]}>
            <p>
              MobileNetV2 and ResNet-18 come from torchvision, EfficientNet-Lite0 from timm. The model registry pins each
              weight file’s address and checksum, and the loader checks each model’s preprocessing constants against the ones
              the library reports, so a model is never evaluated with the wrong input scaling.
            </p>
          </Tool>
          <Tool
            name="The autoencoder"
            tools={["tensorflow-keras"]}
            files={["trainNotebook", "notebooksReadme", "autoencoderDesign", "autoencoderSource"]}
          >
            <p>
              Trained in Google Colab. The notebook clones the repository at a pinned commit and loads the time-series windows
              with the repository’s own code, which refuses to run if anything differs from the committed split manifest. Only
              the exported ONNX files and their reference outputs come back. Details:{" "}
              <DocLink doc="autoencoder">the autoencoder write-up</DocLink>.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="export" title="2. Export to ONNX">
        <p className="leading-relaxed">
          Every model is converted to ONNX with fixed input shapes (the NPU needs them) and one file per batch size.
        </p>
        <div className="flex flex-col gap-4">
          <Tool
            name="Export and checks"
            tools={["pytorch", "onnx", "onnx-runtime"]}
            files={["exportModels", "onnxExport", "modelManifest", "modelRecipe"]}
          >
            <p>
              PyTorch’s exporter writes each file. The exported model is then run in ONNX Runtime and its outputs compared with
              PyTorch’s on a set of real images, and the file’s checksum, size and settings are written to a manifest that also
              records which file was made from which (
              <DocLink doc="modelsRecipes">how every file’s provenance is recorded</DocLink>).
            </p>
          </Tool>
          <Tool
            name={
              <>
                Graph edits (<Term id="folded-normalization">folding</Term>)
              </>
            }
            tools={["onnx", "numpy"]}
            files={["foldModels", "onnxFold", "onnxPrune"]}
          >
            <p>
              The folded variants are produced by rewriting the ONNX graph itself: the <Term id="normalization">normalization</Term> is merged into the first
              <Term id="convolution">convolution</Term> and the image border is padded with the channel mean, so the result matches the original model while
              taking plain pixels. A separate step removes unused nodes left behind by quantization.
            </p>
          </Tool>
          <Tool
            name="The autoencoder’s graph"
            tools={["onnx", "numpy"]}
            files={["autoencoderPipeline", "prepareAutoencoder", "onnxCleanup"]}
          >
            <p>
              The files from Colab are checked against pinned checksums, and the converter’s layer-by-layer graph is rewritten
              into a shorter equivalent one that gives bit-identical results. This part needs no TensorFlow.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="quantize" title="3. Quantize to INT8">
        <p className="leading-relaxed">
          Quantization turns the 32-bit models into 8-bit ones. The NPU runs these directly, and they are smaller and faster
          on the CPU too.
        </p>
        <div className="flex flex-col gap-4">
          <Tool
            name={
              <>
                The <Term id="per-channel-quantization">per-channel</Term> recipe
              </>
            }
            tools={["onnx-runtime", "numpy"]}
            files={["quantizeModels", "onnxQuantize", "calibrationManifest"]}
          >
            <p>
              Each model is prepared with ONNX Runtime’s configuration for the QNN execution provider (
              <code>get_qnn_qdq_config</code>, per-channel, signed 8-bit weights) and quantized with <code>quantize_static</code>.
              The calibration images are a fixed list read as NumPy arrays; the batch-4 and batch-8 files reuse the batch-1
              ranges, so all batch sizes quantize the same way. The recipe in full:{" "}
              <DocLink doc="modelsInt8">INT8 QDQ models</DocLink>.
            </p>
          </Tool>
          <Tool
            name="Shared inputs and reference outputs"
            tools={["numpy"]}
            files={["preprocess", "timeseries", "makeReferences", "referenceOutputs"]}
          >
            <p>
              The shared preprocessing (resize, crop, scale), the time-series windows and their normalization, and the generated
              inputs are written once, so the same arrays feed the quantizer, the accuracy evaluation and the reference outputs.
              The reference outputs saved for every model file are what the C++ engine’s results are later compared with.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="benchmark" title="4. Benchmark on the CPU and the NPU">
        <p className="leading-relaxed">
          The timing is done by <code>edgebench</code>, the C++ engine. Its commands run one configuration, run a whole
          experiment plan (a suite) with its pre-flight checks, and check the machine (<code>doctor</code>). The{" "}
          <Link href="/methodology/" className={LINK}>
            Methodology page
          </Link>{" "}
          describes what it measures; this section is about how it is built.
        </p>
        <div className="flex flex-col gap-4">
          <Tool
            name="The engine’s structure"
            tools={["cpp", "cmake"]}
            files={["rootCmake", "cmakePresets", "engineCmake", "providerHeader", "benchSessionHeader", "benchmark", "stats", "suite", "suiteConfig", "suiteGate", "scheduler", "resultJson", "doctor"]}
          >
            <p>
              The engine separates what depends on the device from what does not. A <code>Provider</code> interface (implemented
              by a CPU provider and an NPU provider) configures ONNX Runtime for one device and creates a session; everything
              after that — the inputs, the timed call, the statistics, the result file — is shared, so both devices are timed by
              the same code.
            </p>
            <p className="text-sm text-ink-secondary">
              Design notes: <DocLink doc="architecture">engine architecture</DocLink>,{" "}
              <DocLink doc="architectureProvider">the provider interface</DocLink>, <DocLink doc="suite">experiment suites</DocLink>.
            </p>
          </Tool>
          <Tool
            name="The CPU provider"
            tools={["onnx-runtime"]}
            files={["ortLoader", "cpuProvider", "ortBenchSession", "bundlePins", "fetchDeps"]}
          >
            <p>
              The CPU provider uses ONNX Runtime’s built-in CPU execution provider with an explicit, recorded thread count. A
              download script fetches the pinned ONNX Runtime files and checks them against their recorded checksums.
            </p>
          </Tool>
          <Tool
            name="The NPU provider"
            tools={["qnn", "onnx-runtime"]}
            files={["qnnProvider", "qnnEp", "npuOptions", "epContextCache", "qnnProfile", "ortQnnPython"]}
          >
            <p>
              The NPU provider registers the QNN execution provider, requires exactly one NPU and sets the provider options
              (performance mode, FP16 compute for the <Term id="npu-fp16">NPU FP16</Term> configuration). Compiled models are saved and reloaded as EP contexts, keyed by everything they depend on, and a separate profiled session reads
              the NPU’s own execution time from the profile the backend writes.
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
            name="Accuracy evaluation"
            tools={["python", "numpy", "onnx-runtime", "qnn"]}
            files={["evalAccuracy", "evalAnomaly", "imagenetEval", "accuracyStats", "anomalyStats", "publishedAccuracy"]}
          >
            <p>
              The evaluation scripts run each file in ONNX Runtime (the CPU provider, and the QNN provider in strict mode), turn
              the outputs into predictions, and compute accuracy with confidence intervals and paired significance tests. The
              statistics are small modules that need only the Python standard library, so they are tested on any computer.
              Results are written as schema-checked files.
            </p>
          </Tool>
          <Tool
            name="Bit-identical checks (C++ against Python)"
            tools={["googletest"]}
            files={["referenceModelsTest", "referenceOutputs", "batchEquivalenceSummary"]}
          >
            <p>
              A C++ test runs every model file through the engine’s own provider code and compares the outputs byte for byte with
              the saved Python references, on the CPU and on the NPU. This is what lets accuracy measured in Python stand for the
              engine that was timed.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="publish" title="6. Aggregate and publish">
        <p className="leading-relaxed">
          The measured results are checked, merged, and turned into the data files this website shows.
        </p>
        <div className="flex flex-col gap-4">
          <Tool
            name="Merging runs"
            tools={["python"]}
            files={["publishSuites", "validateResults", "validateSuite", "checkMatrix", "provenance", "resultsSchema"]}
          >
            <p>
              The publishing script selects exactly {meta.repetitions} attempts per configuration whose own result is <Term id="publishable">publishable</Term>, copies them
              byte for byte, and writes the <Term id="provenance">provenance</Term> file with the checksum of every file. It uses
              only the Python standard library. Validators check every result against its schema.
            </p>
          </Tool>
          <Tool
            name="The website’s data files"
            tools={["pandas"]}
            files={["buildSiteData", "siteDataSchemas", "siteData", "buildResultsTables"]}
          >
            <p>
              The site-data builder turns the published results into one data file per page topic, each checked against a
              versioned schema. A second script generates the tables of the results write-up from the same data, so the two
              cannot disagree.
            </p>
          </Tool>
          <Tool
            name="Checks on every push"
            tools={["github-actions", "pytest", "googletest"]}
            files={["ciWorkflow", "dashboardWorkflow", "coverageSummary", "checkHygiene", "checkLinks", "checkDocNumbers"]}
          >
            <p>
              Continuous integration rebuilds the site data and the results tables and fails if they differ from what is
              committed, runs both test suites, and checks the documentation’s links and quoted numbers. No measurement runs
              there. Details: <DocLink doc="setupCi">continuous integration</DocLink>.
            </p>
          </Tool>
        </div>
      </Section>

      <Section id="website" title="7. The website">
        <div className="flex flex-col gap-4">
          <Tool
            name="This website"
            tools={["nextjs", "typescript", "tailwind-css", "recharts"]}
            files={["dashboardPackage", "dashboardNextConfig", "dashboardData", "dashboardValidateData", "dashboardStyles", "dashboardCharts", "dashboardReadme"]}
          >
            <p>
              At build time, typed loaders read the data files and fail the build if a file’s dataset name or version is not the
              one the code expects, and a check validates every file against its schema. Pages show the data as it is, with the
              display strings the data holds. The site is hosted on Vercel, which builds and publishes it again on every push to the
              main branch.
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
