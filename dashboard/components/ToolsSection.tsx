import Link from "next/link";

import { PageSection } from "@/components/PageSection";
import { DocLink, SourceFiles } from "@/components/SourceLinks";
import { Term } from "@/components/Term";
import type { MetaData } from "@/lib/data";
import { glossaryEntry, type GlossaryId } from "@/lib/glossary";
import type { SourceKey } from "@/lib/source-links";

const LINK = "text-accent hover:text-accent-hover underline-offset-2 hover:underline";

/** The anchor of a tool's card on /how-its-built. */
export function toolAnchor(id: GlossaryId): string {
  return `tool-${id}`;
}

/** A link to a tool's card on the same page, named by its glossary term. */
export function ToolLink({ id, children }: { id: GlossaryId; children?: React.ReactNode }) {
  return (
    <a href={`#${toolAnchor(id)}`} className={LINK}>
      {children ?? glossaryEntry(id).term}
    </a>
  );
}

interface Tool {
  /** Glossary entry: its term names the card, its short text is the card's "What it is". */
  id: GlossaryId;
  /** A neutral label for the kind of tool. */
  kind: string;
  /** At-a-glance table: what it is, in one short line. */
  is: React.ReactNode;
  /** At-a-glance table: what it is used for here, in one short line. */
  usedFor: React.ReactNode;
  does: React.ReactNode;
  /** Only a reason the documentation or the code supports; left out where none is recorded. */
  why?: React.ReactNode;
  files: SourceKey[];
}

interface ToolGroup {
  id: string;
  title: string;
  tools: Tool[];
}

function toolGroups(meta: MetaData): ToolGroup[] {
  return [
    {
      id: "languages",
      title: "Languages",
      tools: [
        {
          id: "python",
          kind: "Programming language",
          is: "A programming language; the usual one for machine learning",
          usedFor: "Everything around the timed runs: models, accuracy, publishing",
          does: (
            <p>
              Everything around the timed runs: downloading and checking the datasets, exporting, folding and quantizing the
              models, measuring their accuracy, validating and publishing the results, and building this website’s data files.
              Scripts that run models refuse to start under anything but a native Windows on Arm Python, so nothing is measured
              under emulation. Tools that only read files run on any computer, which is how they are also checked on Linux.
            </p>
          ),
          why: (
            <p>
              The libraries the model work depends on (PyTorch, the <code>onnx</code> package and ONNX Runtime’s quantization
              tools) are Python libraries. All Python packages are installed at pinned versions as ready-made Windows on Arm
              builds (<DocLink doc="setupDependencies">setup notes</DocLink>).
            </p>
          ),
          files: ["requirements", "platformGuard", "checkEnv", "dirScripts"],
        },
        {
          id: "cpp",
          kind: "Programming language",
          is: "A compiled programming language with little overhead",
          usedFor: "The benchmark engine that times every run",
          does: (
            <p>
              The benchmark engine, <code>edgebench</code>. It loads ONNX Runtime, runs one configuration or a whole experiment
              plan on the CPU or the NPU, times every model call, computes the statistics and writes the result files. Its{" "}
              <code>doctor</code> command checks the machine before a run. How the engine is organized is described in{" "}
              <a href="#benchmark" className={LINK}>
                step 4
              </a>{" "}
              below.
            </p>
          ),
          why: (
            <p>
              The time measured should be the model’s, not the measuring program’s. Before the engine was written, a{" "}
              <DocLink doc="feasibilityOverhead">feasibility study</DocLink> timed the same NPU model from C++ and from Python:
              C++ added the least time around the NPU’s own work on each call, and its outputs were identical to Python’s.
            </p>
          ),
          files: ["benchmark", "providerHeader", "ortLoader", "dirEngine"],
        },
      ],
    },
    {
      id: "frameworks",
      title: "Machine-learning frameworks",
      tools: [
        {
          id: "pytorch",
          kind: "Python library",
          is: "A Python library for building and training models",
          usedFor: (
            <>
              Loading the pretrained image <Term id="model">models</Term> and exporting them to ONNX
            </>
          ),
          does: (
            <p>
              Loads the pretrained weights of MobileNetV2 and ResNet-18 (from torchvision) and EfficientNet-Lite0 (from timm),
              checks every weight file against a recorded <Term id="sha-256">SHA-256</Term> checksum and the constants each
              model uses to scale its input images against the ones the library itself reports, and exports each model to ONNX with fixed
              input shapes, one file per batch size. Each exported file is then run in ONNX Runtime and its outputs compared with
              PyTorch’s on real images.
            </p>
          ),
          why: (
            <p>
              The three image models are published as PyTorch weights, and PyTorch provides native Windows on Arm builds (from its
              own package index), so the export runs on the benchmark machine itself.
            </p>
          ),
          files: ["modelRegistry", "onnxExport", "exportModels"],
        },
        {
          id: "tensorflow-keras",
          kind: "Python library",
          is: "Google’s machine-learning library and its model-building interface",
          usedFor: (
            <>
              Training the <Term id="conv1d-autoencoder">autoencoder</Term>, in Google Colab
            </>
          ),
          does: (
            <p>
              Builds and trains the autoencoder in a notebook in Google Colab, Google’s hosted notebook service, and converts it
              to ONNX there at each batch size with a converter called tf2onnx. The notebook builds the network from the same
              layer list the repository’s own code uses. The files it exports, with their checksums and reference outputs, are
              committed to the repository, and the rest of the pipeline starts from them.
            </p>
          ),
          why: (
            <p>
              Why it runs in Colab: TensorFlow has no native build for Windows on Arm, and this project does not use emulation,
              so training happens elsewhere and TensorFlow is never installed on the benchmark machine (
              <DocLink doc="autoencoderColab">details</DocLink>).
            </p>
          ),
          files: ["trainNotebook", "autoencoderDesign", "autoencoderSource", "notebooksReadme"],
        },
      ],
    },
    {
      id: "data-tools",
      title: "Number and data tools",
      tools: [
        {
          id: "numpy",
          kind: "Python library",
          is: "Fast math on whole grids of numbers at once",
          usedFor: (
            <>
              Images, <Term id="calibration">calibration</Term> data, model outputs, reference outputs
            </>
          ),
          does: (
            <p>
              Holds every array the Python tooling works with: preprocessed images, time-series windows, the data used to
              calibrate the INT8 models, model outputs and predictions, and the reference outputs saved for every model file,
              which the C++ engine’s outputs are later compared with.
            </p>
          ),
          why: (
            <p>
              ONNX Runtime’s Python interface takes its inputs and returns its outputs as NumPy arrays, so preprocessing,
              quantization, evaluation and the reference outputs all share the same arrays.
            </p>
          ),
          files: ["preprocess", "timeseries", "referenceOutputs"],
        },
        {
          id: "pandas",
          kind: "Python library",
          is: "Spreadsheet-like tables, handled in code",
          usedFor: "Combining the published results into this website’s data",
          does: (
            <p>
              One script, the site-data builder, reads the published results and their per-call latency files into a table with
              one row per measured attempt, groups it by model and configuration, takes the median and range over the repeated
              attempts, and writes this website’s data files, each checked against its <Term id="json-schema">schema</Term>. It
              also writes the formatted strings the pages show, so the website never calculates a number.
            </p>
          ),
          why: (
            <p>
              The step is table work, grouping attempts and summarizing each group, which is what pandas is made for. It runs
              only in this builder; publishing the results themselves uses the Python standard library alone.
            </p>
          ),
          files: ["buildSiteData", "siteDataSchemas", "siteData"],
        },
      ],
    },
    {
      id: "runtime",
      title: "Model format and runtime",
      tools: [
        {
          id: "onnx",
          kind: "File format",
          is: "A common file format for trained models",
          usedFor: "The one model format every run uses",
          does: (
            <p>
              Every model measured here is an ONNX file with fixed input shapes, one per batch size. The folded variants and the
              autoencoder’s simplified graph are made by editing the ONNX graph directly with the <code>onnx</code> Python package,
              and a manifest records each file’s checksum and which file it was made from.
            </p>
          ),
          why: (
            <p>
              The models come from two frameworks, PyTorch and Keras, and both export to ONNX. ONNX Runtime then runs the same
              file on the CPU and on the NPU, so both processors are measured on identical model files.
            </p>
          ),
          files: ["modelManifest", "onnxFold", "onnxCleanup", "modelRecipe"],
        },
        {
          id: "onnx-runtime",
          kind: "Runtime library",
          is: "An engine that runs ONNX models on a chosen device",
          usedFor: (
            <>
              Running every model on the <Term id="cpu">CPU</Term> and the <Term id="npu">NPU</Term>;{" "}
              <Term id="quantization">quantizing</Term> them to <Term id="int8">INT8</Term>
            </>
          ),
          does: (
            <>
              <p>
                Runs every model: ONNX Runtime {meta.onnxruntime}, the same version in the C++ engine and in the Python scripts.
                The engine loads it from an explicit path and refuses any other version, so a copy installed elsewhere on the
                machine can never be picked up by accident. On the CPU it uses ONNX Runtime’s built-in CPU{" "}
                <Term id="execution-provider">execution provider</Term> with an explicit thread count.
              </p>
              <p>
                Its quantization tools turn the 32-bit models into 8-bit ones in the <Term id="qdq">QDQ</Term> form, using a
                configuration made for the QNN execution provider and a fixed set of calibration images.
              </p>
            </>
          ),
          why: (
            <p>
              Qualcomm’s route to the NPU for ONNX models is a plug-in for ONNX Runtime, and ONNX Runtime’s own CPU provider covers
              the CPU, so one runtime runs both processors through the same code. Its quantization tools include the
              configuration for the QNN execution provider, which produces models in the form the NPU accepts.
            </p>
          ),
          files: ["ortLoader", "cpuProvider", "onnxQuantize", "bundlePins"],
        },
        {
          id: "qnn",
          kind: "Qualcomm SDK",
          is: "Qualcomm’s libraries for running models on its chips",
          usedFor: "Reaching the NPU from ONNX Runtime",
          does: (
            <p>
              The QNN execution provider {meta.qnn.ep_version}, with the QNN libraries of Qualcomm’s QAIRT SDK{" "}
              {meta.qnn.sdk_version}, sends a model to the <Term id="hexagon-htp">Hexagon NPU</Term>. The engine registers it at
              run time, selects the NPU by device type, runs in <Term id="strict-mode">strict mode</Term> so no part of a model can
              silently fall back to the CPU, saves compiled models for reuse, and reads the NPU’s own execution time from the
              timing report the provider writes. The Python accuracy scripts use the same provider through Qualcomm’s{" "}
              <code>onnxruntime-qnn</code> package. Details: <DocLink doc="npu">NPU runs</DocLink>.
            </p>
          ),
          why: (
            <p>
              It is how ONNX Runtime reaches the Snapdragon NPU: the provider hands the model to QNN’s HTP backend, which compiles
              it for the NPU and runs it.
            </p>
          ),
          files: ["qnnProvider", "qnnEp", "npuOptions", "ortQnnPython"],
        },
      ],
    },
    {
      id: "build",
      title: "Engine build",
      tools: [
        {
          id: "cmake",
          kind: "Build tool",
          is: "A build recipe for C++ programs",
          usedFor: "Building the engine for Windows on Arm and for 64-bit Windows",
          does: (
            <p>
              Builds the engine, its tests and a small diagnostic program from one description, with Microsoft’s C++ compiler
              (MSVC, part of Visual Studio). Named presets select the build: Windows on Arm, or a CPU-only build for ordinary
              64-bit Windows. The versions and checksums of ONNX Runtime and the Qualcomm libraries are pinned in one file that
              both the build and the download script read.
            </p>
          ),
          why: (
            <p>
              One description produces both builds. The 64-bit Windows build exists so the tests can run on GitHub’s standard
              hosted machines, which have no NPU (<DocLink doc="setupX64">details</DocLink>).
            </p>
          ),
          files: ["rootCmake", "cmakePresets", "engineCmake", "bundlePins"],
        },
      ],
    },
    {
      id: "testing",
      title: "Testing and automation",
      tools: [
        {
          id: "googletest",
          kind: "C++ library",
          is: "A testing library for C++",
          usedFor: (
            <>
              The engine’s tests, including the <Term id="bit-identical">bit-identical</Term> match with Python
            </>
          ),
          does: (
            <p>
              The engine’s tests are GoogleTest programs, run through CMake’s test runner (CTest) and labelled by what each one
              needs: nothing, ONNX Runtime, the model files, or the NPU, so every machine runs the tests it can (
              <DocLink doc="setupTestLabels">labels</DocLink>). One of them runs every model file through the engine and compares
              the outputs byte for byte with the saved Python reference outputs, on the CPU and on the NPU.
            </p>
          ),
          files: ["engineTests", "referenceModelsTest", "engineCmake"],
        },
        {
          id: "pytest",
          kind: "Python tool",
          is: "A testing tool for Python",
          usedFor: "The tests of the Python tooling",
          does: (
            <p>
              Runs the tests of the Python tooling: the validators, the statistics, the model registry and recipes, the reference
              outputs, publishing and the website’s data builder. Tests that need the downloaded data or the model files skip, and
              say so, where those are missing, so the rest run on any computer.
            </p>
          ),
          files: ["scriptsTests", "pyproject", "requirementsCi"],
        },
        {
          id: "github-actions",
          kind: "Hosted service",
          is: "Automatic jobs on GitHub’s machines",
          usedFor: (
            <>
              <Term id="continuous-integration">Continuous integration</Term>: building and checking every push
            </>
          ),
          does: (
            <p>
              Runs two workflows on every push. The first builds the engine on 64-bit Windows and on Windows on Arm, with compiler
              warnings treated as errors, runs its tests and the machine check, and reports test coverage. On Linux it validates
              the published results, rebuilds the site data and the results tables (and fails if they differ from what is
              committed), and checks the documentation’s links and quoted numbers. The second workflow checks and builds this
              website. GitHub’s machines
              have no NPU, so the NPU tests must report themselves skipped there; no measurement ever runs in these workflows (
              <DocLink doc="setupCi">details</DocLink>).
            </p>
          ),
          why: (
            <p>
              It is built into GitHub, where the repository is hosted, and offers Windows on Arm machines as well as 64-bit
              Windows and Linux ones, so every build of the engine is compiled and tested on each push.
            </p>
          ),
          files: ["ciWorkflow", "dashboardWorkflow", "coverageSummary"],
        },
      ],
    },
    {
      id: "website-tools",
      title: "Website",
      tools: [
        {
          id: "nextjs",
          kind: "Web framework",
          is: "A framework for building websites",
          usedFor: (
            <>
              This website, as a <Term id="static-export">static export</Term>
            </>
          ),
          does: (
            <p>
              This website is a Next.js project exported as static files: every page, including one page per model, is
              generated once at build time from the data files in the repository. Pages show the values and display strings the
              data files hold; nothing is calculated in the browser.
            </p>
          ),
          why: (
            <p>
              Why a static export: it needs no server or database. The published data is fixed at build time, so a page can only
              show what the data files contain, and any static file host can serve the result.
            </p>
          ),
          files: ["dashboardNextConfig", "dashboardPackage", "dashboardReadme"],
        },
        {
          id: "typescript",
          kind: "Programming language",
          is: "JavaScript with checked types",
          usedFor: "The website’s code",
          does: (
            <p>
              All of the website’s code is TypeScript. Typed loaders read the data files and fail the build if a file’s dataset
              name or version is not the one the code expects, and glossary terms and linked repository files are referred to by
              typed keys.
            </p>
          ),
          why: (
            <p>
              Mistakes surface before the site is published: a renamed data field, an unknown glossary term or a missing file key
              fails the type check instead of producing a broken page.
            </p>
          ),
          files: ["dashboardData", "dashboardGlossary", "dashboardSourceLinks", "dashboardTsconfig"],
        },
        {
          id: "tailwind-css",
          kind: "Styling toolkit",
          is: "A styling toolkit",
          usedFor: "The website’s look, in light and dark",
          does: (
            <p>
              Styles every page. The page, text and accent colours of the light and dark themes are defined once as theme values in
              one stylesheet, and the components use only those names; the layout adapts from phone width up.
            </p>
          ),
          files: ["dashboardStyles"],
        },
        {
          id: "recharts",
          kind: "Charting library",
          is: "A charting library",
          usedFor: "The website’s charts",
          does: (
            <p>
              Draws the website’s charts: the grouped latency and throughput bars, the accuracy-against-latency scatter plot and
              the sustained-load lines. Every chart shows values exactly as the data files hold them, with the same colour for
              each configuration everywhere.
            </p>
          ),
          files: ["dashboardCharts", "dashboardScatter", "dashboardSustainedChart"],
        },
        {
          id: "vercel",
          kind: "Hosting service",
          is: "A website hosting service",
          usedFor: "Publishing this website on every push",
          does: (
            <p>
              Builds the website from the repository’s <code>dashboard</code> folder and serves the static files. Every push to the
              main branch deploys again.
            </p>
          ),
          why: <p>Deploying on every push keeps the site in step with the repository: it always shows the data committed there.</p>,
          files: ["dashboardReadme"],
        },
      ],
    },
  ];
}

/** Table rows in pipeline order (the cards are grouped by kind instead). */
const PIPELINE_ORDER: GlossaryId[] = [
  "python",
  "pytorch",
  "tensorflow-keras",
  "onnx",
  "numpy",
  "onnx-runtime",
  "qnn",
  "cpp",
  "cmake",
  "pandas",
  "googletest",
  "pytest",
  "github-actions",
  "nextjs",
  "typescript",
  "tailwind-css",
  "recharts",
  "vercel",
];

function Part({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <h5 className="text-sm font-medium text-ink-secondary">{label}</h5>
      <div className="flex flex-col gap-2 leading-relaxed">{children}</div>
    </div>
  );
}

function ToolCard({ tool }: { tool: Tool }) {
  const entry = glossaryEntry(tool.id);
  return (
    <article
      id={toolAnchor(tool.id)}
      aria-labelledby={`${toolAnchor(tool.id)}-heading`}
      className="flex scroll-mt-20 flex-col gap-3 rounded-lg border border-hairline bg-surface px-4 py-3"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h4 id={`${toolAnchor(tool.id)}-heading`} className="text-lg font-semibold tracking-tight">
          {entry.term}
        </h4>
        <span className="rounded border border-hairline px-1.5 py-0.5 text-xs text-ink-secondary">{tool.kind}</span>
      </div>
      <Part label="What it is">
        <p>{entry.short}</p>
      </Part>
      <Part label="What it does in EdgeBench">{tool.does}</Part>
      {tool.why && <Part label="Why this tool">{tool.why}</Part>}
      <SourceFiles files={tool.files} label="Where" />
      <p className="text-sm">
        <Link href={`/glossary/#${tool.id}`} className={LINK}>
          Glossary entry: {entry.term}
        </Link>
      </p>
    </article>
  );
}

export function ToolsSection({ meta }: { meta: MetaData }) {
  const groups = toolGroups(meta);
  const byId = new Map(groups.flatMap((g) => g.tools).map((t) => [t.id, t]));
  const rows = PIPELINE_ORDER.map((id) => {
    const tool = byId.get(id);
    if (!tool) throw new Error(`tools: no card for ${id}`);
    return tool;
  });
  if (rows.length !== byId.size) throw new Error("tools: the table and the cards list different tools");

  return (
    <PageSection id="tools" title="The tools">
      <p className="leading-relaxed">
        Every tool the pipeline uses, in the order the pipeline uses them. Each name links to a card below that says what the
        tool is, what it does here and why it was used, with the files that show it.
      </p>
      <div id="tools-at-a-glance" className="overflow-x-auto">
        <table className="w-full border-collapse text-sm">
          <caption className="sr-only">The tools at a glance, in pipeline order</caption>
          <thead>
            <tr className="border-b border-hairline text-left">
              <th scope="col" className="px-3 py-2 font-medium">
                Tool
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                What it is
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Used here for
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((t) => (
              <tr key={t.id} className="border-b border-hairline align-top last:border-0">
                <th scope="row" className="px-3 py-2 text-left font-medium whitespace-nowrap">
                  <ToolLink id={t.id} />
                </th>
                <td className="min-w-48 px-3 py-2">{t.is}</td>
                <td className="min-w-56 px-3 py-2">{t.usedFor}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {groups.map((g) => (
        <section key={g.id} id={`tools-${g.id}`} aria-labelledby={`tools-${g.id}-heading`} className="flex scroll-mt-20 flex-col gap-3">
          <h3 id={`tools-${g.id}-heading`} className="mt-2 text-lg font-semibold">
            {g.title}
          </h3>
          <div className="grid gap-4 lg:grid-cols-2">
            {g.tools.map((t) => (
              <ToolCard key={t.id} tool={t} />
            ))}
          </div>
        </section>
      ))}
    </PageSection>
  );
}
