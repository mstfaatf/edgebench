import type { Metadata } from "next";

import { CodeBlock } from "@/components/CodeBlock";
import { PageSection as Section } from "@/components/PageSection";
import { PlainEnglish } from "@/components/PlainEnglish";
import { DocLink, ReadMore, SourceFile, SourceFileAt, SourceFiles, sourceUrl } from "@/components/SourceLinks";
import { Term } from "@/components/Term";
import { getDatasetFiles, getMeta } from "@/lib/data";
import { DATASET_ARCHIVE_URL, DATASET_TAG, DATASET_TAG_URL, RELEASE_URL, RELEASE_VERSION, REPO_URL } from "@/lib/site";
import { siteDataSchemaPath } from "@/lib/source-links";

export function generateMetadata(): Metadata {
  return {
    alternates: { canonical: "/downloads/" },
    title: "Downloads",
    description:
      "Download the published benchmark results and the data files behind this site, and the commands to check them " +
      "against their recorded hashes, rebuild them from the results, or rerun a spot check on your own Snapdragon device.",
  };
}

const LINK = "text-accent hover:text-accent-hover underline-offset-2 hover:underline";
const LIST = "flex list-disc flex-col gap-2 pl-5 leading-relaxed";

function count(n: number): string {
  return n.toLocaleString("en-US");
}

/** A label saying where a group of commands can run. */
function Needs({ device }: { device: boolean }) {
  return (
    <p
      className={`w-fit rounded-md border px-2 py-0.5 text-xs font-medium ${
        device ? "border-accent-fill text-accent" : "border-hairline text-ink-secondary"
      }`}
    >
      {device ? "Needs a Windows on Snapdragon device" : "Runs on any computer"}
    </p>
  );
}

const CHECK_FILES = `python scripts/verify_provenance.py
python scripts/validate_results.py --strict benchmarks/results/published
python scripts/check_matrix.py benchmarks/results/published/latency --no-table`;

const CHECK_BUILD = `python scripts/build_site_data.py --check
python scripts/build_results_tables.py --check`;

const RERUN = `.\\build\\arm64-release\\bin\\Release\\edgebench.exe suite benchmarks\\configs\\spot_check.json
.\\.venv\\Scripts\\python.exe scripts\\compare_with_published.py benchmarks\\results\\local\\suites\\<spot_check directory>`;

export default function DownloadsPage() {
  const meta = getMeta();
  const files = getDatasetFiles();
  const [full, topUp] = [...meta.suites].sort((a, b) => a.first_run_utc.localeCompare(b.first_run_utc));

  return (
    <div className="flex flex-col gap-10">
      <div className="flex flex-col gap-4">
        <h1 className="text-3xl font-semibold tracking-tight">Downloads</h1>
        <PlainEnglish>
          Everything on this site comes from files you can download: the {count(meta.results)} raw result files from the laptop,
          and the {files.length} smaller data files this site is drawn from. This page shows where to get them and how to
          check them yourself, from confirming the files have not been changed to rerunning a few measurements on your own
          <Term id="snapdragon">Snapdragon</Term> device.
        </PlainEnglish>
        <nav aria-label="On this page" className="text-sm">
          <ul className="flex flex-wrap gap-x-4 gap-y-1">
            {[
              ["release", "The program"],
              ["dataset", "The published dataset"],
              ["site-data", "The site data"],
              ["verify", "Check the results yourself"],
              ["license", "License and attribution"],
            ].map(([id, label]) => (
              <li key={id}>
                <a href={`#${id}`} className={LINK}>
                  {label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      </div>

      <Section id="release" title="The program">
        <p className="leading-relaxed">
          Version {RELEASE_VERSION} of the benchmark program is a ready-to-run package for Windows on Snapdragon (ARM64), so you
          can try it on your own machine without building anything. It is a zip file next to a{" "}
          <span className="font-mono text-[0.9em]">SHA256SUMS.txt</span> file, which lets you check that the download is the
          file that was published.
        </p>
        <ul className={LIST}>
          <li>
            <a href={RELEASE_URL} className={LINK}>
              EdgeBench {RELEASE_VERSION} on GitHub
            </a>{" "}
            (the zip, <span className="font-mono text-[0.9em]">SHA256SUMS.txt</span> and the release notes)
          </li>
          <li>
            Run <span className="font-mono text-[0.9em]">edgebench.exe doctor</span> first, then a CPU run. For the{" "}
            <Term id="npu">NPU</Term>, the zip includes <SourceFile file="getQnn" />, which downloads Qualcomm&rsquo;s{" "}
            <Term id="qnn">QNN</Term> files from their official release after showing their license notice; they are not
            inside the zip.
          </li>
          <li>
            The zip holds one small model. The image models are built from their original weights by the scripts in the
            repository, as described in <DocLink doc="setupModels">preparing data and models</DocLink>.
          </li>
        </ul>
      </Section>

      <Section id="dataset" title="The published dataset">
        <p className="leading-relaxed">
          The measurements are stored in the project&rsquo;s repository, exactly as the benchmark program wrote them. They
          are {count(meta.results)} result files: {count(meta.configurations)} configurations, {meta.repetitions} repetitions
          each, with the per-<Term id="iteration">iteration</Term> <Term id="latency">latencies</Term> behind every one. They were collected in two runs of the benchmark suite (
          {count(full?.attempts_published ?? 0)} results from the full run and {count(topUp?.attempts_published ?? 0)} from a
          top-up run), and the repository keeps both runs&rsquo; manifests.
        </p>
        <ul className={LIST}>
          <li>
            <strong>Results.</strong> <SourceFile file="publishedResults" />: one folder per configuration with its{" "}
            {meta.repetitions} result files, their latency tables and, for NPU runs, the{" "}
            <Term id="accelerator-time">accelerator</Term> profile.
          </li>
          <li>
            <strong>Suite manifests.</strong> <SourceFile file="publishedSuites" />: the plan and the record of each run,
            including the checks made before it started.
          </li>
          <li>
            <strong>
              <Term id="provenance">Provenance</Term>.
            </strong> <SourceFile file="provenance" />: for every configuration, which run and attempt each
            result came from and the <Term id="sha-256">SHA-256</Term> of every file, so any file can be checked. The file also
            records one correction: the full run&rsquo;s manifest wrongly calls the whole run <Term id="publishable">publishable</Term>, and the file lists
            exactly which results were not, so they were replaced by results from the top-up run.
          </li>
        </ul>
        <p className="leading-relaxed">
          The results follow <Term id="json-schema">results schema</Term> version {meta.results_schema_version}, which is
          frozen: a change in shape would be a new version, and these files stay valid for the version they were written for.
          The dataset is marked with the <Term id="git-tag">tag</Term>{" "}
          <span className="font-mono text-[0.9em]">{DATASET_TAG}</span>, so it can always be found as it was published.
        </p>
        <p className="text-sm leading-relaxed text-ink-secondary">
          SHA-256 of the provenance file as used for this site: <span className="font-mono break-all">{meta.source.provenance_sha256}</span>
        </p>
        <ul className={LIST}>
          <li>
            <a href={sourceUrl("publishedLatency", DATASET_TAG)} className={LINK}>
              Browse the dataset folder at the tag
            </a>{" "}
            (<SourceFileAt file="publishedLatency" at={DATASET_TAG} />)
          </li>
          <li>
            <SourceFileAt file="provenance" at={DATASET_TAG} />: the provenance file at the tag
          </li>
          <li>
            <a href={DATASET_ARCHIVE_URL} className={LINK}>
              Download the repository at the tag as a zip archive
            </a>{" "}
            (the whole repository, with the scripts that check the data, not only the results)
          </li>
          <li>
            <a href={DATASET_TAG_URL} className={LINK}>
              The tag on GitHub
            </a>
          </li>
        </ul>
        <ReadMore docs={[{ doc: "siteDataPublished", label: "published latency results" }]} />
      </Section>

      <Section id="site-data" title="The site data">
        <p className="leading-relaxed">
          The charts and tables on this site are drawn from {files.length} JSON files, one per topic. They are built from the
          published results by <SourceFile file="buildSiteData" />, and every file follows a versioned schema. The pages show
          the values as they are in these files, so each number on the site can be found in one of them. Each file below can be
          downloaded from this site.
        </p>
        <ul className="flex flex-col gap-3">
          {files.map((f) => (
            <li key={f.dataset} className="rounded-lg border border-hairline bg-surface p-3 text-sm leading-relaxed">
              <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <a href={`/data/${f.dataset}.json`} download className={`${LINK} font-mono text-base font-medium`}>
                  {f.dataset}.json
                </a>
                <span className="text-ink-secondary">schema version {f.site_data_version}</span>
              </p>
              <p>{f.description}</p>
              <p className="text-ink-secondary">
                <a href={`${REPO_URL}/blob/main/${siteDataSchemaPath(f.dataset, f.site_data_version)}`} className={LINK}>
                  JSON schema on GitHub
                </a>
              </p>
            </li>
          ))}
        </ul>
        <p className="text-sm leading-relaxed text-ink-secondary">
          These are copies made when the site is built, and the build checks that every served file is identical to the
          one in the repository&rsquo;s <SourceFile file="siteData" /> folder. Schemas for all versions are in{" "}
          <SourceFile file="siteDataSchemas" />.
        </p>
        <ReadMore docs={[{ doc: "siteDataBuild", label: "how the site data is built" }, { doc: "resultsSchema", label: "results schema" }]} />
      </Section>

      <Section id="verify" title="Check the results yourself">
        <p className="leading-relaxed">
          Three checks, from cheapest to most work. The first two need no special hardware. Run them from a clone of the
          repository&rsquo;s main branch (the zip archive above holds the same published files, but it predates the
          provenance check script and the current site data) with Python and the packages listed in{" "}
          <SourceFile file="requirementsCi" /> installed. The commands are the ones the project documents; the third uses
          the Windows form because it only runs on Windows.
        </p>

        <div className="flex flex-col gap-3">
          <h3 className="text-lg font-semibold">1. Check the published files</h3>
          <Needs device={false} />
          <p className="leading-relaxed">
            The first command compares every published file with the SHA-256 recorded in the provenance file and prints a pass
            or fail summary; it needs nothing but Python. The second checks every result against the results schema, treating
            warnings as failures. The third checks that all {count(meta.results)} results match the configuration that was
            planned for them.
          </p>
          <CodeBlock label="Commands to check the published files" code={CHECK_FILES} />
          <p className="text-sm text-ink-secondary">
            From{" "}
            <SourceFile file="verifyProvenance" />, <DocLink doc="setupCi">setup.md, continuous integration</DocLink> and{" "}
            <DocLink doc="siteDataPublished">site-data.md</DocLink>.
          </p>
        </div>

        <div className="flex flex-col gap-3">
          <h3 className="text-lg font-semibold">2. Rebuild the site data and the tables</h3>
          <Needs device={false} />
          <p className="leading-relaxed">
            These rebuild the data files of this site, and the tables in the results write-up, from the published results and
            fail if anything differs from what is committed. Nothing is changed on disk.
          </p>
          <CodeBlock label="Commands to rebuild the data and compare" code={CHECK_BUILD} />
          <p className="text-sm text-ink-secondary">
            From <DocLink doc="siteDataBuild">site-data.md</DocLink> and{" "}
            <DocLink doc="setupCi">setup.md, continuous integration</DocLink>.
          </p>
        </div>

        <div className="flex flex-col gap-3">
          <h3 className="text-lg font-semibold">3. Rerun a spot check on your own device</h3>
          <Needs device />
          <p className="leading-relaxed">
            A <Term id="spot-check">spot check</Term> repeats eight of the published configurations once on your machine.
            The comparison script then prints, for each result, your value next to the published median and range. A value passes
            if it lies inside that range or within 5% (CPU) or 3% (NPU) of the median, and the script exits with an error if any
            value fails. Start-up times are listed for information only, since they vary more between sessions.
          </p>
          <p className="leading-relaxed">
            Before the first command you need the engine built and the models prepared on the device (
            <DocLink doc="setupBuild">building the C++ tools</DocLink>, <DocLink doc="setupModels">preparing data and models</DocLink>
            ), and the Python environment from <DocLink doc="setupPython">setup.md</DocLink>. The published numbers were taken on
            AC power in the Best performance power mode with nothing else running, so do the same. The suite prints the folder it
            wrote its results to; use it in place of the placeholder.
          </p>
          <CodeBlock label="Commands to rerun the spot check and compare" code={RERUN} />
          <SourceFiles files={["spotCheckConfig", "compareWithPublished"]} label="Files used" />
          <p className="text-sm text-ink-secondary">
            From <DocLink doc="suiteSpotCheck">suite.md, checking a rerun against the published results</DocLink>. A faster or slower
            device is expected to differ: the published numbers describe the {meta.display.summary}.
          </p>
        </div>
        <ReadMore docs={[{ doc: "resultsReproducing", label: "reproducing the results" }]} />
      </Section>

      <Section id="license" title="License and attribution">
        <p className="leading-relaxed">
          EdgeBench&rsquo;s code is released under the <Term id="mit-license">MIT License</Term> (<SourceFile file="license" />).
          The published data, the files in the dataset above and the data files on this page, is released under <Term id="cc-by">CC BY 4.0</Term> (
          <a href="https://creativecommons.org/licenses/by/4.0/" className={LINK}>
            license text
          </a>
          , <SourceFile file="dataLicense" />).
        </p>
        <p className="leading-relaxed">
          If you reuse the data, give credit, for example: &ldquo;EdgeBench latency dataset, Mustafa Atif,{" "}
          <a href={REPO_URL} className={LINK}>
            {REPO_URL}
          </a>
          &rdquo;.
        </p>
        <p className="leading-relaxed">
          EdgeBench uses third-party components: <Term id="onnx-runtime">ONNX Runtime</Term>, Qualcomm&rsquo;s
          QNN libraries, the pretrained model weights and
          the datasets. They are not stored in the repository and are not offered on this site. Each has its own terms, which are
          listed in <SourceFile file="thirdPartyNotices" />; read them before you download or reuse any of them.
        </p>
        <p className="leading-relaxed">
          To report a problem, send results from your own device or change the code, see <SourceFile file="contributing" />.
        </p>
      </Section>
    </div>
  );
}
