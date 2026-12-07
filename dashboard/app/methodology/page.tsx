import type { Metadata } from "next";
import Link from "next/link";

import { PageSection as Section } from "@/components/PageSection";
import { PlainEnglish } from "@/components/PlainEnglish";
import { DocLink, ReadMore, SourceFile } from "@/components/SourceLinks";
import { Term } from "@/components/Term";
import {
  batchSizes,
  evaluationSet,
  getAccuracy,
  getBatch,
  getInit,
  getMeta,
  getSustained,
  initRange,
  sustainedSummary,
} from "@/lib/data";
import { DATASET_TAG, DATASET_TAG_URL } from "@/lib/site";

export function generateMetadata(): Metadata {
  const meta = getMeta();
  return {
    alternates: { canonical: "/methodology/" },
    title: "Methodology",
    description:
      `How the measurements on this site were made and checked: what is timed, how the ${meta.display.processor} ` +
      "laptop was kept in a fair and steady state, how results were published and verified, and what is not covered.",
  };
}

const LINK = "text-accent hover:text-accent-hover underline-offset-2 hover:underline";
const LIST = "flex list-disc flex-col gap-2 pl-5 leading-relaxed";

function count(n: number): string {
  return n.toLocaleString("en-US");
}

export default function MethodologyPage() {
  const meta = getMeta();
  const accuracy = getAccuracy();
  const batch = getBatch();
  const sustained = getSustained();
  const initData = getInit();

  const latency = meta.sets.latency;
  const init = meta.sets.init;
  const [full, topUp] = [...meta.suites].sort((a, b) => a.first_run_utc.localeCompare(b.first_run_utc));
  const thermal = sustained.thermal;
  const cpuDrift = sustainedSummary(sustained, "cpu");
  const npuDrift = sustainedSummary(sustained, "npu");
  const images = evaluationSet(accuracy, "classification");
  const windows = evaluationSet(accuracy, "anomaly_detection");
  const cellNames = meta.cells.map((c) => c.display_name);
  const imageModel = meta.models.find((m) => m.task === "image_classification")?.model;
  const npuCold = initRange(initData, "npu_int8", "cold");
  const sizes = imageModel ? batchSizes(batch, imageModel) : [];

  return (
    <div className="flex flex-col gap-10">
      <div className="flex flex-col gap-4">
        <h1 className="text-3xl font-semibold tracking-tight">Methodology</h1>
        <PlainEnglish>
          This page explains how the numbers on this site were measured and checked, so you can decide whether to trust
          them: what exactly is timed, how the laptop was kept in a fair and steady state, how the results were
          published and can be re-checked, and what the measurements do not cover. All of it was measured on one
          laptop, so the numbers describe that machine, not every Snapdragon device.
        </PlainEnglish>
        <nav aria-label="On this page" className="text-sm">
          <ul className="flex flex-wrap gap-x-4 gap-y-1">
            {[
              ["timed", "What is timed"],
              ["configurations", "Configurations"],
              ["fair", "Keeping runs fair"],
              ["heat", "Heat and recovery"],
              ["runs", "Full run and top-up run"],
              ["startup", "Startup and accelerator time"],
              ["spikes", "Spikes"],
              ["accuracy", "Accuracy"],
              ["reproducibility", "Reproducibility"],
              ["limitations", "Limitations"],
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

      <p className="text-sm text-ink-secondary">
        The same method is written up in full in <DocLink doc="methodology">the repository’s methodology document</DocLink>, with the
        suite and results documents linked below.
      </p>

      <Section id="timed" title="What is timed">
        <p className="leading-relaxed">
          One measurement is one call that runs the model on an input that is already prepared: the Run call of{" "}
          <Term id="onnx-runtime">ONNX Runtime</Term> and nothing else. Decoding a picture, resizing it and
          normalizing its pixels are not part of any number on this site, because that cost depends on the application
          rather than on the processor. The exception is built into the model: a <Term id="folded-normalization">folded</Term>{" "}
          model does its own normalization as part of its first layer, so that work is inside the timed call (see the
          next section).
        </p>
        <ul className={LIST}>
          <li>
            A run is a number of <Term id="trial">trials</Term>. Each trial pauses so the processor is idle, creates a fresh{" "}
            <Term id="session">session</Term>, makes {count(latency.warmup)} untimed <Term id="warm-up">warm-up</Term> calls and then times{" "}
            {count(latency.iterations)} <Term id="iteration">iterations</Term> one by one. Latency runs use {count(latency.trials)} trials
            with a {count(latency.trial_cooldown_ms)} ms pause before each; the startup runs use {count(init.trials)} trials of{" "}
            {count(init.iterations)} iterations after {count(init.warmup)} warm-up calls.
          </li>
          <li>
            Every configuration is measured {meta.repetitions} times, spread across the whole session (these are its{" "}
            <Term id="repetition">repetitions</Term>). The number shown for a configuration is the median of its{" "}
            {meta.repetitions} results, and the range across them is kept next to it.
          </li>
          <li>
            The reported statistic is the <Term id="p50">p50</Term>, the median latency of all timed iterations of a result: half
            of the calls were faster, half slower. It is an actual observed time and a few unusually slow calls do not
            move it. The slower end of the distribution (<Term id="percentile">p90 and p99</Term>) is recorded too and is in the
            published data.
          </li>
          <li>
            Inputs are generated once from a fixed seed, and the input and output buffers are set up once before timing
            starts (<Term id="iobinding">IoBinding</Term>), so allocating memory is not part of the timed call. The number of <Term id="cpu-threads">CPU threads</Term> is always an explicit setting,
            {` ${latency.threads}`} for every run here, and is recorded with the result.
          </li>
        </ul>
        <ReadMore
          docs={[
            { doc: "methodologyWhatIsTimed", label: "what is timed" },
            { doc: "methodologyTrials", label: "trial structure" },
            { doc: "methodologyStatistics", label: "statistics" },
            { doc: "siteDataAggregation", label: "how values are aggregated" },
          ]}
        />
      </Section>

      <Section id="configurations" title="The configurations">
        <p className="leading-relaxed">
          Every model is measured in a 2×2 matrix of processor (<Term id="cpu">CPU</Term> or <Term id="npu">NPU</Term>) and
          number format (<Term id="fp32">FP32</Term> or <Term id="int8">INT8</Term>): {cellNames.join(", ")}. The{" "}
          <Term id="npu-fp16">NPU FP16</Term> configuration is the FP32 model file computed in{" "}
          <Term id="fp16">FP16</Term> on the NPU, because the NPU has no FP32 arithmetic; it is never
          described as FP32 on the NPU. NPU sessions run in <Term id="strict-mode">strict mode</Term>, so a model that
          would have needed the CPU for any operation is refused rather than timed as a mixture.
        </p>
        <ul className={LIST}>
          <li>
            <strong>Folded files are the primary ones.</strong> The image models use files whose{" "}
            <Term id="normalization">normalization</Term> is merged into the first layer, so every cell starts from the same
            plain pixels and each number covers the whole computation from pixels to results. The versions that
            normalize outside the model (<Term id="external-normalization">external</Term>) are measured as a secondary
            configuration, and the two are compared on the{" "}
            <Link href="/variants/#folding" className={LINK}>
              Graph Variants page
            </Link>
            . The autoencoder has a single variant, because its normalization is a property of one data series.
          </li>
          <li>
            <strong>Batch sizes</strong> {sizes.length > 0 ? sizes.join(", ") : ""}: the number of inputs processed in one call, measured for
            every model and configuration.
          </li>
          <li>
            <strong>Extra configurations:</strong> the external-normalization INT8 files at batch 1;{" "}
            <Term id="finalization-mode">graph finalization mode</Term> 1 on the NPU at the largest batch size (see{" "}
            <Link href="/variants/#finalization" className={LINK}>
              Graph Variants
            </Link>
            ); and a separate set of runs that measure session startup ({init.configurations} configurations, described below).
          </li>
        </ul>
        <ReadMore
          docs={[
            { doc: "methodologyFiles", label: "which model file each result uses" },
            { doc: "modelsFolded", label: "normalization-folded models" },
            { doc: "npuStrict", label: "strict mode" },
            { doc: "siteDataSets", label: "the two measurement sets" },
          ]}
        />
      </Section>

      <Section id="fair" title="Keeping runs fair">
        <ul className={LIST}>
          <li>
            <strong>Each run is its own process.</strong> A run starts with nothing cached in memory, and any problem when
            a run shuts down stays inside that run.
          </li>
          <li>
            <strong>The order is balanced.</strong> Running configurations in a fixed order would hand the same one a cold
            start, or the same neighbour, every time. Instead the runs follow a <Term id="balanced-latin-square">balanced Latin square</Term>:
            each round uses a different order, built so that every configuration goes first equally often and follows every
            other configuration equally often. There is no random seed, so the order can be reproduced exactly (the plan is built in{" "}
            <SourceFile file="suiteConfig" />).
          </li>
          <li>
            <strong>Run identities are deterministic.</strong> Each planned run gets an ID computed from its complete settings (the
            model file&rsquo;s <Term id="sha-256">SHA-256</Term>, processor, precision, batch size, options and repetition). The same
            configuration has the same ID in every suite, whatever the order.
          </li>
          <li>
            <strong>The machine is checked before anything is published.</strong> A <Term id="pre-flight-gate">pre-flight gate</Term>{" "}
            must pass first: the laptop is plugged in and in the Windows power mode “{meta.power.power_mode}”, its sleep timers are
            longer than the whole suite, no other program is using the NPU (reported as a warning, because other users&rsquo; processes cannot
            always be inspected), the processor is idle apart from the benchmark, the benchmark&rsquo;s own health check passes, and a
            thermal baseline is taken. Programs known to do background work, such as Windows updates, indexing and open browsers,
            are named when they are found.
          </li>
          <li>
            <strong>And again before every run.</strong> Power is re-checked and the processor is sampled for background load; the suite
            waits and retries if either is off, and stops (resumable) if power does not come back. A run whose result still carries a
            background-load or unstable-trial warning is repeated once. Every result also records the power state, background load and
            versions of everything it loaded.
          </li>
        </ul>
        <ReadMore
          docs={[
            { doc: "suite", label: "experiment suites" },
            { doc: "suiteGate", label: "the pre-flight gate" },
            { doc: "suiteInFlight", label: "the in-flight check" },
            { doc: "suiteRunOrder", label: "run order" },
            { doc: "suiteRunIds", label: "run IDs" },
            { doc: "methodologySystemState", label: "system state" },
          ]}
        />
      </Section>

      <Section id="heat" title="Heat and recovery">
        <p className="leading-relaxed">
          A laptop that has been working hard runs slower than one that has been idle. To keep that out of the published
          numbers, the benchmark treats the machine&rsquo;s thermal state as something to measure.
        </p>
        <ul className={LIST}>
          <li>
            A <Term id="thermal-probe">thermal probe</Term>, a short fixed workload on the CPU, sets a baseline before anything heats
            the machine. After the continuous runs of the gate, the suite waits until the probe has{" "}
            <Term id="thermal-recovery">recovered</Term> to that baseline before the first timed run.
          </li>
          <li>
            The probe repeats between runs, and once more after the last run. A run that started while the machine was out of tolerance
            and had not recovered is marked <em>thermally unverified</em>: it is not published, and it is repeated only once a probe shows
            the machine has recovered.
          </li>
          <li>
            The tolerance is {thermal.display.tolerance_ratio} and <strong>one-sided</strong>: a probe fails only if it is more
            than that much <em>slower</em> than the baseline. Heat can only slow a machine down, so a probe that is faster than the
            baseline is no sign of a hot machine. Probes faster than the baseline by more than the tolerance are recorded and reported,
            not failed.
          </li>
          {thermal.display.final_faster && (
            <li>
              <strong>An observation, with the cause unconfirmed:</strong> the first CPU probe of a session was slower than later
              ones. In both runs, the probe after the last measurement was {thermal.display.final_faster} faster than the baseline,
              including in the run that started on a machine left idle and cool. Candidates are power management ramping up after idle
              and a firmware speed limit; neither has been confirmed. The one-sided rule does not depend on the cause.
            </li>
          )}
        </ul>
        <p className="leading-relaxed">
          Published latency is therefore <Term id="burst-latency">burst latency</Term>, measured from an idle, recovered machine. Under{" "}
          <Term id="sustained-load">sustained load</Term> the CPU slowed by {cpuDrift?.display.drift_ratio ?? "a measurable amount"} within
          minutes while the NPU stayed flat ({npuDrift?.display.drift_ratio ?? "within the noise"}); that is measured and shown on the{" "}
          <Link href="/sustained/" className={LINK}>
            Sustained Load page
          </Link>
          , separately, and is not used to filter any result.
        </p>
        <ReadMore
          docs={[
            { doc: "suiteThermal", label: "thermal baseline and recovery" },
            { doc: "methodologyBurst", label: "burst vs sustained latency" },
          ]}
        />
      </Section>

      <Section id="runs" title="Full run and top-up run">
        <p className="leading-relaxed">
          The published dataset comes from two runs of the same set of configurations. The <strong>full run</strong> was an overnight
          run that measured every configuration {meta.repetitions} times. It contributed {full ? count(full.attempts_published) : ""} of the{" "}
          {count(meta.results)} published results. After it finished, the thermal probes showed that the machine had become slightly
          faster than its baseline as the night went on, and the tolerance at the time, which judged a probe in <em>either</em>{" "}
          direction, marked the later repetitions of many configurations thermally unverified, although their latencies were
          indistinguishable from the verified repetitions of the same configurations. Following the reasoning above, the tolerance was
          made one-sided.
        </p>
        <p className="leading-relaxed">
          The <strong>top-up run</strong> then repeated only the configurations that were missing a <Term id="publishable">publishable</Term> repetition, once each,
          on a machine left idle and cool, under the corrected rule. It contributed the other {topUp ? count(topUp.attempts_published) : ""}{" "}
          results. The two runs are merged by each run&rsquo;s <em>own</em> publishable flag, not the flag of the suite it belonged to: for
          every configuration the dataset holds exactly {meta.repetitions} attempts, each one verified on its own, taken from whichever run
          has them. The engine version of each run is recorded in the provenance file, and both plans are committed:{" "}
          <SourceFile file="fullSuiteConfig" /> and <SourceFile file="topUpSuiteConfig" />.
        </p>
        <p className="leading-relaxed">
          One correction is recorded. The full run&rsquo;s manifest says the whole run is publishable, which is wrong: it was written
          by an engine version that judged publishability for the suite as a whole only, while some of its individual runs were not
          publishable. The manifest is published unchanged and the correction is recorded in the{" "}
          <Term id="provenance">provenance</Term> file; the suite validator still rejects that manifest for exactly this reason.
        </p>
        <ReadMore
          docs={[
            { doc: "siteDataPublished", label: "published latency results" },
            { doc: "suiteManifest", label: "the suite manifest" },
            { doc: "suitePublishing", label: "publishing suite results" },
            { doc: "methodologyBurst", label: "the first-probe observation" },
          ]}
        />
      </Section>

      <Section id="startup" title="Startup and accelerator time">
        <ul className={LIST}>
          <li>
            <strong>Startup.</strong> Creating an NPU session means compiling the model for the chip. The startup runs time three
            things, in every trial after the same pause: a <Term id="cold-init">cold</Term> session compiled from the model, a{" "}
            <Term id="context-build">context build</Term> that compiles and saves the result, and a{" "}
            <Term id="cached-init">cached</Term> session loaded from the saved result. Before a saved result is used, its outputs must
            match those of a freshly compiled session byte for byte, and the saved result is keyed by everything it depends on (model
            fingerprint, software versions, options, device), so a stale one is never loaded. The timed latency runs use cached sessions,
            so compilation is not in the latency numbers.
          </li>
          <li>
            <strong>Accelerator time.</strong> For NPU results, a separate session created after the timed trials records the{" "}
            <Term id="accelerator-time">accelerator time</Term>, the part of a call the NPU itself spends, from the{" "}
            <Term id="profiling">profile</Term> the backend writes. Profiling slows the host side, so that session&rsquo;s own wall time is
            never used, and nothing from it touches the timed trials. A result is flagged if its accelerator time ever exceeds its latency,
            which would mean one of the two is wrong.
          </li>
        </ul>
        <ReadMore
          docs={[
            { doc: "methodologyInit", label: "initialization and the EP context cache" },
            { doc: "methodologyAccelerator", label: "accelerator time" },
            { doc: "npuCache", label: "the EP context cache" },
          ]}
        />
      </Section>

      <Section id="spikes" title="Spikes">
        <p className="leading-relaxed">
          Occasionally one iteration is far slower than the rest of its trial, most likely because something else ran in that moment
          (an interrupt, another thread, a page fault); the measurements do not record which. These{" "}
          <Term id="latency-spike">spikes</Term> are part of what the machine does, so <strong>no measurement is ever removed</strong>:
          medians, percentiles and means all keep every iteration. The check only reports them. An iteration counts as a spike if it takes
          more than twice its trial&rsquo;s median and also exceeds it by a fixed minimum amount, and a result is flagged when its spikes
          move the mean noticeably or make up a noticeable share of the iterations.
        </p>
        <p className="leading-relaxed">
          The rule is known to be over-sensitive for runs under a millisecond: when a call takes a few hundredths of a millisecond, a
          single iteration a third of a millisecond long is already a spike. The flagged results are all NPU runs of that size, and the
          p50 of flagged and unflagged repetitions of the same configuration agrees closely, which is why the p50, not the mean, is the
          reported statistic. Each model page lists its flagged configurations.
        </p>
        <ReadMore
          docs={[
            { doc: "methodologySpikes", label: "spikes" },
            { doc: "resultsSpikes", label: "variability and spikes in the results" },
          ]}
        />
      </Section>

      <Section id="accuracy" title="Accuracy evaluation">
        <ul className={LIST}>
          <li>
            <strong>Image models</strong> are scored on <Term id="imagenetv2">ImageNetV2</Term>
            {images ? `, ${images.display}` : ""} (the list is committed: <SourceFile file="imagenetV2Manifest" />). It was collected to test whether models generalize beyond the original ImageNet test images, and
            models score lower on it, so absolute accuracies here sit below the figures usually quoted. Compare configurations with
            each other, not with those figures.
          </li>
          <li>
            <strong>The autoencoder</strong> is scored as an <Term id="anomaly-detection">anomaly detector</Term> on the test split of one{" "}
            <Term id="nab">NAB</Term> time series{windows ? ` (${windows.display})` : ""}. Its alarm threshold is chosen on a separate
            validation split only, with a fixed rule; the splits are committed in <SourceFile file="splitManifest" />.
          </li>
          <li>
            Accuracies come with 95% <Term id="confidence-interval">confidence intervals</Term> (Wilson score intervals). Two configurations
            are compared on the same images with the exact <Term id="mcnemar-test">McNemar test</Term>, which looks only at the images one
            gets right and the other wrong; a difference is called <Term id="statistical-significance">significant</Term> when p is below{" "}
            {accuracy.significance_level}.
          </li>
          <li>
            The C++ benchmark engine is checked against Python: for every model file, at every batch size, on the CPU and on the NPU, its
            outputs are compared byte for byte (<Term id="bit-identical">bit-identical</Term>, no tolerance) with reference outputs from the
            Python ONNX Runtime. That is why accuracy measured in Python holds for the engine that was timed.
          </li>
        </ul>
        <p className="text-sm leading-relaxed text-ink-secondary">
          The accuracy of each configuration, and whether differences are real, are on the{" "}
          <Link href="/accuracy/" className={LINK}>
            Accuracy vs Speed page
          </Link>
          .
        </p>
        <ReadMore
          docs={[
            { doc: "accuracy", label: "accuracy method" },
            { doc: "accuracyCaveats", label: "caveats" },
            { doc: "accuracyPaired", label: "paired comparisons" },
            { doc: "accuracyAnomaly", label: "anomaly detection" },
            { doc: "modelsReference", label: "reference outputs" },
          ]}
        />
      </Section>

      <Section id="reproducibility" title="Reproducibility">
        <ul className={LIST}>
          <li>
            <strong>Published data.</strong> <SourceFile file="publishedLatency" /> holds the {count(meta.results)} result files with the
            per-iteration latencies, the manifests of the two runs they came from, and <SourceFile file="provenance" />, which lists for
            every configuration its {meta.repetitions} attempts and the SHA-256 of every file. Any file can be checked against it.
          </li>
          <li>
            <strong>A frozen format.</strong> Results follow <Term id="json-schema">schema</Term> version {meta.results_schema_version}, which is
            frozen: a change in shape would be a new version, and older files stay valid for the version they were written for. Every
            published result passes the validator in its strictest mode.
          </li>
          <li>
            <strong>A tagged dataset.</strong> The data shown here is the repository at the <Term id="git-tag">tag</Term>{" "}
            <a href={DATASET_TAG_URL} className={`${LINK} font-mono`}>
              {DATASET_TAG}
            </a>
            .
          </li>
          <li>
            <strong>Checks on every push.</strong> <Term id="continuous-integration">Continuous integration</Term> rebuilds the website&rsquo;s
            data and the results tables from the published results and fails if they differ from what is committed, validates every
            result, accuracy file and suite manifest against its schema, checks that the numbers quoted in the documentation match the
            results, and builds and tests the engine on both ordinary 64-bit Windows and Windows on Arm.
          </li>
          <li>
            <strong>
              A <Term id="spot-check">spot check</Term>.
            </strong> A short suite repeats a handful of the published configurations and a script compares each rerun with
            the published range, so a reader with the same laptop can test whether their machine reproduces the numbers.
          </li>
        </ul>
        <p className="text-sm text-ink-secondary">
          The files and the commands to check them are on the{" "}
          <Link href="/downloads/#verify" className={LINK}>
            Downloads page
          </Link>
          .
        </p>
        <ReadMore
          docs={[
            { doc: "resultsReproducing", label: "reproducing the results" },
            { doc: "suiteSpotCheck", label: "spot check" },
            { doc: "setupCi", label: "continuous integration" },
            { doc: "resultsSchema", label: "results schema" },
          ]}
        />
      </Section>

      <Section id="limitations" title="Limitations">
        <ul className={LIST}>
          <li>
            <strong>One device, one software stack.</strong> Everything was measured on a {meta.display.summary}, running {meta.os.name}{" "}
            {meta.os.version} (build {meta.os.build}, {meta.os.architecture}), ONNX Runtime {meta.onnxruntime}, the <Term id="qnn">QNN</Term>{" "}
            <Term id="execution-provider">execution provider</Term>{" "}
            {meta.qnn.ep_version} with QNN SDK {meta.qnn.sdk_version} (backend {meta.qnn.backend_build}, {meta.qnn.htp_arch} NPU
            architecture), in the power mode “{meta.power.power_mode}”. Other laptops, chips, drivers or units of the same model may differ.
          </li>
          <li>
            <strong>Not measured:</strong> power draw or energy, temperatures and clock speeds (so the cause of the CPU slowing under sustained
            load is the most likely one, not a proven one), NPU hardware utilization (NPU execution is verified by checking that every
            operation is placed on the NPU), the room&rsquo;s temperature, preprocessing or whole-application latency, and any batch size other
            than those listed above.
          </li>
          <li>
            <strong>Burst, not sustained.</strong> Published latency comes from an idle, recovered machine. A workload that runs for minutes on
            the CPU can be slower than the tables say.
          </li>
          <li>
            <strong>Unexplained findings.</strong> Why the folded INT8 files are faster on the NPU than the external ones, and why finalization
            mode 1 removes that advantage, are only partly explained (
            <Link href="/variants/#open-questions" className={LINK}>
              open questions
            </Link>
            ). The first CPU probe of a session is slower for a reason not yet confirmed (above). NPU startup has a large fixed cost ({npuCold?.display ?? "see the model pages"} to compile the image
            models) that the profile does not account for. For the autoencoder, CPU INT8 is slower than CPU FP32 and the cause was not
            investigated.
          </li>
          <li>
            <strong>Accuracy uses one dataset per task,</strong> an INT8 <Term id="calibration">calibration</Term> set drawn from a different dataset, and for the
            autoencoder one series with a few labelled anomalies. The autoencoder&rsquo;s INT8 version detects more anomalies than its FP32
            version because the calibrated input range clips unusual values, not because it is a better model.
          </li>
        </ul>
        <ReadMore
          docs={[
            { doc: "resultsLimitations", label: "limitations and open questions" },
            { doc: "npuFolded", label: "folded and external INT8 latency" },
            { doc: "npuBatch", label: "batch size and INT8 outputs" },
            { doc: "methodologyNotClaimed", label: "what EdgeBench does not claim" },
          ]}
        />
      </Section>
    </div>
  );
}
