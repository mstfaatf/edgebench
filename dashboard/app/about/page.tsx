import type { Metadata } from "next";
import Link from "next/link";

import { CodeBlock } from "@/components/CodeBlock";
import { GitHubIcon, LinkedInIcon, MailIcon } from "@/components/Icons";
import { PageSection as Section } from "@/components/PageSection";
import { PlainEnglish } from "@/components/PlainEnglish";
import { SourceFile } from "@/components/SourceLinks";
import { Term } from "@/components/Term";
import { getHeadline, getMeta, headlineModels, modelName, modelSpeedups } from "@/lib/data";
import { DATASET_TAG, DATASET_TAG_URL, AUTHOR, REPO_URL, SITE_URL } from "@/lib/site";

const DESCRIPTION =
  "Who built EdgeBench, why, what the project consists of, which open-source projects and datasets it builds on, " +
  "and how to cite it.";

export function generateMetadata(): Metadata {
  const title = `About ${AUTHOR.name} and EdgeBench`;
  return {
    alternates: { canonical: "/about/" },
    title,
    description: DESCRIPTION,
    openGraph: { type: "profile", title, description: DESCRIPTION, url: "/about/", firstName: "Mustafa", lastName: "Atif" },
    twitter: { title, description: DESCRIPTION },
  };
}

const LINK = "text-accent hover:text-accent-hover underline-offset-2 hover:underline";
const LIST = "flex list-disc flex-col gap-2 pl-5 leading-relaxed";

/** An external link that opens a project's own page; it is told not to pass the referrer or window to the target. */
function Ext({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a href={href} rel="noopener" className={LINK}>
      {children}
    </a>
  );
}

function ContactLink({ href, icon, children }: { href: string; icon: React.ReactNode; children: React.ReactNode }) {
  return (
    <a
      href={href}
      rel="noopener"
      className="flex items-center gap-2 rounded-md border border-hairline px-3 py-2 text-sm font-medium hover:border-accent-fill hover:text-accent-hover"
    >
      {icon}
      {children}
    </a>
  );
}

/** The projects and data sets the work builds on: the name links to the project, the note says what it is used for. */
const CREDITS: { name: string; href: string; note: string }[] = [
  { name: "ONNX Runtime", href: "https://github.com/microsoft/onnxruntime", note: "runs every model on both processors" },
  {
    name: "ONNX Runtime QNN execution provider and Qualcomm QNN libraries",
    href: "https://github.com/onnxruntime/onnxruntime-qnn",
    note: "connect ONNX Runtime to the NPU",
  },
  { name: "PyTorch and torchvision", href: "https://pytorch.org", note: "the image models and their pretrained weights" },
  { name: "timm", href: "https://github.com/huggingface/pytorch-image-models", note: "the EfficientNet-Lite0 model and weights" },
  { name: "TensorFlow and Keras", href: "https://www.tensorflow.org", note: "training the autoencoder, in a Colab notebook" },
  { name: "ImageNetV2", href: "https://github.com/modestyachts/ImageNetV2", note: "the images the models are scored on" },
  { name: "Imagenette", href: "https://github.com/fastai/imagenette", note: "images for calibrating the INT8 models" },
  { name: "Numenta Anomaly Benchmark", href: "https://github.com/numenta/NAB", note: "the time series the autoencoder is trained and scored on" },
  { name: "Next.js", href: "https://nextjs.org", note: "this website" },
  { name: "Tailwind CSS", href: "https://tailwindcss.com", note: "this website's styling" },
  { name: "Recharts", href: "https://recharts.org", note: "this website's charts" },
];

export default function AboutPage() {
  const meta = getMeta();
  const headline = getHeadline();
  const image = headline.speedup_ranges.find((r) => r.speedup === "npu_int8_vs_cpu_fp32");
  const others = headlineModels(headline).filter((m) => !image?.models.includes(m));

  const person = {
    "@context": "https://schema.org",
    "@type": "Person",
    name: AUTHOR.name,
    url: new URL("/about/", SITE_URL).toString(),
    sameAs: [AUTHOR.github, AUTHOR.linkedin],
  };

  return (
    <div className="flex flex-col gap-10">
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(person).replace(/</g, "\\u003c") }} />

      <div className="flex flex-col gap-4">
        <h1 className="text-3xl font-semibold tracking-tight">About</h1>
        <PlainEnglish>
          EdgeBench was built by {AUTHOR.name} to find out when the neural processor (<Term id="npu">NPU</Term>) of a Snapdragon
          laptop really is faster than its ordinary processor (<Term id="cpu">CPU</Term>) for machine-learning work, and to
          publish the measurements, the method and the code so anyone can check the answer.
        </PlainEnglish>
        <nav aria-label="On this page" className="text-sm">
          <ul className="flex flex-wrap gap-x-4 gap-y-1">
            {[
              ["author", "Who built it"],
              ["why", "Why"],
              ["work", "What I did"],
              ["credits", "Credits"],
              ["cite", "Citing this work"],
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

      <Section id="author" title="Who built it">
        <div className="flex flex-col gap-4 rounded-lg border border-hairline bg-surface p-4">
          <div>
            <p className="text-2xl font-semibold tracking-tight">{AUTHOR.name}</p>
            {AUTHOR.role && <p className="mt-1 text-ink-secondary">{AUTHOR.role}</p>}
          </div>
          <ul className="flex flex-wrap gap-3">
            <li>
              <ContactLink href={AUTHOR.github} icon={<GitHubIcon className="h-5 w-5 shrink-0" />}>
                GitHub: github.com/mstfaatf
              </ContactLink>
            </li>
            <li>
              <ContactLink href={AUTHOR.linkedin} icon={<LinkedInIcon className="h-5 w-5 shrink-0" />}>
                LinkedIn: linkedin.com/in/mstfaatf
              </ContactLink>
            </li>
            <li>
              <ContactLink href={`mailto:${AUTHOR.email}`} icon={<MailIcon className="h-5 w-5 shrink-0" />}>
                <span className="break-all">Email: {AUTHOR.email}</span>
              </ContactLink>
            </li>
          </ul>
        </div>
      </Section>

      <Section id="why" title="Why I built it">
        <p className="leading-relaxed">
          Laptops with a Snapdragon X chip carry an NPU, and the usual claim is that it makes AI models run faster. I wanted to
          know when that is true. So EdgeBench runs the same models with <Term id="onnx-runtime">ONNX Runtime</Term> on the CPU
          and, through Qualcomm&rsquo;s <Term id="qnn">QNN</Term> libraries, on the NPU, and records how long each{" "}
          <Term id="inference">inference</Term> takes, how accurate the results are, and how the answer changes with the
          model, the number format and the batch size.
        </p>
        <p className="leading-relaxed">
          The answer so far is not a simple yes.{" "}
          {image && (
            <>
              For the {image.models.length} image models the NPU, running <Term id="int8">INT8</Term> versions, is{" "}
              {image.display} faster than the CPU running the original <Term id="fp32">FP32</Term> models.{" "}
            </>
          )}
          {others.map((model) => (
            <span key={model}>
              For the small {modelName(meta, model)} it runs at {modelSpeedups(headline, model)?.display.npu_int8_vs_cpu_fp32}{" "}
              the CPU&rsquo;s speed.{" "}
            </span>
          ))}
          These numbers describe one laptop and one measurement method, both written down on the{" "}
          <Link href="/methodology/" className={LINK}>
            methodology page
          </Link>
          .
        </p>
      </Section>

      <Section id="work" title="What I did">
        <ul className={LIST}>
          <li>
            Wrote the benchmark program in C++: it loads ONNX Runtime explicitly, runs a model on the CPU or on the NPU, times
            only the model call, records the state of the machine, and stops an NPU run if any part of the model would run on the CPU instead.
          </li>
          <li>
            Prepared the models: exported the image models, trained a small autoencoder, and wrote the{" "}
            <Term id="quantization">quantization</Term> steps that turn them into INT8 versions, with a recipe recorded for
            every model file.
          </li>
          <li>
            Made the work reproducible: pinned downloads, a recorded hash for every published file, automatic checks on every
            change, and a published dataset of {meta.results.toLocaleString("en-US")} results across{" "}
            {meta.configurations.toLocaleString("en-US")} configurations that can be checked against those hashes (see{" "}
            <Link href="/downloads/" className={LINK}>
              Downloads
            </Link>
            ).
          </li>
          <li>
            Measured accuracy as well as speed, on <Term id="imagenetv2">ImageNetV2</Term> and a time-series data set, so the
            speedups can be read next to what they cost.
          </li>
          <li>
            Released version 1.0.0 of the program as a Windows ARM64 package (tag{" "}
            <Ext href={`${REPO_URL}/tree/v1.0.0`}>v1.0.0</Ext>) and tagged the dataset as{" "}
            <Ext href={DATASET_TAG_URL}>{DATASET_TAG}</Ext>.
          </li>
          <li>
            Built this website, which shows the published data and nothing else: every number on it comes from the data files.
          </li>
        </ul>
        <p className="text-sm text-ink-secondary">
          All of it is open source: <Ext href={REPO_URL}>{REPO_URL.replace("https://", "")}</Ext>.
        </p>
      </Section>

      <Section id="credits" title="Credits">
        <p className="leading-relaxed">EdgeBench stands on the work of these projects and data sets:</p>
        <ul className={LIST}>
          {CREDITS.map((c) => (
            <li key={c.name}>
              <Ext href={c.href}>{c.name}</Ext>: {c.note}.
            </li>
          ))}
        </ul>
        <p className="leading-relaxed">
          None of these is stored in the EdgeBench repository, and each keeps its own license. The versions used and their
          licenses are listed in <SourceFile file="thirdPartyNotices" />, and EdgeBench&rsquo;s own license and how to reuse the
          data are on the{" "}
          <Link href="/downloads/#license" className={LINK}>
            Downloads page
          </Link>
          .
        </p>
      </Section>

      <Section id="cite" title="Citing this work">
        <p className="leading-relaxed">If you use the code, the data or the results, please cite them like this:</p>
        <CodeBlock
          label="Suggested citation"
          wrap
          code={`Atif, M. (2026). EdgeBench: CPU vs NPU inference on Windows on Snapdragon. ${REPO_URL}. Data: EdgeBench latency dataset (tag ${DATASET_TAG}). Website: ${SITE_URL}`}
        />
      </Section>
    </div>
  );
}
