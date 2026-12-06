import type { Metadata } from "next";
import Link from "next/link";

import { SiteNav } from "@/components/SiteNav";
import { cellColorStyles } from "@/lib/colors";
import { getMeta } from "@/lib/data";
import { DATASET_TAG, DATASET_TAG_URL, NAV, REPO_URL, SITE_URL } from "@/lib/site";

import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: "EdgeBench: CPU vs NPU inference on Windows on Snapdragon",
    template: "%s · EdgeBench",
  },
  description:
    "Measured ONNX Runtime inference latency on the CPU and the Qualcomm NPU of a Snapdragon X laptop: " +
    "image classification models and a small autoencoder, FP32, INT8 and FP16, with the method and raw data.",
};

function Header() {
  return (
    <header className="relative border-b border-hairline bg-surface">
      <div className="mx-auto flex max-w-6xl items-center gap-x-6 gap-y-2 px-4 py-4 lg:gap-x-6 xl:gap-x-8">
        <Link href="/" className="shrink-0 text-lg font-semibold tracking-tight">
          EdgeBench
        </Link>
        <SiteNav items={NAV} />
      </div>
    </header>
  );
}

function Footer() {
  const meta = getMeta();
  return (
    <footer className="mt-16 border-t border-hairline bg-surface">
      <div className="mx-auto flex max-w-6xl flex-col gap-1 px-4 py-6 text-sm text-ink-secondary">
        <p>
          Measured on a {meta.display.summary}, {meta.os.name} {meta.os.version} {meta.os.architecture};
          ONNX Runtime {meta.onnxruntime}, QNN execution provider {meta.qnn.ep_version} (QNN SDK{" "}
          {meta.qnn.sdk_version}).
        </p>
        <p>
          Dataset{" "}
          <a href={DATASET_TAG_URL} className="font-mono text-accent underline-offset-2 hover:underline">
            {DATASET_TAG}
          </a>{" "}
          ·{" "}
          <Link href="/methodology/" className="text-accent underline-offset-2 hover:underline">
            Methodology
          </Link>{" "}
          ·{" "}
          <Link href="/how-its-built/" className="text-accent underline-offset-2 hover:underline">
            How it’s built
          </Link>{" "}
          · Source code and data on{" "}
          <a href={REPO_URL} className="text-accent underline-offset-2 hover:underline">
            GitHub
          </a>
        </p>
      </div>
    </footer>
  );
}

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <head>
        <style>{cellColorStyles()}</style>
      </head>
      <body className="font-sans antialiased">
        <Header />
        <main className="mx-auto max-w-6xl px-4 py-8">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
