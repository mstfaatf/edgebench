import type { Metadata } from "next";
import Link from "next/link";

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
    <header className="border-b border-hairline bg-surface">
      <div className="mx-auto flex max-w-6xl flex-wrap items-baseline gap-x-8 gap-y-2 px-4 py-4">
        <Link href="/" className="text-lg font-semibold tracking-tight">
          EdgeBench
        </Link>
        <nav aria-label="Main">
          <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
            {NAV.map((item) =>
              item.href ? (
                <li key={item.label}>
                  <Link href={item.href} className="font-medium text-ink hover:text-accent">
                    {item.label}
                  </Link>
                </li>
              ) : (
                <li key={item.label}>
                  <span aria-disabled="true" className="cursor-default text-ink-secondary" title="Coming soon">
                    {item.label} <span className="text-xs">(soon)</span>
                  </span>
                </li>
              ),
            )}
          </ul>
        </nav>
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
          Measured on a {meta.device.model} ({meta.cpu}), {meta.os.name} {meta.os.version} {meta.os.architecture};
          ONNX Runtime {meta.onnxruntime}, QNN execution provider {meta.qnn.ep_version} (QNN SDK{" "}
          {meta.qnn.sdk_version}).
        </p>
        <p>
          Dataset{" "}
          <a href={DATASET_TAG_URL} className="font-mono text-accent underline-offset-2 hover:underline">
            {DATASET_TAG}
          </a>{" "}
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
