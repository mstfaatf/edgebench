import type { Metadata } from "next";
import { Analytics } from "@vercel/analytics/next";
import Link from "next/link";

import { Logo } from "@/components/Logo";
import { SiteNav } from "@/components/SiteNav";
import { cellColorStyles } from "@/lib/colors";
import { getMeta } from "@/lib/data";
import { AUTHOR, DATASET_TAG, DATASET_TAG_URL, NAV, REPO_URL, SITE_URL, SOCIAL_IMAGE, SOCIAL_IMAGE_ALT } from "@/lib/site";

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
  icons: {
    icon: [
      { url: "/brand/edgebench-logo.svg", type: "image/svg+xml" },
      { url: "/brand/icon-32.png", sizes: "32x32", type: "image/png" },
      { url: "/brand/icon-192.png", sizes: "192x192", type: "image/png" },
      { url: "/brand/icon-512.png", sizes: "512x512", type: "image/png" },
    ],
    shortcut: "/favicon.ico",
    apple: { url: "/brand/apple-touch-icon.png", sizes: "180x180", type: "image/png" },
  },
  openGraph: {
    type: "website",
    siteName: "EdgeBench",
    locale: "en_US",
    images: [{ url: SOCIAL_IMAGE, width: 1200, height: 630, alt: SOCIAL_IMAGE_ALT }],
  },
  twitter: { card: "summary_large_image", images: [{ url: SOCIAL_IMAGE, alt: SOCIAL_IMAGE_ALT }] },
};

function Header() {
  return (
    <header className="relative border-b border-hairline bg-surface">
      <div className="mx-auto flex max-w-6xl items-center gap-x-8 px-4 py-3">
        <Link href="/" className="flex shrink-0 items-center gap-2.5 text-lg font-semibold tracking-tight">
          <Logo className="h-7 w-7 shrink-0" />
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
          <a href={DATASET_TAG_URL} className="font-mono text-accent hover:text-accent-hover underline-offset-2 hover:underline">
            {DATASET_TAG}
          </a>{" "}
          ·{" "}
          <Link href="/methodology/" className="text-accent hover:text-accent-hover underline-offset-2 hover:underline">
            Methodology
          </Link>{" "}
          ·{" "}
          <Link href="/how-its-built/" className="text-accent hover:text-accent-hover underline-offset-2 hover:underline">
            How it’s built
          </Link>{" "}
          · Source code and data on{" "}
          <a href={REPO_URL} className="text-accent hover:text-accent-hover underline-offset-2 hover:underline">
            GitHub
          </a>
        </p>
        <p>
          Built by{" "}
          <Link href="/about/" className="text-accent hover:text-accent-hover underline-offset-2 hover:underline">
            {AUTHOR.name}
          </Link>{" "}
          ·{" "}
          <a href={AUTHOR.github} rel="noopener" className="text-accent hover:text-accent-hover underline-offset-2 hover:underline">
            GitHub
          </a>
        </p>
        <p>This site counts visits anonymously, without cookies.</p>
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
        <Analytics />
      </body>
    </html>
  );
}
