/** Site-wide constants that are not measurement data. */

export const REPO_URL = "https://github.com/mstfaatf/edgebench";

/** Where the site is deployed (base URL for metadata and absolute links). */
export const SITE_URL = "https://edgebench-npu.vercel.app/";

/** The social preview image (generated at build time from the data; see scripts/generate-brand-images.mjs). */
export const SOCIAL_IMAGE = "/brand/og-image.png";
export const SOCIAL_IMAGE_ALT = "EdgeBench: CPU vs NPU ML inference on Windows on Snapdragon";

/** The released program (Windows ARM64 zip, SHA256SUMS.txt) on GitHub. */
export const RELEASE_VERSION = "1.0.0";
export const RELEASE_URL = `${REPO_URL}/releases/tag/v${RELEASE_VERSION}`;

/** The git tag of the published latency dataset the site shows. */
export const DATASET_TAG = "latency-dataset-1.0.0";
export const DATASET_TAG_URL = `${REPO_URL}/tree/${DATASET_TAG}`;
/** The repository as it was at the dataset tag, as a zip archive. */
export const DATASET_ARCHIVE_URL = `${REPO_URL}/archive/refs/tags/${DATASET_TAG}.zip`;

/** A page of the repository's documentation on GitHub ("npu.md#batch-size-and-int8-outputs"). */
export function docUrl(page: string): string {
  return `${REPO_URL}/blob/main/docs/${page}`;
}

/** The author, as credited on the About page and in the footer. */
export const AUTHOR = {
  name: "Mustafa Atif",
  github: "https://github.com/mstfaatf",
  /** A one-line description shown under the name; null shows none. */
  role: "Third-year Computing student at Queen’s University (BCS Honours, 2028)" as string | null,
} as const;

export interface NavItem {
  label: string;
  href: string;
}

export const NAV: NavItem[] = [
  { label: "Home", href: "/" },
  { label: "Start here", href: "/start" },
  { label: "Models", href: "/models" },
  { label: "Accuracy vs Speed", href: "/accuracy" },
  { label: "Graph Variants", href: "/variants" },
  { label: "Sustained Load", href: "/sustained" },
  { label: "Methodology", href: "/methodology" },
  { label: "How it’s built", href: "/how-its-built" },
  { label: "Downloads", href: "/downloads" },
  { label: "Glossary", href: "/glossary" },
  { label: "About", href: "/about" },
];
