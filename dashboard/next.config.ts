import type { NextConfig } from "next";

// Fully static site: `next build` writes plain HTML, CSS and JS to out/.
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
  trailingSlash: true,
};

export default nextConfig;
