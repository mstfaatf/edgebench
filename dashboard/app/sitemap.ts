import type { MetadataRoute } from "next";

import { getMeta } from "@/lib/data";
import { NAV, SITE_URL } from "@/lib/site";

export const dynamic = "force-static";

/** Every page of the site: the navigation entries plus one page per model. */
export default function sitemap(): MetadataRoute.Sitemap {
  const paths = [
    ...NAV.map((item) => (item.href === "/" ? "/" : `${item.href}/`)),
    ...getMeta().models.map((m) => `/models/${m.model}/`),
  ];
  return paths.map((path) => ({ url: new URL(path, SITE_URL).toString() }));
}
