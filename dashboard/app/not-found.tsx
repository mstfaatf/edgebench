import type { Metadata } from "next";
import Link from "next/link";

import { Logo } from "@/components/Logo";

export const metadata: Metadata = {
  title: "Page not found",
  robots: { index: false },
};

export default function NotFound() {
  return (
    <div className="flex flex-col items-start gap-5 py-8">
      <Logo className="h-16 w-16" />
      <h1 className="text-3xl font-semibold tracking-tight">Page not found</h1>
      <p className="text-lg leading-relaxed">
        There is no page at this address. It may have moved, or the link may be mistyped.
      </p>
      <p className="flex flex-wrap gap-3">
        <Link
          href="/"
          className="rounded-md border border-accent-fill bg-accent-fill px-4 py-2 text-sm font-semibold text-on-accent hover:opacity-90"
        >
          Go to Home
        </Link>
        <Link
          href="/start/"
          className="rounded-md border border-accent-fill px-4 py-2 text-sm font-semibold text-accent hover:bg-accent-fill hover:text-on-accent"
        >
          Start here
        </Link>
      </p>
    </div>
  );
}
