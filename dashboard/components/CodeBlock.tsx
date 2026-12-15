"use client";

import { useRef, useState } from "react";

/** Copies text with the Clipboard API, or with a temporary selection where it is unavailable (plain http, old browsers). */
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      return document.execCommand("copy");
    } finally {
      document.body.removeChild(area);
    }
  }
}

/**
 * Commands in a block that scrolls sideways instead of wrapping (so a command stays one line and copies
 * exactly), with a copy button. With `wrap`, long text (a citation) wraps instead. The block is focusable so a keyboard user can scroll it.
 */
export function CodeBlock({ code, label, wrap = false }: { code: string; label: string; wrap?: boolean }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  async function copy() {
    const ok = await copyText(code);
    setState(ok ? "copied" : "failed");
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => setState("idle"), 2000);
  }

  return (
    <div className="relative rounded-md border border-hairline bg-surface">
      <pre
        tabIndex={0}
        role="region"
        aria-label={label}
        className={`p-3 pr-20 font-mono text-[0.8125rem] leading-relaxed ${wrap ? "whitespace-pre-wrap break-words" : "overflow-x-auto"}`}
      >
        <code>{code}</code>
      </pre>
      <button
        type="button"
        onClick={copy}
        className="absolute right-2 top-2 min-h-9 min-w-[4.5rem] rounded-md border border-hairline bg-page px-3 text-xs font-medium text-ink hover:border-accent-fill hover:text-accent-hover"
      >
        {state === "copied" ? "Copied" : state === "failed" ? "Copy failed" : "Copy"}
      </button>
      <span className="sr-only" role="status">
        {state === "copied" ? "Commands copied to the clipboard" : ""}
      </span>
    </div>
  );
}
