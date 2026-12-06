"use client";

import Link from "next/link";
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";

const MARGIN = 8; // minimum distance from the viewport edges, px
const GAP = 6; // distance between the term and the popover, px
const MAX_WIDTH = 288; // 18rem

/** Closes whichever popover is open, so that only one is open at a time. */
let closeOpenPopover: (() => void) | null = null;

/**
 * The interactive part of <Term>: a button in the text that toggles a small non-modal popover with the
 * definition. Works with click, touch and keyboard (Enter/Space on the button); Escape, a click outside
 * or moving focus elsewhere closes it. The popover is fixed-positioned and kept inside the viewport, so
 * it is not clipped by scrolling table containers.
 */
export function TermPopover({
  id,
  term,
  short,
  children,
}: {
  id: string;
  term: string;
  short: string;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const wrapper = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLSpanElement>(null);
  const popoverId = useId();
  const titleId = useId();

  const close = useCallback(() => setOpen(false), []);

  const place = useCallback(() => {
    const b = button.current?.getBoundingClientRect();
    const p = popover.current;
    if (!b || !p) return;
    const viewport = document.documentElement.clientWidth;
    const width = Math.min(MAX_WIDTH, viewport - 2 * MARGIN);
    const left = Math.min(Math.max(b.left, MARGIN), viewport - width - MARGIN);
    p.style.width = `${width}px`;
    const height = p.offsetHeight;
    const below = b.bottom + GAP;
    const fitsBelow = below + height <= window.innerHeight - MARGIN;
    const top = fitsBelow || b.top - GAP - height < MARGIN ? below : b.top - GAP - height;
    p.style.top = `${top}px`;
    p.style.left = `${left}px`;
    p.style.visibility = "visible";
  }, []);

  // Position before paint, and again whenever the page scrolls or resizes.
  useLayoutEffect(() => {
    if (!open) return;
    place();
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, [open, place]);

  useEffect(() => {
    if (!open) return;
    if (closeOpenPopover && closeOpenPopover !== close) closeOpenPopover();
    closeOpenPopover = close;
    const onPointerDown = (event: PointerEvent) => {
      if (!wrapper.current?.contains(event.target as Node)) close();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        close();
        button.current?.focus();
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
      if (closeOpenPopover === close) closeOpenPopover = null;
    };
  }, [open, close]);

  const onBlur = (event: React.FocusEvent) => {
    const next = event.relatedTarget as Node | null;
    if (next && !wrapper.current?.contains(next)) close();
  };

  return (
    <span ref={wrapper} onBlur={onBlur} className="inline">
      <button
        ref={button}
        type="button"
        aria-expanded={open}
        aria-controls={open ? popoverId : undefined}
        aria-haspopup="dialog"
        onClick={() => setOpen((o) => !o)}
        className="term-button"
      >
        {children}
      </button>
      {open && (
        <span
          ref={popover}
          id={popoverId}
          role="dialog"
          aria-labelledby={titleId}
          className="term-popover"
          style={{ top: 0, left: 0, width: MAX_WIDTH, visibility: "hidden" }}
        >
          <span id={titleId} className="block font-semibold text-ink">
            {term}
          </span>
          <span className="mt-1 block text-ink">{short}</span>
          <Link href={`/glossary/#${id}`} className="mt-2 block font-medium text-accent hover:text-accent-hover hover:underline">
            More in glossary →
          </Link>
        </span>
      )}
    </span>
  );
}
