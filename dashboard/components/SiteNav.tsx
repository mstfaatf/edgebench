"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useId, useRef, useState } from "react";

import type { NavItem } from "@/lib/site";

/** "/models/resnet18/" and "/models" both belong to the nav item "/models"; "/" only to itself. */
function isCurrent(href: string, pathname: string): boolean {
  const path = pathname.replace(/\/+$/, "") || "/";
  if (href === "/") return path === "/";
  return path === href || path.startsWith(`${href}/`);
}

function NavList({ items, pathname, vertical }: { items: NavItem[]; pathname: string; vertical: boolean }) {
  return (
    <ul
      className={
        vertical
          ? "flex flex-col text-base"
          : "flex flex-wrap gap-x-3 gap-y-1 text-sm xl:gap-x-5"
      }
    >
      {items.map((item) => {
        const itemClass = vertical ? "block rounded-md px-3 py-2.5" : "";
        if (!item.href) {
          return (
            <li key={item.label}>
              <span aria-disabled="true" className={`${itemClass} cursor-default text-ink-secondary`} title="Coming soon">
                {item.label}{" "}
                <span className={vertical ? "text-xs" : "sr-only text-xs xl:not-sr-only"}>(soon)</span>
              </span>
            </li>
          );
        }
        const current = isCurrent(item.href, pathname);
        return (
          <li key={item.label}>
            <Link
              href={item.href === "/" ? "/" : `${item.href}/`}
              aria-current={current ? "page" : undefined}
              className={`${itemClass} font-medium hover:text-accent ${
                current ? "text-accent underline decoration-2 underline-offset-[6px]" : "text-ink"
              } ${vertical && current ? "bg-page" : ""}`}
            >
              {item.label}
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

/**
 * The main navigation: an inline list from the md breakpoint (768 px) up, and below it a menu
 * button that opens a panel. The panel takes focus when it opens; Escape closes it and returns
 * focus to the button; a click outside, focus leaving the menu or a route change closes it.
 */
export function SiteNav({ items }: { items: NavItem[] }) {
  const pathname = usePathname();
  // The path the menu was opened on: navigating elsewhere closes it without an effect.
  const [openOn, setOpenOn] = useState<string | null>(null);
  const open = openOn === pathname;
  const wrapper = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const panelId = useId();

  useEffect(() => {
    if (!open) return;
    panel.current?.querySelector<HTMLElement>("a[href]")?.focus();
    const close = () => setOpenOn(null);
    const onPointerDown = (event: PointerEvent) => {
      if (!wrapper.current?.contains(event.target as Node)) close();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        close();
        button.current?.focus();
      }
    };
    const onFocusIn = (event: FocusEvent) => {
      if (!wrapper.current?.contains(event.target as Node)) close();
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("focusin", onFocusIn);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("focusin", onFocusIn);
    };
  }, [open]);

  return (
    <>
      <nav aria-label="Main" className="hidden md:block">
        <NavList items={items} pathname={pathname} vertical={false} />
      </nav>
      <div ref={wrapper} className="ml-auto md:hidden">
        <button
          ref={button}
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpenOn(open ? null : pathname)}
          className="flex items-center gap-2 rounded-md border border-hairline px-3 py-1.5 text-sm font-medium"
        >
          <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round">
            {open ? (
              <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" />
            ) : (
              <path d="M2 4h12M2 8h12M2 12h12" />
            )}
          </svg>
          Menu
        </button>
        <div
          ref={panel}
          id={panelId}
          hidden={!open}
          className="absolute inset-x-0 top-full z-40 border-b border-hairline bg-surface px-4 pb-4 pt-2 shadow-lg"
        >
          <nav aria-label="Main">
            <NavList items={items} pathname={pathname} vertical={true} />
          </nav>
        </div>
      </div>
    </>
  );
}
