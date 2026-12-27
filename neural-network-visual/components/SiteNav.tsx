"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, X } from "lucide-react";

const LINKS = [
  { href: "/", label: "Neural Network" },
  { href: "/cnn", label: "CNN" },
  { href: "/attention", label: "Attention" },
  { href: "/transformers", label: "Transformers" },
  { href: "/diagram", label: "Diagram" },
  { href: "/teach", label: "For Teachers" },
  { href: "/about", label: "About" },
];

/** The header's links: a row on wide screens, a menu button on phones and tablets. */
export function SiteNav() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  const Icon = open ? X : Menu;
  return (
    <>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-controls="site-nav"
        className="-mr-2 inline-flex h-10 items-center gap-2 rounded-md px-2 text-sm font-medium text-muted-foreground hover:text-foreground lg:hidden"
      >
        <Icon size={20} aria-hidden="true" />
        Menu
      </button>
      <nav
        id="site-nav"
        aria-label="Main"
        className={`${open ? "flex" : "hidden"} absolute inset-x-0 top-full flex-col border-b border-border bg-background p-2 shadow-lg lg:static lg:flex lg:flex-row lg:items-center lg:gap-1 lg:border-0 lg:bg-transparent lg:p-0 lg:shadow-none`}
      >
        {LINKS.map(({ href, label }) => {
          const current = pathname === href;
          return (
            <Link
              key={href}
              href={href}
              onClick={() => setOpen(false)}
              aria-current={current ? "page" : undefined}
              className={`rounded-md px-3 py-3 text-base font-medium transition-colors hover:bg-indigo-50 hover:text-foreground dark:hover:bg-indigo-950/50 lg:py-1.5 lg:text-sm ${
                current ? "text-foreground" : "text-muted-foreground"
              }`}
            >
              {label}
            </Link>
          );
        })}
      </nav>
    </>
  );
}
