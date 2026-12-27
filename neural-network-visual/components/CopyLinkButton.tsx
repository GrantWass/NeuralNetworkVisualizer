"use client";

import { useEffect, useRef, useState } from "react";
import { Check, Link2 } from "lucide-react";

/** Copies a link to a page on this site. `path` starts with "/". */
export function CopyLinkButton({ path, label = "Copy link" }: { path: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);

  async function copy() {
    const url = window.location.origin + path;
    try {
      await navigator.clipboard.writeText(url);
    } catch {
      // Clipboard access can be blocked, e.g. inside a course site's frame
      window.prompt("Copy this link:", url);
      return;
    }
    setCopied(true);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setCopied(false), 2000);
  }

  const Icon = copied ? Check : Link2;
  return (
    <button
      type="button"
      onClick={copy}
      className="inline-flex items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1.5 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
    >
      <Icon size={13} aria-hidden="true" />
      <span aria-live="polite">{copied ? "Link copied" : label}</span>
    </button>
  );
}
