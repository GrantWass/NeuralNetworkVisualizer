import { useEffect, useRef } from "react";

/** Runs `start` once, when the returned ref's element first scrolls into view. For work too heavy to do on load. */
export function useOnFirstView<T extends HTMLElement>(start: () => void) {
  const ref = useRef<T>(null);
  const latest = useRef(start);
  useEffect(() => { latest.current = start; });
  useEffect(() => {
    const seen = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      seen.disconnect();
      latest.current();
    });
    seen.observe(ref.current!);
    return () => seen.disconnect();
  }, []);
  return ref;
}
