import { useSyncExternalStore } from "react";

const QUERY = "(max-width: 639px)"; // below Tailwind's `sm`

function subscribe(onChange: () => void) {
  const media = window.matchMedia(QUERY);
  media.addEventListener("change", onChange);
  return () => media.removeEventListener("change", onChange);
}

/** True on phone-width screens. False on the server, so prefer CSS where it can do the job. */
export function useIsPhone(): boolean {
  return useSyncExternalStore(subscribe, () => window.matchMedia(QUERY).matches, () => false);
}
