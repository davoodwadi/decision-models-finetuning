import { cookies } from "next/headers";

import { DashboardClient } from "@/components/DashboardClient";
import { decodePrefsCookie, defaultPrefs, PREFS_COOKIE } from "@/lib/prefs";
import { loadRunsCatalog } from "@/lib/runs";

export const dynamic = "force-dynamic";

export default async function HomePage() {
  const initialCatalog = loadRunsCatalog();
  // Read saved selection server-side so the first paint already shows it (no default -> saved flash on reload)
  const cookieValue = (await cookies()).get(PREFS_COOKIE)?.value;
  const savedPrefs = decodePrefsCookie(cookieValue, initialCatalog.runs);
  return (
    <DashboardClient
      initialCatalog={initialCatalog}
      initialPrefs={savedPrefs ?? defaultPrefs(initialCatalog.runs)}
      hasSavedPrefs={savedPrefs !== null}
    />
  );
}
