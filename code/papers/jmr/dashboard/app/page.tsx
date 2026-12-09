import { DashboardClient } from "@/components/DashboardClient";
import { loadRunsCatalog } from "@/lib/runs";

export const dynamic = "force-dynamic";

export default function HomePage() {
  const initialCatalog = loadRunsCatalog();
  return <DashboardClient initialCatalog={initialCatalog} />;
}
