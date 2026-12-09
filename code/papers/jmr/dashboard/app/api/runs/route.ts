import { NextResponse } from "next/server";

import { loadRunsCatalog } from "@/lib/runs";

export const dynamic = "force-dynamic";

export async function GET() {
  const catalog = loadRunsCatalog();
  return NextResponse.json(catalog, {
    headers: { "Cache-Control": "no-store" },
  });
}
