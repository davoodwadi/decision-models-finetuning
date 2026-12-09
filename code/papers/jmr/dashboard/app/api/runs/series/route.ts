import { NextRequest, NextResponse } from "next/server";

import { loadRunsSeries } from "@/lib/runs";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const idsParam = request.nextUrl.searchParams.get("ids") ?? "";
  const smoothParam = request.nextUrl.searchParams.get("smooth") ?? "100";
  const ids = idsParam
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 12);
  const smooth = Number.isFinite(Number(smoothParam))
    ? Math.max(1, Math.min(500, Math.floor(Number(smoothParam))))
    : 100;

  const payload = loadRunsSeries(ids, smooth);
  return NextResponse.json(payload, {
    headers: { "Cache-Control": "no-store" },
  });
}
