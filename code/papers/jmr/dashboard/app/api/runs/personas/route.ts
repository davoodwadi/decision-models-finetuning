import { NextRequest, NextResponse } from "next/server";

import { loadRunsPersonas } from "@/lib/personas";

export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const idsParam = request.nextUrl.searchParams.get("ids") ?? "";
  const ids = idsParam
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 12);

  const payload = loadRunsPersonas(ids);
  return NextResponse.json(payload, {
    headers: { "Cache-Control": "no-store" },
  });
}
