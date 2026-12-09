import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";

import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const execFileAsync = promisify(execFile);

let pullInFlight = false;

// pull-narval.sh runs one rsync per (subpath, runs|notebooks) pair, so sum the file lists of every rsync block
function countTransferredFiles(stdout: string): number {
  const lines = stdout.split(/\r?\n/).map((line) => line.trim());
  let count = 0;
  let inFileList = false;
  for (const line of lines) {
    if (line === "receiving incremental file list") {
      inFileList = true;
      continue;
    }
    if (!inFileList) continue;
    if (!line || line.startsWith("sent ") || line.startsWith("total size ")) {
      inFileList = false;
      continue;
    }
    if (!line.endsWith("/")) {
      count += 1;
    }
  }
  return count;
}

export async function POST() {
  if (pullInFlight) {
    return NextResponse.json(
      { ok: false, error: "A Narval pull is already in progress." },
      { status: 409, headers: { "Cache-Control": "no-store" } },
    );
  }

  const scriptPath = path.resolve(process.cwd(), "..", "cluster", "pull-narval.sh");
  if (!fs.existsSync(scriptPath)) {
    return NextResponse.json(
      { ok: false, error: `Pull script not found at ${scriptPath}` },
      { status: 500, headers: { "Cache-Control": "no-store" } },
    );
  }

  pullInFlight = true;
  const startedAt = Date.now();
  try {
    const { stdout, stderr } = await execFileAsync(scriptPath, [], {
      // Default pull covers het-r2-ablation + data-scaling (4 rsync calls)
      timeout: 180_000,
      maxBuffer: 4 * 1024 * 1024,
      env: {
        ...process.env,
        RSYNC_RSH: "ssh -o BatchMode=yes -o ConnectTimeout=10",
      },
    });
    const elapsedMs = Date.now() - startedAt;
    const filesUpdated = countTransferredFiles(stdout);
    const tail = [stdout, stderr]
      .filter(Boolean)
      .join("\n")
      .trim()
      .split(/\r?\n/)
      .slice(-8)
      .join("\n");

    return NextResponse.json(
      {
        ok: true,
        filesUpdated,
        elapsedMs,
        pulledAt: new Date().toISOString(),
        outputTail: tail,
      },
      { headers: { "Cache-Control": "no-store" } },
    );
  } catch (err: unknown) {
    const elapsedMs = Date.now() - startedAt;
    const execErr = err as { message?: string; stderr?: string; stdout?: string };
    const stderrText = (execErr.stderr ?? "").trim();
    const message = stderrText || execErr.message || "Failed to pull from Narval.";
    return NextResponse.json(
      {
        ok: false,
        error: message.split(/\r?\n/).slice(-3).join(" | "),
        elapsedMs,
      },
      { status: 500, headers: { "Cache-Control": "no-store" } },
    );
  } finally {
    pullInFlight = false;
  }
}
