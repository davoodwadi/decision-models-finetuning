import fs from "node:fs";

export interface ParsedCsv {
  headers: string[];
  rows: Record<string, string>[];
  droppedIncompleteLine: boolean;
}

function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          current += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      out.push(current);
      current = "";
    } else {
      current += ch;
    }
  }
  out.push(current);
  return out;
}

export function parseCsvText(
  raw: string,
  includeColumn?: (header: string) => boolean,
): ParsedCsv {
  if (!raw || raw.trim().length === 0) {
    return { headers: [], rows: [], droppedIncompleteLine: false };
  }

  // Drop a trailing line that does not end with a newline because active training may be mid-write.
  const endsWithNewline = raw.endsWith("\n");
  const lines = raw.split(/\r?\n/);
  let droppedIncompleteLine = false;
  if (endsWithNewline) {
    lines.pop();
  } else if (lines.length > 1) {
    lines.pop();
    droppedIncompleteLine = true;
  } else {
    return { headers: [], rows: [], droppedIncompleteLine: true };
  }

  if (lines.length === 0 || lines[0].trim().length === 0) {
    return { headers: [], rows: [], droppedIncompleteLine };
  }

  const allHeaders = splitCsvLine(lines[0]);
  const keptIndices: number[] = [];
  const keptHeaders: string[] = [];
  for (let i = 0; i < allHeaders.length; i += 1) {
    const h = allHeaders[i];
    if (!includeColumn || includeColumn(h)) {
      keptIndices.push(i);
      keptHeaders.push(h);
    }
  }

  const rows: Record<string, string>[] = [];
  for (let r = 1; r < lines.length; r += 1) {
    const line = lines[r];
    if (line.length === 0) continue;
    const fields = splitCsvLine(line);
    if (fields.length !== allHeaders.length) {
      // Skip torn row if encountered at tail; fail-fast only if structural corruption mid-file is needed
      continue;
    }
    const obj: Record<string, string> = {};
    for (let k = 0; k < keptIndices.length; k += 1) {
      obj[keptHeaders[k]] = fields[keptIndices[k]];
    }
    rows.push(obj);
  }

  return { headers: keptHeaders, rows, droppedIncompleteLine };
}

export function readCsvFile(
  filePath: string,
  includeColumn?: (header: string) => boolean,
): ParsedCsv {
  if (!fs.existsSync(filePath)) {
    return { headers: [], rows: [], droppedIncompleteLine: false };
  }
  const raw = fs.readFileSync(filePath, "utf-8");
  return parseCsvText(raw, includeColumn);
}

export function parseNullableNumber(val: string | number | null | undefined): number | null {
  if (val === null || val === undefined) return null;
  if (typeof val === "number") {
    return Number.isFinite(val) ? val : null;
  }
  const trimmed = val.trim();
  if (trimmed === "" || trimmed.toLowerCase() === "nan" || trimmed.toLowerCase() === "null") {
    return null;
  }
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}
