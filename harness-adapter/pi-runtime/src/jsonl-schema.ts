import type { AgentToolResult } from "@earendil-works/pi-agent-core";
import { isRecord } from "./protocol.js";

interface Field {
  depth: number;
  types: Set<string>;
  rows: Set<number>;
  array_length?: [number, number];
}

function fieldPath(parent: string, key: string) {
  if (!key || /[.[\]]/.test(key)) return parent + "[" + JSON.stringify(key) + "]";
  return parent ? parent + "." + key : key;
}

export function summarizeJsonl(
  reply: AgentToolResult<unknown>, page: { offset: number; limit: number }, fieldBytes: number,
) {
  const details = isRecord(reply.details) ? reply.details : {};
  if (reply.isError || details.resultCategory === "failure") return { error: "read_failed" };
  if (details.eof) return { sampled_rows: 0, eof: true, truncated: false, fields: {} };
  const part = reply.content[0];
  if (part?.type !== "text" || reply.content.length !== 1) return { error: "expected_text" };
  const cut = isRecord(details.truncation) ? details.truncation : {};
  if (cut.firstLineExceedsLimit) return { error: "line_too_long", sampled_rows: 0, truncated: true };

  // Pi appends paging instructions after the requested lines or the last complete line fitting its byte cap.
  const limit = typeof cut.outputLines === "number" ? Math.min(page.limit, cut.outputLines) : page.limit;
  const lines = part.text.split("\n", limit + 1);
  const fields = new Map<string, Field>();
  let sampled = 0, invalid = 0, nonObjects = 0;
  let firstInvalid: number | undefined;
  let fieldsTruncated = false;

  function visit(path: string, value: unknown, depth: number) {
    if (depth > 6 || path.length > 128) {
      fieldsTruncated = true;
      return;
    }
    let field = fields.get(path);
    if (!field) {
      field = { depth, types: new Set(), rows: new Set() };
      fields.set(path, field);
    }
    field.rows.add(sampled);
    field.types.add(value === null ? "null" : Array.isArray(value) ? "array" : typeof value);
    if (Array.isArray(value)) {
      const [min, max] = field.array_length ?? [value.length, value.length];
      field.array_length = [Math.min(min, value.length), Math.max(max, value.length)];
      for (const item of value) visit(path + "[]", item, depth + 1);
    } else if (isRecord(value)) {
      for (const [key, item] of Object.entries(value)) visit(fieldPath(path, key), item, depth + 1);
    }
  }

  for (const [index, line] of lines.slice(0, limit).entries()) {
    if (!line.trim()) continue;
    let row: unknown;
    try { row = JSON.parse(line); }
    catch {
      invalid++;
      firstInvalid ??= page.offset + index;
      continue;
    }
    if (!isRecord(row)) {
      nonObjects++;
      continue;
    }
    sampled++;
    for (const [key, value] of Object.entries(row)) visit(fieldPath("", key), value, 1);
  }

  const summary = new Map<string, object>();
  // A wide nested object should not crowd out the remaining top-level fields.
  for (const [path, field] of [...fields].sort((a, b) => a[1].depth - b[1].depth)) {
    const info = { types: [...field.types], rows: field.rows.size, array_length: field.array_length };
    const bytes = Buffer.byteLength(JSON.stringify([path, info]));
    if (bytes > fieldBytes) {
      fieldsTruncated = true;
      continue;
    }
    fieldBytes -= bytes;
    summary.set(path, info);
  }
  return {
    sampled_rows: sampled, fields: Object.fromEntries(summary),
    ...(invalid && { invalid_rows: invalid, first_invalid_line: firstInvalid }),
    ...(nonObjects && { non_object_rows: nonObjects }),
    ...(fieldsTruncated && { fields_truncated: true }),
    truncated: fieldsTruncated || !!cut.truncated || lines.length > limit,
  };
}
