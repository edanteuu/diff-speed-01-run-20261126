// Diff v2 driver: whole-file WASM fast path, per-case JS fallback.
// Reads every case from /input/cases.json (or MAKEFUN_INPUT_DIR), answers
// them with the WASM runAll over the raw bytes, and writes
// /output/answers.json (or MAKEFUN_OUTPUT_DIR). On any WASM failure it falls
// back to JSON.parse + the per-case run() from solve.js (which itself falls
// back to the JS solve), so the answers are always produced.

import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

// V8's incremental marking off, set before solve.js is imported so all of its work runs under it (the rules: the house
// baseline runs with --no-incremental-marking, and an entry may tune V8's flags too).
setFlagsFromString('--no-incremental-marking');

/** solve.js, imported by its URL (a .js module carries no types) and typed by its contract. */
const { run, runAllCases } = (await import(new URL('./solve.js', import.meta.url).href)) as {
  run: (input: unknown) => unknown;
  runAllCases: (buf: Buffer) => unknown[];
};

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const buf = readFileSync(join(INPUT_DIR, 'cases.json'));
let answers: unknown[];
try {
  answers = runAllCases(buf);
} catch {
  const cases = JSON.parse(buf.toString('utf8')) as { id: string; input: unknown }[];
  answers = [];
  for (const c of cases) answers.push(run(c.input));
}
writeFileSync(join(OUTPUT_DIR, 'answers.json'), JSON.stringify(answers));
