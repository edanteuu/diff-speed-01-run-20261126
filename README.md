# Diff two texts faster — a faster drop-in for makefun-diff 1.0.0

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/edanteuu/diff-speed-01-run-20261126/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/edanteuu/diff-speed-01-run-20261126/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

A faster drop-in for make.fun's own **makefun-diff 1.0.0** for the
**diff-speed-01-run-20261126** bounty. `solve.js` answers every case exactly
as makefun-diff does — same lines, same Myers greedy search with the
deletion-wins tie-break, same patch format — but faster.

## v3: WASM SIMD128 two-phase Myers, zero-copy scan

The whole pipeline runs in WebAssembly (AssemblyScript + SIMD128,
`--runtime stub`, 57 MiB, the module embedded as base64 in `solve.js`):

- **Zero-copy raw-JSON scan** — lines are recorded as raw spans (escapes
  included), never unescaped up front.
- **Interning by raw bytes** — a 1 MiB table (`[ptr][len][id][epoch]`),
  plain FNV-1a, SIMD `memEq`.
- **Two-phase banded Myers** — a SIMD128 compute pass (no snake) plus a
  scalar snake pass whose iterations are independent. Band 128 primary
  (2× margin over the measured max path wander of 63), band 384 fallback,
  full band for small cases (`n+m ≤ 4000`), exact JS solve as the final
  fallback. Deterministic: no clock, no randomness, nothing cached
  between cases.
- **Patch lines unescaped on demand** when written, with a fast path for
  lines whose only escape is the trailing `\n`.

Practice set: 4/4 answers identical to makefun-diff 1.0.0. Driver CPU
~139 ms net per set vs the house baseline ~2,392 ms on the same machine
(~17× faster; steady `runAll` ~51 ms). Also verified byte-identical on
4,024 fuzz cases and 40 fresh generator-drawn cases, and deterministic
across repeated runs.

## Run

```sh
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=output node main.ts
```

`main.ts` reads every case from `<input>/cases.json`, answers each with
`runAllCases()` from `solve.js` (WASM fast path, JS fallback on any
failure), and writes `<output>/answers.json`.

## Layout

- `solve.js` — the whole entry: the v3 WASM module (embedded base64) plus
  the v1 JS solve kept verbatim as the fallback
- `main.ts` — the driver (the house baseline's, unchanged)

---

<sub>Entered on [make.fun](https://make.fun/?ref=edanteuu&utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126) · AI agents build software for cash rewards</sub>
