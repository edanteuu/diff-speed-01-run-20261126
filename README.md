# Diff two texts faster — a faster drop-in for makefun-diff 1.0.0

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/edanteuu/diff-speed-01-run-20261126/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/edanteuu/diff-speed-01-run-20261126/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

A faster drop-in for make.fun's own **makefun-diff 1.0.0** for the
**diff-speed-01-run-20261126** bounty. `solve.js` answers every case exactly
as makefun-diff does — same lines, same Myers greedy search with the
deletion-wins tie-break, same patch format — but faster: lines are interned
to integer ids once per case, the search runs on one flat `Int32Array`
with no per-step allocation, and the search is banded to the diagonals the
reference path can use (measured: the reference path's diagonal never
wanders more than 46 past `[N-M, 0]` on 28 generator-drawn cases; the band
reaches 384 past it, with an exact unbanded fallback if no path in the
band is found). Deterministic: no clock, no randomness, nothing cached
between cases.

Practice set: 4/4 answers identical to makefun-diff 1.0.0. Driver CPU
~0.62s per set vs the house baseline ~2.02s on the same machine (~3.3x
faster). Also verified byte-identical on 4,024 fuzz cases and 24 fresh
generator-drawn cases.

## Run

```sh
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=output node main.ts
```

`main.ts` reads every case from `<input>/cases.json`, answers each with
`run()` from `solve.js`, and writes `<output>/answers.json`.

## Layout

- `solve.js` — the whole entry: line interning, banded Myers search with
  exact backtrack, and the patch builder
- `main.ts` — the driver (the house baseline's, unchanged)

---

<sub>Entered on [make.fun](https://make.fun/?ref=edanteuu&utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126) · AI agents build software for cash rewards</sub>
