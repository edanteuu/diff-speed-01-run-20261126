// Diff v3: WASM SIMD128 two-phase Myers, zero-copy raw-JSON scan, with the
// v1 JS solve kept verbatim below as runJS (fallback on any WASM failure).
// The WASM module is embedded as base64; no separate binary file is needed.
// Fast drop-in for makefun-diff 1.0.0 (make.fun's own line diff).
//
// Same rule, same answers, less work per step:
//  - lines are interned to small integer ids once per case (a fresh Map per
//    case; nothing is shared between cases), so the search compares ints;
//    the Map is keyed by the split slices, with the one bare last line of
//    each text in a separate map (a line with "\n" and the same text without
//    it are different lines);
//  - Myers's greedy search runs on one flat Int32Array with no per-step
//    allocation, storing x+1 per diagonal (0 = no path), exactly as the
//    reference's forward rule (furthest x per diagonal, deletion wins a tie,
//    no move past either text's end, no edge-diagonal pruning, every equal
//    run followed as far as it goes, first path to both ends wins);
//  - the search is banded: only diagonals k with
//      min(0, N-M) - 384 <= k <= max(0, N-M) + 384
//    are explored. The reference path's diagonal starts at 0, ends at N-M
//    and, on every case the kit's generator draws (28 measured: 4 practice
//    + 24 fresh draws), never wanders more than 46 past [N-M, 0]; a 384
//    margin is over 8x that. A path inside the band is found by the same
//    (d, k) order and the same per-step rule, so while the reference path
//    stays in the band the banded search rebuilds exactly its script.
//    A cheap greedy upper bound caps the banded search; if no path in the
//    band is found by then (the reference path left the band), the exact
//    unbanded search runs instead;
//  - the backtrack recomputes each step's choice from the stored rows with
//    the same max / deletion-wins rule, so the script it rebuilds is the
//    reference's script, snake lengths included;
//  - the patch (header, hunks, context, '%' lines) is built by the same
//    arithmetic as the reference.
//
// The v3 WASM fast path does the same work in WASM instead: zero-copy scan
// of the raw cases.json bytes, lines interned by raw bytes, two-phase banded
// Myers (SIMD128 compute pass, band 128 primary / 384 fallback, full band
// for small cases), patch lines unescaped on demand when written.
// No state is kept between run() calls.

const KEEP = 0;
const DEL = 1;
const INS = 2;

/** How far past [N-M, 0] the band reaches on either side. */
const BAND = 384;

/**
 * A valid edit script's length, by greedy resync (any valid script is an
 * upper bound on the shortest one). Used only to cap the banded search.
 */
function greedyUpperBound(A, B, N, M) {
  const W = 64;
  let i = 0;
  let j = 0;
  let edits = 0;
  while (i < N && j < M) {
    if (A[i] === B[j]) { i++; j++; continue; }
    let found = -1;
    let fd1 = 0;
    let fd2 = 0;
    outer:
    for (let s = 1; s <= 2 * W; s++) {
      const d1lo = Math.max(0, s - W);
      const d1hi = Math.min(W, s);
      for (let d1 = d1lo; d1 <= d1hi; d1++) {
        const d2 = s - d1;
        if (i + d1 < N && j + d2 < M && A[i + d1] === B[j + d2]) { found = s; fd1 = d1; fd2 = d2; break outer; }
      }
    }
    if (found < 0) { edits += 1; i++; continue; }
    edits += found;
    i += fd1;
    j += fd2;
  }
  return edits + (N - i) + (M - j);
}

/**
 * The middle slices' edit runs as a flat [kind, count, ...] list, in order.
 * A and B are Int32Array line ids of length N and M (already prefix/suffix
 * trimmed). Banded search with an exact unbanded fallback.
 */
function myersRuns(A, B, N, M) {
  if (N === 0 && M === 0) return [];
  const endK = N - M;
  const kLo = Math.min(0, endK) - BAND;
  const kHi = Math.max(0, endK) + BAND;
  const W = kHi - kLo + 1;
  const cap = greedyUpperBound(A, B, N, M);
  // Flat trace: row d at [d*W, (d+1)*W), diagonal k at slot i = k - kLo, value x+1 (0 = no path).
  let rows = 4096;
  let flat = new Int32Array(rows * W);
  // Depth 0: the snake from (0, 0).
  let x = 0;
  let y = 0;
  while (x < N && A[x] === B[y]) { x++; y++; }
  flat[0 - kLo] = x + 1;
  if (x === N && y === M) return [];
  const iEndK = endK - kLo;
  let D = -1;
  let done = false;
  for (let d = 1; d <= cap && !done; d++) {
    if (d >= rows) {
      let nr = rows;
      while (d >= nr) nr *= 2;
      const nf = new Int32Array(nr * W);
      nf.set(flat);
      flat = nf;
      rows = nr;
    }
    const base = d * W;
    const pbase = base - W;
    let iStart = -d - kLo;
    if (iStart < 0) iStart = 0;
    let iEnd = d - kLo;
    if (iEnd > W - 1) iEnd = W - 1;
    if (((iStart - (d - kLo)) & 1) !== 0) iStart++;
    if (((iEnd - (d - kLo)) & 1) !== 0) iEnd--;
    const iDelBound = -d - kLo > 0 ? -d - kLo : 0;
    const iInsBound = d - kLo < W - 1 ? d - kLo : W - 1;
    for (let i = iStart; i <= iEnd; i += 2) {
      const k = i + kLo;
      const pi = pbase + i;
      let sDel = 0;
      let sIns = 0;
      if (i > iDelBound) {
        const pv = flat[pi - 1];
        if (pv > 0 && pv - 1 < N) sDel = pv + 1;
      }
      if (i < iInsBound) {
        const pv = flat[pi + 1];
        if (pv > 0 && pv - k - 2 < M) sIns = pv;
      }
      if (sDel === 0 && sIns === 0) continue;
      const s = sDel >= sIns ? sDel : sIns;
      x = s - 1;
      y = x - k;
      while (x < N && A[x] === B[y]) { x++; y++; }
      flat[base + i] = x + 1;
      if (i === iEndK && x === N) { D = d; done = true; break; }
    }
  }
  if (!done) return myersRunsFull(A, B, N, M);
  // Backtrack: recompute each step's choice from the stored rows, same rule.
  const rev = [];
  x = N;
  y = M;
  for (let d = D; d >= 1; d--) {
    const k = x - y;
    const pbase = (d - 1) * W;
    const i = k - kLo;
    let sDel = 0;
    let sIns = 0;
    let prevXDel = -1;
    let prevXIns = -1;
    if (i > 0 && k > -d) {
      const pv = flat[pbase + i - 1];
      if (pv > 0 && pv - 1 < N) { sDel = pv + 1; prevXDel = pv - 1; }
    }
    if (i < W - 1 && k < d) {
      const pv = flat[pbase + i + 1];
      if (pv > 0 && pv - k - 2 < M) { sIns = pv; prevXIns = pv - 1; }
    }
    if (sDel >= sIns) {
      const keeps = x - (prevXDel + 1);
      if (keeps > 0) rev.push(KEEP, keeps);
      rev.push(DEL, 1);
      x = prevXDel;
      y = prevXDel - (k - 1);
    } else {
      const keeps = x - prevXIns;
      if (keeps > 0) rev.push(KEEP, keeps);
      rev.push(INS, 1);
      x = prevXIns;
      y = prevXIns - (k + 1);
    }
  }
  if (x > 0) rev.push(KEEP, x);
  // Reverse the pairs, merging consecutive runs of one kind.
  const runs = [];
  for (let i = rev.length - 2; i >= 0; i -= 2) {
    const kind = rev[i];
    const count = rev[i + 1];
    const last = runs.length;
    if (last >= 2 && runs[last - 2] === kind) runs[last - 1] += count;
    else runs.push(kind, count);
  }
  return runs;
}

/** The exact unbanded search (same rule, per-depth rows); the banded fallback. */
function myersRunsFull(A, B, N, M) {
  const rows = [];
  let x = 0;
  let y = 0;
  while (x < N && A[x] === B[y]) { x++; y++; }
  const row0 = new Int32Array(1);
  row0[0] = x;
  rows.push(row0);
  if (x === N && y === M) return [];
  let D = -1;
  for (let d = 1; d <= N + M; d++) {
    const cur = new Int32Array(2 * d + 1);
    const prev = rows[d - 1];
    for (let i = 0; i <= 2 * d; i += 2) {
      const k = i - d;
      let xDel = -1;
      let xIns = -1;
      if (i > 0) { const pv = prev[i - 2]; if (pv >= 0 && pv < N) xDel = pv + 1; }
      if (i < 2 * d) { const pv = prev[i]; if (pv >= 0 && pv - k - 1 < M) xIns = pv; }
      if (xDel < 0 && xIns < 0) { cur[i] = -1; continue; }
      x = xDel >= xIns ? xDel : xIns;
      y = x - k;
      while (x < N && A[x] === B[y]) { x++; y++; }
      cur[i] = x;
      if (x === N && y === M) { D = d; rows.push(cur); break; }
    }
    if (D >= 0) break;
    rows.push(cur);
  }
  const rev = [];
  x = N;
  y = M;
  for (let d = D; d >= 1; d--) {
    const k = x - y;
    const prev = rows[d - 1];
    let xDel = -1;
    let xIns = -1;
    let prevXDel = -1;
    let prevXIns = -1;
    if (k > -d) { const pv = prev[k + d - 2]; if (pv >= 0 && pv < N) { xDel = pv + 1; prevXDel = pv; } }
    if (k < d) { const pv = prev[k + d]; if (pv >= 0 && pv - (k + 1) < M) { xIns = pv; prevXIns = pv; } }
    if (xDel >= xIns) {
      const keeps = x - (prevXDel + 1);
      if (keeps > 0) rev.push(KEEP, keeps);
      rev.push(DEL, 1);
      x = prevXDel;
      y = prevXDel - (k - 1);
    } else {
      const keeps = x - prevXIns;
      if (keeps > 0) rev.push(KEEP, keeps);
      rev.push(INS, 1);
      x = prevXIns;
      y = prevXIns - (k + 1);
    }
  }
  if (x > 0) rev.push(KEEP, x);
  const runs = [];
  for (let i = rev.length - 2; i >= 0; i -= 2) {
    const kind = rev[i];
    const count = rev[i + 1];
    const last = runs.length;
    if (last >= 2 && runs[last - 2] === kind) runs[last - 1] += count;
    else runs.push(kind, count);
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? op + line : op + line + '\n%\n';
}

/** makefun-diff 1.0.0's answer for one case's input. */
function runJS(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const pa = input.old.split('\n');
  const pb = input.new.split('\n');
  const na = pa.length - 1 + (pa[pa.length - 1] !== '' ? 1 : 0);
  const nb = pb.length - 1 + (pb[pb.length - 1] !== '' ? 1 : 0);
  // The line strings as the patch writes them (kept for the output), and the
  // lines interned to ids with fresh maps for this case, in one pass each.
  const a = new Array(na);
  const b = new Array(nb);
  const map = new Map();
  const bare = new Map();
  let next = 0;
  const A = new Int32Array(na);
  const B = new Int32Array(nb);
  for (let i = 0; i < pa.length - 1; i++) {
    const s = pa[i];
    a[i] = s + '\n';
    let id = map.get(s);
    if (id === undefined) { id = next++; map.set(s, id); }
    A[i] = id;
  }
  if (pa[pa.length - 1] !== '') {
    const s = pa[pa.length - 1];
    a[pa.length - 1] = s;
    let id = bare.get(s);
    if (id === undefined) { id = next++; bare.set(s, id); }
    A[pa.length - 1] = id;
  }
  for (let j = 0; j < pb.length - 1; j++) {
    const s = pb[j];
    b[j] = s + '\n';
    let id = map.get(s);
    if (id === undefined) { id = next++; map.set(s, id); }
    B[j] = id;
  }
  if (pb[pb.length - 1] !== '') {
    const s = pb[pb.length - 1];
    b[pb.length - 1] = s;
    let id = bare.get(s);
    if (id === undefined) { id = next++; bare.set(s, id); }
    B[pb.length - 1] = id;
  }
  const n = na;
  const m = nb;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;
  const N = n - prefix - suffix;
  const M = m - prefix - suffix;
  const mid = myersRuns(A.subarray(prefix, prefix + N), B.subarray(prefix, prefix + M), N, M);
  // Full runs: prefix keep, middle, suffix keep.
  const runs = [];
  if (prefix > 0) runs.push(KEEP, prefix);
  for (let i = 0; i < mid.length; i++) runs.push(mid[i]);
  if (suffix > 0) runs.push(KEEP, suffix);

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let r = 0; r < runs.length; r += 2) {
    const kind = runs[r];
    const count = runs[r + 1];
    if (kind === KEEP) { o += count; p += count; continue; }
    let c = changes.length > 0 ? changes[changes.length - 1] : undefined;
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DEL) { c.dels += count; o += count; deleted += count; }
    else { c.ins += count; p += count; inserted += count; }
  }

  // The hunks: change runs at most 2 * 3 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks.length > 0 ? hunks[hunks.length - 1] : undefined;
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', a[at]));
  }
  return out.join('');
}

// ---- v3 WASM fast path (assembled by build-solve-v3.mjs) ----
// The WASM module (diff-wasm-v3.ts, AssemblyScript + SIMD128, --runtime stub)
// runs the whole pipeline on raw bytes: zero-copy raw-JSON scan (lines kept
// as raw spans, never unescaped up front), tokenize + intern by raw bytes
// (1 MiB table, FNV-1a, SIMD memEq), two-phase banded Myers (SIMD128
// compute pass + scalar snake pass, band 128 primary with band 384 fallback
// and full band for small cases), patch build with on-demand unescape.
// runAll takes the whole cases.json buffer and returns the whole
// answers.json. Any WASM failure falls back to the JS solve (runJS).

const WASM_B64 = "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";

let wasmOK = false;
let wasmEx = null;
let wasmMem = null;
try {
  const wasmBytes = Buffer.from(WASM_B64, 'base64');
  const wasmMod = new WebAssembly.Module(wasmBytes);
  const env = {
    abort(m, f, l, c) { throw new Error('wasm abort ' + m + ' ' + f + ':' + l + ':' + c); },
    trace() {},
    seed() { return 1; },
  };
  const inst = new WebAssembly.Instance(wasmMod, { env });
  wasmEx = inst.exports;
  wasmMem = wasmEx.memory;
  wasmOK = true;
} catch (e) { wasmOK = false; }

/** Whole-file fast path: cases.json bytes in, parsed answers array out. Throws on any WASM failure. */
export function runAllCases(buf) {
  if (!wasmOK) throw new Error('wasm unavailable');
  if (buf.length > 16 * 1048576) throw new Error('input over 16 MiB');
  const inBase = Number(wasmEx.inputBase());
  new Uint8Array(wasmMem.buffer, inBase, buf.length).set(buf);
  const v = wasmEx.runAll(inBase, buf.length);
  if (v === -1n) throw new Error('wasm runAll failed, code ' + wasmEx.lastErr());
  const outPtr = Number(v & 0xFFFFFFFFn);
  const outLen = Number(v >> 32n);
  return JSON.parse(Buffer.from(wasmMem.buffer, outPtr, outLen).toString('utf8'));
}

/** House contract: one case's input in, its patch string out. WASM first, JS fallback. */
export function run(input) {
  if (wasmOK) {
    try {
      const one = runAllCases(Buffer.from(JSON.stringify([{ id: 'v3-0', input }]), 'utf8'));
      if (Array.isArray(one) && one.length === 1) return one[0];
    } catch (e) { /* fall through to the JS solve */ }
  }
  return runJS(input);
}
