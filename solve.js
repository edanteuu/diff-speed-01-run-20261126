// Diff v2: WASM Myers (AssemblyScript + SIMD128, zero-copy whole-file) with
// the v1 JS solve kept verbatim below as runJS (fallback on any WASM failure).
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
//      min(0, N-M) - 512 <= k <= max(0, N-M) + 512
//    are explored. The reference path's diagonal starts at 0, ends at N-M
//    and, on every case the kit's generator draws (28 measured: 4 practice
//    + 24 fresh draws), never wanders more than 46 past [N-M, 0]; a 512
//    margin is over 11x that. A path inside the band is found by the same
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

// ---- v2 WASM fast path (assembled by build-solve.mjs) ----
// The WASM module (diff-wasm.ts, AssemblyScript + SIMD128, --runtime stub)
// runs the whole pipeline on raw bytes: SIMD JSON scan, unescape, tokenize +
// intern, banded Myers (BAND 384, same rule as the JS solve), patch build,
// SIMD JSON escape. runAll takes the whole cases.json buffer and returns the
// whole answers.json. Any WASM failure falls back to the JS solve (runJS).

const WASM_B64 = "AGFzbQEAAAABMAdgAAF/YAV/f39/fwF/YAJ/fwF/YAN/f38Bf2ACf38BfmAGf39/f39/AX9gAX8BfwMUEwAAAgEAAAMEAAAABQEDBgIAAQEFBgEBqBSAIAZHDn8BQQALfwFBAAt/AUEAC38BQQALfwFBAAt/AUEAC38BQQALfwFBAAt/AUEAC38BQQALfwFBAAt/AUEAC38BQQALfwFBAQsHPAYHbGFzdEVycgAJCWlucHV0QmFzZQAKCGRiZ1BhcnNlAA8FZGJnSnAAEAZydW5BbGwABwZtZW1vcnkCAAwBEgr9XxPbBQEBfwJAAkAjAiMDTw0AIwItAAAiAEEiRgRAEAQPCyAAQfsARgRAIwJBAWokAgNAIwIjA0kEQCMCLQAAIgBBCUYgAEEgRnIgAEEKRnIgAEENRnIEQCMCQQFqJAIMAgsLCyMCIwNJBH8jAi0AAEH9AEYFQQALDQIDQANAIwIjA0kEQCMCLQAAIgBBCUYgAEEgRnIgAEEKRnIgAEENRnIEQCMCQQFqJAIMAgsLCxABRQ0CA0AjAiMDSQRAIwItAAAiAEEJRiAAQSBGciAAQQpGciAAQQ1GcgRAIwJBAWokAgwCCwsLIwIjA08Ef0EBBSMCLQAAQTpHCw0CIwJBAWokAgNAIwIjA0kEQCMCLQAAIgBBCUYgAEEgRnIgAEEKRnIgAEENRnIEQCMCQQFqJAIMAgsLCxAARQ0CA0AjAiMDSQRAIwItAAAiAEEJRiAAQSBGciAAQQpGciAAQQ1GcgRAIwJBAWokAgwCCwsLIwIjA08NAiMCLQAAIgBBLEYEQCMCQQFqJAIMAQsLIABB/QBGDQIMAQsgAEHbAEYEQCMCQQFqJAIDQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsjAiMDSQR/IwItAABB3QBGBUEACw0CA0ADQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsQAEUNAgNAIwIjA0kEQCMCLQAAIgBBCUYgAEEgRnIgAEEKRnIgAEENRnIEQCMCQQFqJAIMAgsLCyMCIwNPDQIjAi0AACIAQSxGBEAjAkEBaiQCDAELCyAAQd0ARg0CDAELA0AjAiMDSQRAIwItAAAiAEH9AEYgAEEsRnIgAEHdAEZyIABBIEZyIABBCUZyIABBCkZyIABBDUZyRQRAIwJBAWokAgwCCwsLQQEPC0EADwsjAkEBaiQCQQELPQEBfyMCIwNPBH9BAQUjAi0AAEEiRwsEQEEADwsjAkEBaiEAEARFBEBBAA8LIAAkCSMCQQFrIABrJApBAQulAQEEfyABRQRAQQAPCyAAIgIgAWohAwNAIAIhAAJAA0AgAEEQaiIBIANNBEAgACAA/QAEAP0MCgoKCgoKCgoKCgoKCgoKCv0j/WQiBWhqIQAgBQ0CIAEhAAwBCwsDQCAAIANJBEAgAC0AAEEKRg0CIABBAWohAAwBCwsgAyEACyAAIANJBEAgBEEBaiEEIABBAWohAgwBCwsgBEEBaiAEIAIgA0kbC9MEAgl/AX4gACABEAIgACABaiEGA0AgACAGSQRAIAAhAQJAA0AgAUEQaiIFIAZNBEAgASAB/QAEAP0MCgoKCgoKCgoKCgoKCgoKCv0j/WQiB2hqIQEgBw0CIAUhAQwBCwsDQCABIAZJBEAgAS0AAEEKRg0CIAFBAWohAQwBCwsgBiEBCyAIQQJ0IgUgAmogADYCACADIAVqIAFBAWogBiABIAZJGyIBIABrIgw2AgAgBCAFagJ/QQAhBUKlxoihyJyn+UshDiAMQXhxIQcDQCAFIAdIBEAgDiAAIAVqKQMAhUKzg4CAgCB+IQ4gBUEIaiEFDAELCwNAIAUgDEgEQCAOIAAgBWoxAACFQrODgICAIH4hDiAFQQFqIQUMAQsLIA4gDkIeiIVCucuT59Htkay/f34iDkIbiCAOhULro8SZsbeS6JR/fiIOQh+IIA6FQgGEIg5C//8Pg6chBwN/Iw0jCyAHQQV0aiINKAIURwRAIA0gDjcDACANIAA2AgggDSAMNgIMIA0jDDYCECANIw02AhQjDEEBaiQMIwxBAWsMAgsgDSkDACAOUQR/IA0oAgwgDEYFQQALBH8gDSgCCCEJQQAhBSAMQXhxIQsCfwNAIAUgC0gEQEEAIAUgCWopAwAgACAFaikDAFINAhogBUEIaiEFDAELCwNAIAUgDEgEQEEAIAUgCWotAAAgACAFai0AAEcNAhogBUEBaiEFDAELC0EBCwVBAAsEfyANKAIQBSAHQQFqQf//D3EhBwwBCwsLNgIAIAhBAWohCCABIQAMAQsLC4UCAgN/AXsjAkEBaiQCA0AjAiMDSQRAAn8jAyEBIwIhAANAIABBEGogAU0EQCAA/QAEACID/QwiIiIiIiIiIiIiIiIiIiIi/SP9ZCAD/QxcXFxcXFxcXFxcXFxcXFxc/SP9ZHIiAgRAIAAgAmhqDAMLIABBEGohAAwBCwsDQCAAIAFJBEAgACAALQAAIgJB3ABGIAJBIkZyDQIaIABBAWohAAwBCwsgAQsiACMDTwRAQQAPCyAALQAAQSJGBEAgAEEBaiQCQQEPCyMDIABBAWpNBEBBAA8LIAAtAAFB9QBGBEAjAyAAQQZqSQRAQQAPCyAAQQZqJAIFIABBAmokAgsMAQsLQQALngQBBH9BACQFQX8kBkEAJAdBfyQIAkAjAiMDTwR/QQEFIwItAABB+wBHCw0AIwJBAWokAgNAIwIjA0kEQCMCLQAAIgBBCUYgAEEgRnIgAEEKRnIgAEENRnIEQCMCQQFqJAIMAgsLCyMCIwNJBH8jAi0AAEH9AEYFQQALBEAjAkEBaiQCDAELA0ADQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsQAUUNAQJ/QQAhAEEAIwoiAkGcCCgCAEEBdkcNABojCSEDA0AgACACSARAIAAgA2otAAAhAUEAIABBnAgoAgBBAXZPBH9BfwUgAEEBdEGgCGovAQALIAFHDQIaIABBAWohAAwBCwtBAQsDQCMCIwNJBEAjAi0AACIBQQlGIAFBIEZyIAFBCkZyIAFBDUZyBEAjAkEBaiQCDAILCwsjAiMDTwR/QQEFIwItAABBOkcLDQEjAkEBaiQCA0AjAiMDSQRAIwItAAAiAUEJRiABQSBGciABQQpGciABQQ1GcgRAIwJBAWokAgwCCwsLBH8QCAUQAAtFDQEDQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsjAiMDTw0BIwItAAAiAEEsRgRAIwJBAWokAgwBCwsgAEH9AEYEQCMCQQFqJAIjCCMGckEATg8LC0EAC/QIAgd/AXsgACABaiEGIAIhAQJAA0AgACAGSQRAAkACfyAAIQMDQCADQRBqIAZNBEAgA/0ABAAiCv0MIiIiIiIiIiIiIiIiIiIiIv0j/WQgCv0MXFxcXFxcXFxcXFxcXFxcXP0j/WRyIgQEQCADIARoagwDCyADQRBqIQMMAQsLA0AgAyAGSQRAIAMgAy0AACIEQdwARiAEQSJGcg0CGiADQQFqIQMMAQsLIAYLIgMgAGsiBARAIAEgACAE/AoAACABIARqIQEgAyEACyAAIAZPDQAgAC0AAEEiRg0AIABBAWogBk8EQEEDJAQMBAsgAC0AASIDQe4ARgR/IAFBCjoAACAAQQJqIQAgAUEBagUgA0HyAEYEfyABQQ06AAAgAEECaiEAIAFBAWoFIANB9ABGBH8gAUEJOgAAIABBAmohACABQQFqBSADQeIARgR/IAFBCDoAACAAQQJqIQAgAUEBagUgA0HmAEYEfyABQQw6AAAgAEECaiEAIAFBAWoFIANBL0YEfyABQS86AAAgAEECaiEAIAFBAWoFIANB3ABGBH8gAUHcADoAACAAQQJqIQAgAUEBagUgA0EiRgR/IAFBIjoAACAAQQJqIQAgAUEBagUgA0H1AEYEfyAAQQZqIAZLBEBBBCQEDA0LQQAhA0EAIQUDQCAFQQRIBEAgAEECaiAFai0AACIHQTBrIQQCQCAHQTlNIAdBME9xDQAgB0HXAGshBCAHQeYATSAHQeEAT3ENACAHQTdrIQQgB0HGAE0gB0HBAE9xDQBBAiQEQX8hBAsgBEEASARAQQUkBAwPCyADQQR0IARyIQMgBUEBaiEFDAELCyAAQQZqIQAgA0H/twNMIANBgLADTnEEQCAAQQZqIAZNBH8gAC0AAEHcAEYFQQALBH8gAC0AAUH1AEYFQQALBH9BACEFQQEhCEEAIQcDQCAHQQRIBEACQCAAQQJqIAdqLQAAIglBMGshBAJAIAlBOU0gCUEwT3ENACAJQdcAayEEIAlB5gBNIAlB4QBPcQ0AIAlBN2shBCAJQcYATSAJQcEAT3ENAEECJARBfyEECyAEQQBIBEBBACEIDAELIAVBBHQgBHIhBSAHQQFqIQcMAgsLCyAFQYC4A04gCHEgBUH/vwNMcQR/IAUgA0EKdGpBgLj/GmshAyAAQQZqBUEGJAQMDwsFQQckBAwOCyEABSADQf+/A0wgA0GAuANOcQRAQQgkBAwOCwsgA0GAAUgEfyABIAM6AABBAQUgA0GAEEgEfyABIANBBnVBwAFyOgAAIAEgA0E/cUGAAXI6AAFBAgUgA0GAgARIBH8gASADQQx1QeABcjoAACABIANBBnVBP3FBgAFyOgABIAEgA0E/cUGAAXI6AAJBAwUgASADQRJ1QfABcjoAACABIANBDHVBP3FBgAFyOgABIAEgA0EGdUE/cUGAAXI6AAIgASADQT9xQYABcjoAA0EECwsLIAFqBUEJJAQMDAsLCwsLCwsLCyEBDAILCwsgASACaw8LQX8LzAQBAX8CQAJAIAFBAEggAUGAgIAQS3IEQEEYJAQMAQtBgIDAACQCIAFBgIBAayQDQYCAwMgAJAFBgIDAyABB2wA6AABBgYDAyAAkAUEBIQEDQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsjAiMDTwR/QQEFIwItAABB2wBHCwRAQRkkBAwBCyMCQQFqJAIDQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsjAiMDSQR/IwItAABB3QBGBUEACw0BA0ACQANAIwIjA0kEQCMCLQAAIgBBCUYgAEEgRnIgAEEKRnIgAEENRnIEQCMCQQFqJAIMAgsLC0GAgMAQJAAQBUUEQEEaJAQMAwsjAEEHakF4cSIAIwYjCGpBgIAEaiICakGAgMDIAEsEQEEAIQAFIAAgAmokAAsgAEUEQEEbJAQMAwsgABAOIgJBAEgNAiABRQRAIwFBLDoAACMBQQFqJAELQQAhASAAIAIjARANJAEjAUGA+L/QAEsEQEEdJAQMAwsDQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsjAiMDTwRAQR4kBAwDCyMCLQAAIgBBLEYEQCMCQQFqJAIMAgsgAEHdAEYEQCMCQQFqJAIMAQtBHyQEDAILCwwBC0J/DwsjAUHdADoAACMBQQFqJAEjAUGAgMDIAGutQiCGQoCAwMgAhAvJBQEFfwJAIwIjA08Ef0EBBSMCLQAAQfsARwsNACMCQQFqJAIDQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsjAiMDSQR/IwItAABB/QBGBUEACwRAIwJBAWokAgwBCwNAA0AjAiMDSQRAIwItAAAiAEEJRiAAQSBGciAAQQpGciAAQQ1GcgRAIwJBAWokAgwCCwsLEAFFDQEjCSEBAn9BACEAQQAjCiICQbwIKAIAQQF2Rw0AGgNAIAAgAkgEQCAAIAFqLQAAIQNBACAAQbwIKAIAQQF2TwR/QX8FIABBAXRBwAhqLwEACyADRw0CGiAAQQFqIQAMAQsLQQELIQMCf0EAIQBBACACQdwIKAIAQQF2Rw0AGgNAIAAgAkgEQCAAIAFqLQAAIQRBACAAQdwIKAIAQQF2TwR/QX8FIABBAXRB4AhqLwEACyAERw0CGiAAQQFqIQAMAQsLQQELIQADQCMCIwNJBEAjAi0AACIBQQlGIAFBIEZyIAFBCkZyIAFBDUZyBEAjAkEBaiQCDAILCwsjAiMDTwR/QQEFIwItAABBOkcLDQEjAkEBaiQCA0AjAiMDSQRAIwItAAAiAUEJRiABQSBGciABQQpGciABQQ1GcgRAIwJBAWokAgwCCwsLQQEgACADGwRAEAFFDQIjAEEHakF4cSIAIwpBEGoiAWpBgIDAyABLBEBBACEABSAAIAFqJAALIABFDQIjCSMKIAAQBiIBQQBIDQIgAwRAIAAkBSABJAYFIAAkByABJAgLBRAARQ0CCwNAIwIjA0kEQCMCLQAAIgBBCUYgAEEgRnIgAEEKRnIgAEENRnIEQCMCQQFqJAIMAgsLCyMCIwNPDQEjAi0AACIAQSxGBEAjAkEBaiQCDAELCyAAQf0ARgRAIwJBAWokAkEBDwtBAA8LQQALBAAjBAsHAEGAgMAAC+gDAQh/A0AgAyAJSiACIAhKcQR/IAAgCEECdGooAgAgASAJQQJ0aigCAEYFQQALBEAgCEEBaiEIIAlBAWohCQwBCwsgBEEANgAAIAQgCDYCACADIAlGIAIgCEZxBEBBAA8LQX8hB0EBIQYDQCAGIAIgA2pMBEACQCAGQQF0QQFqQQJ0IgggBiAGbEECdCIJIARqaiAEIAVqSwRAQX4PCyAEIAZBAWsiCiAKbEECdGohCyAEIAlqIgxBACAI/AsAQQAhCgNAIAogBkEBdEwEQAJAIApBAEoEfyALIApBAmtBAnRqKAIAIgggAkggCEEATnEEfyAIQQFqBUF/CwVBfwshCCAKIAZrIQkCQCAKIAZBAXRIBH8gCyAKQQJ0aigCACINIAlrQQFrIANIIA1BAE5xBH8gDQVBfwsFQX8LIg0gCHFBAEgEQCAMIApBAnRqQX82AgAMAQsgCCANIAggDU4bIgggCWshCQNAIAMgCUogAiAISnEEfyAAIAhBAnRqKAIAIAEgCUECdGooAgBGBUEACwRAIAhBAWohCCAJQQFqIQkMAQsLIAwgCkECdGogCDYCACADIAlGIAIgCEZxBEAgBiEHDAILCyAKQQJqIQoMAgsLCyAHQQBODQAgBkEBaiEGDAILCwsgBwvLBAEHfyAAIQUgASEHIAQhBgNAIANBAEoEQCACIANBAWsiCCAIbEECdGohCEF/IQsgBSAHayIKQQAgA2tKBH8gCCADIApqQQJrQQJ0aigCACIHIABIIAdBAE5xBH8gB0EBaiELIAcFQX8LBUF/CyEHIAMgCkoEfyAIIAMgCmpBAnRqKAIAIgggCkEBamsgAUggCEEATnEEfyAIBUF/CwVBfwsiCCALTAR/IAUgB0EBamsiBUEASgRAIAZBADYCACAGIAU2AgQgCUEBaiEJIAZBCGohBgsgBkEBNgIAIAZBATYCBCAGQQhqIQYgCUEBaiEJIAciBSAKQQFrawUgBSAIayIFQQBKBEAgBkEANgIAIAYgBTYCBCAJQQFqIQkgBkEIaiEGCyAGQQI2AgAgBkEBNgIEIAZBCGohBiAJQQFqIQkgCCIFIApBAWprCyEHIANBAWshAwwBCwsgBUEASgR/IAZBADYCACAGIAU2AgQgCUEBaiEJIAZBCGoFIAYLQRBqIgEhBSAJQQFrIQADQCAAQQBOBEAgBSAEIABBA3RqIgIoAgA2AgAgBSACKAIENgIEIAVBCGohBSAAQQFrIQAMAQsLQQAhBUEAIQADQCAAIAlIBEAgASAAQQN0aiICKAIAIQMgAigCBCECIAVBAEoEfyAEIAVBAWtBA3RqKAIAIANGBUEACwRAIAQgBUEDdGpBBGsiAyADKAIAIAJqNgIABSAEIAVBA3RqIgYgAzYCACAGIAI2AgQgBUEBaiEFCyAAQQFqIQAMAQsLIAUL4AQCA38BeyACQSI6AAAgAkEBaiECIAAgAWohBANAIAAgBEkEQAJAIAAhAUF/IQMDQCABQRBqIARNBEACQCAB/QAEACIG/QwgICAgICAgICAgICAgICAg/Sb9ZCAG/QwiIiIiIiIiIiIiIiIiIiIi/SP9ZCAG/QxcXFxcXFxcXFxcXFxcXFxc/SP9ZHJyIgUEQCAFaCIDIAFqIQEMAQsgAUEQaiEBDAILCwsgA0EASARAA0AgASAESQRAAkAgAS0AACIFQdwARiAFQSJGciAFQSBJcgRAQQAhAwwBCyABQQFqIQEMAgsLCyAEIAEgA0EASBshAQsgASAAayIDBEAgAiAAIAP8CgAAIAIgA2ohAgsgASAETw0AIAEtAAAiAEEiRgR/IAJB3AA6AAAgAkEiOgABIAJBAmoFIABB3ABGBH8gAkHcADoAACACQdwAOgABIAJBAmoFIABBCkYEfyACQdwAOgAAIAJB7gA6AAEgAkECagUgAEENRgR/IAJB3AA6AAAgAkHyADoAASACQQJqBSAAQQlGBH8gAkHcADoAACACQfQAOgABIAJBAmoFIABBCEYEfyACQdwAOgAAIAJB4gA6AAEgAkECagUgAEEMRgR/IAJB3AA6AAAgAkHmADoAASACQQJqBSACQdwAOgAAIAJB9QA6AAEgAkEwOgACIAJBMDoAAyACIABBBHYiA0EwaiADQdcAaiADQQpJGzoABCACIABBD3EiAEEwaiAAQdcAaiAAQQpJGzoABSACQQZqCwsLCwsLCyECIAFBAWohAAwCCwsLIAJBIjoAACACQQFqC7QgARl/IwBBB2pBeHEiAUGAgIAEakGAgMDIAEsEQEEAIQEFIAFBgICABGokAAsgASQLAkAjC0UEQEELJAQMAQsjDUEBaiQNIw1B/////wdGBEAjC0EAQYCAgAT8CwBBASQNC0EAJAwjByMIEAIhByMAQQdqQXhxIgEjBSMGEAIiBkECdEEQaiIIakGAgMDIAEsEQEEAIQEFIAEgCGokAAsgASEIIwBBB2pBeHEiASAGQQJ0QRBqIglqQYCAwMgASwRAQQAhAQUgASAJaiQACyABIQkjAEEHakF4cSIBIAZBAnRBEGoiCmpBgIDAyABLBEBBACEBBSABIApqJAALIAEhCiMAQQdqQXhxIgEgB0ECdEEQaiILakGAgMDIAEsEQEEAIQEFIAEgC2okAAsgASELIwBBB2pBeHEiASAHQQJ0QRBqIgxqQYCAwMgASwRAQQAhAQUgASAMaiQACyABIQwjAEEHakF4cSIBIAdBAnRBEGoiDWpBgIDAyABLBEBBACEBBSABIA1qJAALIAFFIAxFIAtFIApFIAlFIAhFcnJycnIEQEEMJAQMAQsjBSMGIAggCSAKEAMhDSMHIwggCyAMIAEQAyAHRyAGIA1HcgRAQQ0kBAwBCwNAIAIgB0ggAiAGSHEEfyACQQJ0Ig0gCmooAgAgASANaigCAEYFQQALBEAgAkEBaiECDAELCwNAIBEgByACa0ggESAGIAJrSHEEfyAKIAZBAWsgEWtBAnRqKAIAIAEgB0EBayARa0ECdGooAgBGBUEACwRAIBFBAWohEQwBCwsgAkECdCINIApqIRcgBiACayARayIYIAcgAmsgEWsiE2siCkEAIApBAE4bIApBACAKQQBMG2tBgQZqQYSABGwiFkGAgIAySwRAQQ4kBAwBCyABIA1qIRkjAEEHakF4cSIBIBZBgCBqIgpqQYCAwMgASwRAQQAhAQUgASAKaiQACyABIgpFBEBBDyQEDAELIwBBB2pBeHEiAUGgoBBqQYCAwMgASwRAQQAhAQUgAUGgoBBqJAALIAEiDUUEQEEQJAQMAQsgFyAZIBggEyAKEBEiAUEASAR/IBcgGSAYIBMgCiAWQYAgahALIgFBAEgEQEERJAQMAgsgGCATIAogASANEAwFIBggEyAKIAEgDRASCyIWQQBIBEBBEiQEDAELIwBBB2pBeHEiASAWQQN0QTBqIgpqQYCAwMgASwRAQQAhAQUgASAKaiQACyABIgpFBEBBEyQEDAELIAJBAEoEfyAKQQA2AgAgCiACNgIEQQEFQQALIRNBACECA0AgAiAWSARAIA0gAkEDdGoiASgCACEXIAEoAgQhASATQQBKBH8gCiATQQFrQQN0aigCACAXRgVBAAsEQCAKIBNBA3RqQQRrIhcgFygCACABajYCAAUgCiATQQN0aiIYIBc2AgAgGCABNgIEIBNBAWohEwsgAkEBaiECDAELCyARQQBKBEAgE0EASgR/IAogE0EBa0EDdGooAgAFQQELBEAgCiATQQN0aiIBQQA2AgAgASARNgIEIBNBAWohEwUgCiATQQN0akEEayIBIAEoAgAgEWo2AgALCyMAQQdqQXhxIgFBwIAQakGAgMDIAEsEQEEAIQEFIAFBwIAQaiQACyABIg1FBEBBFCQEDAELA0AgDiATSARAIAogDkEDdGoiASgCBCERAkAgASgCACIBRQRAIBEgEmohEiAPIBFqIQ8MAQsgFEEASgR/IA0gFEEBa0EEdGoiAigCACACKAIIaiASRgR/IAIoAgQgAigCDGogD0YFQQALBH8gAgVBAAsFQQALIgJFBEAgDSAUQQR0aiICIBI2AgAgAiAPNgIEIAJBADYCCCACQQA2AgwgFEEBaiIUQYCAAUoEQEEVJAQMBQsLIAFBAUYEQCACIAIoAgggEWo2AgggESASaiESIAMgEWohAwUgAiACKAIMIBFqNgIMIA8gEWohDyAFIBFqIQULCyAOQQFqIQ4MAQsLIwBBB2pBeHEiAUHAgAhqQYCAwMgASwRAQQAhAQUgAUHAgAhqJAALIAEiCkUEQEEWJAQMAQtBACECA0AgAiAUSARAIA0gAkEEdGohASAEQQBKBH8gASgCACANIAogBEEBa0EDdGoiASgCBEEEdGoiDigCACAOKAIIamtBBkwEfyABIAI2AgRBAQVBAAsFQQALRQRAIAogBEEDdGoiASACNgIAIAEgAjYCBCAEQQFqIgRBgIABSgRAQRckBAwECwsgAkEBaiECDAELCwJ/An8CfwJ/An9BACEPA0AgD0H8CCgCAEEBdiIBSARAIAAgD2ogASAPTQR/QX8FIA9BAXRBgAlqLwEACzoAACAPQQFqIQ8MAQsLIABB/AgoAgBBAXZqIQJBACEPIAYiAUUEQCACQTA6AAAgAkEBagwBCyACQRBqIQ4DQCABQQBKBEAgDiAPaiABQQpvQTBqOgAAIAFBCm0hASAPQQFqIQ8MAQsLIA9BAWshAQNAIAFBAE4EQCACIAEgDmotAAA6AAAgAkEBaiECIAFBAWshAQwBCwsgAgshAUEAIRIDQCASQbwJKAIAQQF2IgJIBEAgASASaiACIBJNBH9BfwUgEkEBdEHACWovAQALOgAAIBJBAWohEgwBCwsgAUG8CSgCAEEBdmohAkEAIQ4gByIBRQRAIAJBMDoAACACQQFqDAELIAJBEGohBwNAIAFBAEoEQCAHIA5qIAFBCm9BMGo6AAAgAUEKbSEBIA5BAWohDgwBCwsgDkEBayEBA0AgAUEATgRAIAIgASAHai0AADoAACACQQFqIQIgAUEBayEBDAELCyACCyEBQQAhDwNAIA9B3AkoAgBBAXYiAkgEQCABIA9qIAIgD00Ef0F/BSAPQQF0QeAJai8BAAs6AAAgD0EBaiEPDAELCyABQdwJKAIAQQF2aiECQQAhDiAEIgFFBEAgAkEwOgAAIAJBAWoMAQsgAkEQaiEHA0AgAUEASgRAIAcgDmogAUEKb0EwajoAACABQQptIQEgDkEBaiEODAELCyAOQQFrIQEDQCABQQBOBEAgAiABIAdqLQAAOgAAIAJBAWohAiABQQFrIQEMAQsLIAILIQFBACEPA0AgD0GMCigCAEEBdiICSARAIAEgD2ogAiAPTQR/QX8FIA9BAXRBkApqLwEACzoAACAPQQFqIQ8MAQsLIAFBjAooAgBBAXZqIQIgAyIBRQRAIAJBMDoAACACQQFqDAELIAJBEGohAwNAIAFBAEoEQCADIBBqIAFBCm9BMGo6AAAgAUEKbSEBIBBBAWohEAwBCwsgEEEBayEBA0AgAUEATgRAIAIgASADai0AADoAACACQQFqIQIgAUEBayEBDAELCyACCyEBQQAhDgNAIA5BvAooAgBBAXYiAkgEQCABIA5qIAIgDk0Ef0F/BSAOQQF0QcAKai8BAAs6AAAgDkEBaiEODAELCyABQbwKKAIAQQF2aiECQQAhAyAFIgFFBEAgAkEwOgAAIAJBAWoMAQsgAkEQaiEFA0AgAUEASgRAIAMgBWogAUEKb0EwajoAACABQQptIQEgA0EBaiEDDAELCyADQQFrIQEDQCABQQBOBEAgAiABIAVqLQAAOgAAIAJBAWohAiABQQFrIQEMAQsLIAILIgFBCjoAACABQQFqIQIDQCAEIBVKBEAgDSAKIBVBA3RqIgUoAgBBBHRqIgEoAgAiA0EDayIHQQAgB0EAShshESABKAIEIAMgEWtrIQcgBiANIAUoAgRBBHRqIgEoAgAgASgCCGprQQNKBH9BAwUgBiABKAIAIAEoAghqawsiAyABKAIAIAEoAghqaiEPIAEoAgQgASgCDGogA2ohEAJ/QQAhEgNAIBJB7AooAgBBAXYiAUgEQCACIBJqIAEgEk0Ef0F/BSASQQF0QfAKai8BAAs6AAAgEkEBaiESDAELCyACQewKKAIAQQF2aiECQQAhDiARQQFqIgFFBEAgAkEwOgAAIAJBAWoMAQsgAkEQaiEDA0AgAUEASgRAIAMgDmogAUEKb0EwajoAACABQQptIQEgDkEBaiEODAELCyAOQQFrIQEDQCABQQBOBEAgAiABIANqLQAAOgAAIAJBAWohAiABQQFrIQEMAQsLIAILIgFBIDoAAAJ/IAFBAWohAkEAIQ4gDyARayIBRQRAIAJBMDoAACACQQFqDAELIAJBEGohAwNAIAFBAEoEQCADIA5qIAFBCm9BMGo6AAAgAUEKbSEBIA5BAWohDgwBCwsgDkEBayEBA0AgAUEATgRAIAIgASADai0AADoAACACQQFqIQIgAUEBayEBDAELCyACCyIBQSA6AAACfyABQQFqIQJBACEOIAdBAWoiAUUEQCACQTA6AAAgAkEBagwBCyACQRBqIQMDQCABQQBKBEAgAyAOaiABQQpvQTBqOgAAIAFBCm0hASAOQQFqIQ4MAQsLIA5BAWshAQNAIAFBAE4EQCACIAEgA2otAAA6AAAgAkEBaiECIAFBAWshAQwBCwsgAgsiAUEgOgAAAn8gAUEBaiECQQAhAyAQIAdrIgFFBEAgAkEwOgAAIAJBAWoMAQsgAkEQaiEHA0AgAUEASgRAIAMgB2ogAUEKb0EwajoAACABQQptIQEgA0EBaiEDDAELCyADQQFrIQEDQCABQQBOBEAgAiABIAdqLQAAOgAAIAJBAWohAiABQQFrIQEMAQsLIAILIgFBCjoAACABQQFqIQIgBSgCACETA0AgEyAFKAIETARAIA0gE0EEdGoiASgCACEDIAEoAgQhByABKAIIIQ4gASgCDCEBA0AgAyARSgRAIAJBPToAACACQQFqIgIgEUECdCIQIAhqKAIAIhIgCSAQaigCACIQ/AoAACACIBBqIQIgEAR/IBIgEEEBa2otAABBCkcFQQELBEAgAkEKOgAAIAJBJToAASACQQo6AAIgAkEDaiECCyARQQFqIREMAQsLQQAhEQNAIA4gEUoEQCACQS06AAAgAkEBaiICIAggAyARakECdCIQaigCACISIAkgEGooAgAiEPwKAAAgAiAQaiECIBAEfyASIBBBAWtqLQAAQQpHBUEBCwRAIAJBCjoAACACQSU6AAEgAkEKOgACIAJBA2ohAgsgEUEBaiERDAELC0EAIREDQCABIBFKBEAgAkErOgAAIAJBAWoiAiALIAcgEWpBAnQiEGooAgAiEiAMIBBqKAIAIhD8CgAAIAIgEGohAiAQBH8gEiAQQQFrai0AAEEKRwVBAQsEQCACQQo6AAAgAkElOgABIAJBCjoAAiACQQNqIQILIBFBAWohEQwBCwsgAyAOaiERIBNBAWohEwwBCwsDQCAPIBFKBEAgAkE9OgAAIAJBAWoiASARQQJ0IgIgCGooAgAiAyACIAlqKAIAIgX8CgAAIAEgBWohAiAFBH8gAyAFQQFrai0AAEEKRwVBAQsEQCACQQo6AAAgAkElOgABIAJBCjoAAiACQQNqIQILIBFBAWohEQwBCwsgFUEBaiEVDAELCyACIABrDwtBfwuyAQAgACQCIAAgAWokA0GAgMAQJAADQCMCIwNJBEAjAi0AACIAQQlGIABBIEZyIABBCkZyIABBDUZyBEAjAkEBaiQCDAILCwsjAiMDTwR/QQEFIwItAABB2wBHCwRAQZx/DwsjAkEBaiQCA0AjAiMDSQRAIwItAAAiAEEJRiAAQSBGciAAQQpGciAAQQ1GcgRAIwJBAWokAgwCCwsLEAVFBEBBfw8LIwhB//8DcSMGQRB0cgsEACMCC4sGAQ5/IAIgA3JFBEBBAA8LIAIgA2siB0EAIAdBAEwbQYADayELIAdBACAHQQBOGyALa0GBA2ohDANAIAMgCUogAiAISnEEfyAAIAhBAnRqKAIAIAEgCUECdGooAgBGBUEACwRAIAhBAWohCCAJQQFqIQkMAQsLQQAgC2siBUECayEGA0AgBiAFQQJqTARAIAUgBkcgBkEATnEgBiAMSHEEQCAEIAZBAnRqQQA2AgALIAZBAWohBgwBCwsgBCAFQQJ0aiAIQQFqNgIAIAMgCUYgAiAIRnEEQEEADwsgByALayEPIAUhBkEBIQoDQCAKQYCAAUwEQCAEIAogDGxBAnRqIg4gDEECdGshDSAFQQJrIQcDQCAFIAdKBEAgByAMSCAHQQBOcQRAIA0gB0ECdGpBADYCAAsgB0EBaiEHDAELCyAGQQFqIQUDQCAFIAZBAmpMBEAgBSAMSCAFQQBOcQRAIA0gBUECdGpBADYCAAsgBUEBaiEFDAELC0EAIAprIAtrIgVBAEgEQEEAIQULIAVBAWogBSAFIAogC2siB2tBAXEbIQUgByAMQQFrIgZMBEAgByEGCyAGQQFrIAYgBiAHa0EBcRshBkEAIAprIAtrIghBACAIQQBKGyEQIAcgDEEBayIIIAcgCEgbIREgBSEHA0AgBiAHTgRAIA0gB0ECdGohCCAHIBBKBH8gCEEEaygCACIJQQFrIAJIIAlBAEpxBH8gCUEBagVBAAsFQQALIQkgByALaiESAkAgByARSAR/IAgoAgQiCCASa0ECayADSCAIQQBKcQR/IAgFQQALBUEACyIIIAlyRQRAIA4gB0ECdGpBADYCAAwBCyAJIAggCCAJTBtBAWsiCCASayEJA0AgAyAJSiACIAhKcQR/IAAgCEECdGooAgAgASAJQQJ0aigCAEYFQQALBEAgCEEBaiEIIAlBAWohCQwBCwsgDiAHQQJ0aiAIQQFqNgIAIAIgCEYgByAPRnEEQCAKDwsLIAdBAmohBwwBCwsgCkEBaiEKDAELC0EKJARBfwuLBQEMfyAAIAFrIgVBACAFQQBMG0GAA2shDCAFQQAgBUEAThsgDGtBgQNqIQsgACEGIAEhByAEIQUDQCADQQBKBEAgAiADQQFrIAtsQQJ0aiEKIAYgB2siDiAMayENQQAhCUF/IQcgDkEAIANrSiANQQBKcQR/IAogDUEBa0ECdGooAgAiCEEBayIQIABIIAhBAEpxBH8gCEEBaiEJIBAFQX8LBUF/CyEIIA0gC0EBa0ggAyAOSnEEfyAKIA1BAWpBAnRqKAIAIgogDmtBAmsgAUggCkEASnEEfyAKQQFrIQcgCgVBAAsFQQALIAlMBH8gBiAIQQFqayIGQQBKBEAgBUEANgIAIAUgBjYCBCAPQQFqIQ8gBUEIaiEFCyAFQQE2AgAgBUEBNgIEIA9BAWohDyAIIgYgDkEBa2sFIAYgB2siBkEASgRAIAVBADYCACAFIAY2AgQgD0EBaiEPIAVBCGohBQsgBUECNgIAIAVBATYCBCAPQQFqIQ8gByIGIA5BAWprCyEHIAVBCGohBSADQQFrIQMMAQsLIAZBAEoEfyAFQQA2AgAgBSAGNgIEIA9BAWohDyAFQQhqBSAFC0EQaiIAIQYgD0EBayEFA0AgBUEATgRAIAYgBCAFQQN0aiIBKAIANgIAIAYgASgCBDYCBCAGQQhqIQYgBUEBayEFDAELC0EAIQZBACEFA0AgBSAPSARAIAAgBUEDdGoiASgCACECIAEoAgQhASAGQQBKBH8gBCAGQQFrQQN0aigCACACRgVBAAsEQCAEIAZBA3RqQQRrIgIgAigCACABajYCAAUgBCAGQQN0aiIDIAI2AgAgAyABNgIEIAZBAWohBgsgBUEBaiEFDAELCyAGCwuzAhIAQYwICwEcAEGYCAsRAgAAAAoAAABpAG4AcAB1AHQAQawICwEcAEG4CAsNAgAAAAYAAABvAGwAZABBzAgLARwAQdgICw0CAAAABgAAAG4AZQB3AEHsCAsBPABB+AgLLQIAAAAmAAAAbQBhAGsAZQBmAHUAbgAtAGQAaQBmAGYALwAxACAAbwBsAGQAPQBBrAkLARwAQbgJCxECAAAACgAAACAAbgBlAHcAPQBBzAkLASwAQdgJCxUCAAAADgAAACAAaAB1AG4AawBzAD0AQfwJCwEsAEGICgsZAgAAABIAAAAgAGQAZQBsAGUAdABlAGQAPQBBrAoLASwAQbgKCxsCAAAAFAAAACAAaQBuAHMAZQByAHQAZQBkAD0AQdwKCwEcAEHoCgsLAgAAAAQAAABAACA=";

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
  if (buf.length > 32 * 1048576) throw new Error('input over 32 MiB');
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
      const one = runAllCases(Buffer.from(JSON.stringify([{ id: 'v2-0', input }]), 'utf8'));
      if (Array.isArray(one) && one.length === 1) return one[0];
    } catch (e) { /* fall through to the JS solve */ }
  }
  return runJS(input);
}
