/* CharGPT in plain JavaScript: the same maths as character_gpt.ipynb, one letter at a time.
   No library. The page, the race worker and the in-browser trainer all use this one file. */
function makeEngine() {
  'use strict';

  /* erf to about 1e-7, which is float32 precision; PyTorch's GELU uses the exact one. */
  function erf(x) {
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
  }
  const GELU_N = 4096, GELU_R = 6, gelu = new Float32Array(GELU_N * 2 + 2);
  for (let i = 0; i < gelu.length; i++) { const x = (i - GELU_N) * GELU_R / GELU_N; gelu[i] = 0.5 * x * (1 + erf(x / Math.SQRT2)); }
  function act(x) {                                     // table lookup with a straight line in between
    if (x >= GELU_R) return x; if (x <= -GELU_R) return 0;
    const p = (x + GELU_R) * GELU_N / GELU_R, i = p | 0; return gelu[i] + (gelu[i + 1] - gelu[i]) * (p - i);
  }

  /* y = W x + b, with W stored row by row. Eight running sums keep the processor's pipeline full. */
  function linear(W, b, x, y, nOut, nIn) {
    const n8 = nIn & ~7;
    for (let o = 0, r = 0; o < nOut; o++, r += nIn) {
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0, i = 0;
      for (; i < n8; i += 8) {
        const q = r + i;
        a0 += W[q] * x[i]; a1 += W[q + 1] * x[i + 1]; a2 += W[q + 2] * x[i + 2]; a3 += W[q + 3] * x[i + 3];
        a4 += W[q + 4] * x[i + 4]; a5 += W[q + 5] * x[i + 5]; a6 += W[q + 6] * x[i + 6]; a7 += W[q + 7] * x[i + 7];
      }
      for (; i < nIn; i++) a0 += W[r + i] * x[i];
      y[o] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + b[o];
    }
  }
  function norm(x, g, b, n) {
    let m = 0, v = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
    for (let i = 0; i < n; i++) { const d = x[i] - m; v += d * d; }
    const s = 1 / Math.sqrt(v / n + 1e-5); for (let i = 0; i < n; i++) x[i] = (x[i] - m) * s * g[i] + b[i];
  }

  /* cfg: {vocab, width, context, layers, heads, ff}. w: flat Float32Arrays, matrices stored [out][in]. */
  function Engine(cfg, w) {
    const { vocab: V, width: C, context: N, layers: L, heads: H, ff: F } = cfg, D = C / H, S = Math.sqrt(D);
    const pe = new Float32Array(N * C);
    for (let t = 0; t < N; t++) for (let i = 0; i < C; i += 2) { const a = t * Math.exp(-i * Math.log(10000) / C); pe[t * C + i] = Math.sin(a); pe[t * C + i + 1] = Math.cos(a); }
    const K = [], Va = []; for (let l = 0; l < L; l++) { K.push(new Float32Array(H * N * D)); Va.push(new Float32Array(H * N * D)); }
    const x = new Float32Array(C), qkv = new Float32Array(3 * C), mix = new Float32Array(C), out = new Float32Array(C), hid = new Float32Array(F), logits = new Float32Array(V), att = new Float32Array(N);
    const e = {
      cfg, w, pe, used: 0, multiplications: 0,
      reset() { e.used = 0; },
      /* Read one letter; returns the scores for the next one. `trace` collects what happens on the way. */
      step(id, trace) {
        const t = e.used; if (t >= N) throw new Error('window is full');
        for (let i = 0; i < C; i++) x[i] = w.emb[id * C + i] + pe[t * C + i];
        if (trace) { trace.start = x.slice(); trace.att = []; trace.after = [x.slice()]; }
        for (let l = 0; l < L; l++) {
          const B = w.blocks[l], k = K[l], v = Va[l];
          linear(B.qkv, B.qkvB, x, qkv, 3 * C, C);
          const maps = trace ? new Float32Array(H * (t + 1)) : null;
          for (let h = 0; h < H; h++) {
            const base = h * N * D, q = h * D, here = base + t * D;
            for (let d = 0; d < D; d++) { k[here + d] = qkv[C + q + d]; v[here + d] = qkv[2 * C + q + d]; }
            let top = -Infinity, sum = 0;
            for (let s = 0, p = base; s <= t; s++, p += D) { let a = 0; for (let d = 0; d < D; d++) a += qkv[q + d] * k[p + d]; a /= S; att[s] = a; if (a > top) top = a; }
            for (let s = 0; s <= t; s++) sum += att[s] = Math.exp(att[s] - top);
            for (let d = 0; d < D; d++) mix[q + d] = 0;
            for (let s = 0, p = base; s <= t; s++, p += D) { const a = att[s] / sum; if (maps) maps[h * (t + 1) + s] = a; for (let d = 0; d < D; d++) mix[q + d] += a * v[p + d]; }
          }
          linear(B.proj, B.projB, mix, out, C, C);
          for (let i = 0; i < C; i++) x[i] += out[i]; norm(x, B.g1, B.b1, C);
          linear(B.up, B.upB, x, hid, F, C); for (let i = 0; i < F; i++) hid[i] = act(hid[i]);
          linear(B.down, B.downB, hid, out, C, F);
          for (let i = 0; i < C; i++) x[i] += out[i]; norm(x, B.g2, B.b2, C);
          if (trace) { trace.att.push(maps); trace.after.push(x.slice()); }
        }
        linear(w.head, w.headB, x, logits, V, C);
        e.used++; e.multiplications += L * (4 * C * C + 2 * C * F + 2 * C * (t + 1)) + V * C;
        return logits;
      },
      /* What would the model guess if it stopped at this point? */
      lens(vec) { const y = new Float32Array(V); linear(w.head, w.headB, vec, y, V, C); return y; },
      feed(ids) { let r = null; for (const id of ids) r = e.step(id); return r; }
    };
    return e;
  }

  function softmax(scores, temperature) {
    const p = new Float32Array(scores.length), T = temperature || 1; let top = -Infinity, sum = 0;
    for (const s of scores) if (s > top) top = s;
    for (let i = 0; i < p.length; i++) sum += p[i] = Math.exp((scores[i] - top) / T);
    for (let i = 0; i < p.length; i++) p[i] /= sum; return p;
  }
  function draw(p, r) { for (let i = 0; i < p.length; i++) { r -= p[i]; if (r <= 0) return i; } return p.length - 1; }
  /* A small repeatable random source, so two runs can make the same choices. */
  function seeded(a) { return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

  return { Engine, softmax, draw, seeded };
}
