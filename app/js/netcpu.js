/* Unblurify - CPU executor for the op graphs in netdefs.js (reference implementation + no-GPU fallback). */
(function () {
  'use strict';
  const yieldNow = () => (window.UnblurifyGL && window.UnblurifyGL.yieldNow ? window.UnblurifyGL.yieldNow() : Promise.resolve());

  function T(c, h, w, data) { return { c: c, h: h, w: w, data: data || new Float32Array(c * h * w) }; }

  function resample(t, mode) {
    if (mode === 'same') return t;
    const { c, h, w } = t, src = t.data;
    if (mode === 'down2b') {
      const H = h >> 1, W = w >> 1, o = T(c, H, W);
      for (let ch = 0; ch < c; ch++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const b = ch * h * w + 2 * y * w + 2 * x;
        o.data[(ch * H + y) * W + x] = 0.25 * (src[b] + src[b + 1] + src[b + w] + src[b + w + 1]);
      }
      return o;
    }
    const H = h * 2, W = w * 2, o = T(c, H, W);
    if (mode === 'up2n') {
      for (let ch = 0; ch < c; ch++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
        o.data[(ch * H + y) * W + x] = src[(ch * h + (y >> 1)) * w + (x >> 1)];
      return o;
    }
    // bilinear, align_corners = false
    const idx = (n, N) => {
      const i0 = new Int32Array(N), i1 = new Int32Array(N), l = new Float32Array(N);
      for (let d = 0; d < N; d++) {
        const s = Math.max(0, (d + 0.5) / 2 - 0.5), a = Math.floor(s);
        i0[d] = a; i1[d] = Math.min(a + 1, n - 1); l[d] = s - a;
      }
      return { i0: i0, i1: i1, l: l };
    };
    const ry = idx(h, H), rx = idx(w, W);
    for (let ch = 0; ch < c; ch++) for (let y = 0; y < H; y++) {
      const r0 = (ch * h + ry.i0[y]) * w, r1 = (ch * h + ry.i1[y]) * w, ly = ry.l[y];
      for (let x = 0; x < W; x++) {
        const lx = rx.l[x], a = rx.i0[x], b = rx.i1[x];
        const top = src[r0 + a] * (1 - lx) + src[r0 + b] * lx, bot = src[r1 + a] * (1 - lx) + src[r1 + b] * lx;
        o.data[(ch * H + y) * W + x] = top * (1 - ly) + bot * ly;
      }
    }
    return o;
  }

  function act(v, a, alpha) {
    if (a === 1) return v > 0 ? v : 0;
    if (a === 2) return v > 0 ? v : v * alpha;
    if (a === 3) return 1 / (1 + Math.exp(-v));
    return v;
  }

  function conv(op, get) {
    const ins = op.in.map((n) => resample(get(n), op.mode));
    const h = ins[0].h, w = ins[0].w;
    const k = op.k, s = op.stride, p = op.pad;
    const H = Math.floor((h + 2 * p - k) / s) + 1, W = Math.floor((w + 2 * p - k) / s) + 1;
    const wt = op.w || op.wT.data();
    const bias = op.b || (op.bT ? op.bT.data() : null);
    const out = T(op.outC, H, W);
    const o = out.data, plane = H * W;
    // map concatenated input channels
    const chans = [];
    for (const t of ins) for (let c = 0; c < t.c; c++) chans.push({ d: t.data, off: c * h * w });
    const inC = op.dw ? 1 : chans.length;
    const kk = k * k;
    for (let oc = 0; oc < op.outC; oc++) {
      const ob = oc * plane;
      for (let ic = 0; ic < inC; ic++) {
        const src = op.dw ? chans[oc] : chans[ic];
        const d = src.d, off = src.off;
        for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
          const wv = wt[(oc * inC + ic) * kk + ky * k + kx];
          if (wv === 0) continue;
          for (let y = 0; y < H; y++) {
            const iy = y * s - p + ky;
            if (iy < 0 || iy >= h) continue;
            const ib = off + iy * w, orow = ob + y * W;
            if (s === 1) {
              const x0 = Math.max(0, p - kx), x1 = Math.min(W, w + p - kx);
              const sh = kx - p;
              for (let x = x0; x < x1; x++) o[orow + x] += wv * d[ib + x + sh];
            } else {
              for (let x = 0; x < W; x++) {
                const ix = x * s - p + kx;
                if (ix >= 0 && ix < w) o[orow + x] += wv * d[ib + ix];
              }
            }
          }
        }
      }
    }
    // epilogue
    let res = op.res ? get(op.res) : null;
    if (res && op.resMode === 'up2b') res = resample(res, 'up2b');
    const nz = op.noise;
    for (let oc = 0; oc < op.outC; oc++) {
      const b = bias ? bias[oc] : 0, ob = oc * plane;
      for (let i = 0; i < plane; i++) {
        let v = o[ob + i] * op.scale + b;
        if (nz) v += nz.weight * nz.data[i];
        if (!op.actAfter) v = act(v, op.act, op.alpha);
        v *= op.outScale;
        if (res) v += op.resScale * res.data[ob + i];
        if (op.actAfter) v = act(v, op.act, op.alpha);
        o[ob + i] = v;
      }
    }
    return out;
  }

  function NetCPU() { this.tensors = {}; this.kind = 'cpu'; }
  NetCPU.prototype.upload = function (name, t) { this.tensors[name] = T(t.c, t.h, t.w, Float32Array.from(t.data)); };
  NetCPU.prototype.download = function (name) { return this.tensors[name]; };
  NetCPU.prototype.free = function (name) { delete this.tensors[name]; };
  NetCPU.prototype.has = function (name) { return !!this.tensors[name]; };

  NetCPU.prototype.run = async function (graph, opts) {
    opts = opts || {};
    const ops = graph.ops, keep = new Set((graph.outputs || []).concat(opts.keep || []));
    const lastUse = {};
    ops.forEach((op, i) => {
      for (const k of ['in', 'a', 'b', 'res', 'scale', 'shift', 'mul', 'add']) {
        const v = op[k];
        if (typeof v === 'string') lastUse[v] = i;
        else if (Array.isArray(v)) for (const n of v) lastUse[n] = i;
      }
    });
    const get = (n) => { const t = this.tensors[n]; if (!t) throw new Error('NetCPU: missing tensor ' + n); return t; };
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      let out;
      if (op.op === 'conv') out = conv(op, get);
      else if (op.op === 'axpby') {
        const a = get(op.a), b = get(op.b);
        out = T(a.c, a.h, a.w);
        for (let j = 0; j < out.data.length; j++) out.data[j] = op.alpha * a.data[j] + op.beta * b.data[j];
      } else if (op.op === 'sft') {
        const x = get(op.in), sc = get(op.scale), sh = get(op.shift);
        out = T(x.c, x.h, x.w, Float32Array.from(x.data));
        const half = (x.c >> 1) * x.h * x.w;
        for (let j = 0; j < half; j++) out.data[half + j] = x.data[half + j] * sc.data[j] + sh.data[j];
      } else if (op.op === 'chop') {
        const x = get(op.in), m = get(op.mul), ad = op.add ? get(op.add) : null, pl = x.h * x.w;
        out = T(x.c, x.h, x.w);
        for (let c = 0; c < x.c; c++) {
          const mv = m.data[c], av = ad ? ad.data[c] : 0;
          for (let j = 0; j < pl; j++) { const v = x.data[c * pl + j]; out.data[c * pl + j] = v * mv + av + (op.addIn ? v : 0); }
        }
      } else if (op.op === 'gap') {
        const x = get(op.in), pl = x.h * x.w;
        out = T(x.c, 1, 1);
        for (let c = 0; c < x.c; c++) { let s = 0; for (let j = 0; j < pl; j++) s += x.data[c * pl + j]; out.data[c] = s / pl; }
      } else if (op.op === 'maxpool') {
        const x = get(op.in), k = op.k, s = op.stride, p = op.pad;
        const H = Math.floor((x.h + 2 * p - k) / s) + 1, W = Math.floor((x.w + 2 * p - k) / s) + 1;
        out = T(x.c, H, W);
        for (let c = 0; c < x.c; c++) for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
          let m = -Infinity;
          for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
            const iy = y * s - p + ky, ix = xx * s - p + kx;
            if (iy >= 0 && iy < x.h && ix >= 0 && ix < x.w) m = Math.max(m, x.data[(c * x.h + iy) * x.w + ix]);
          }
          out.data[(c * H + y) * W + xx] = m;
        }
      } else if (op.op === 'up2n') out = resample(get(op.in), 'up2n');
      else throw new Error('NetCPU: unknown op ' + op.op);
      this.tensors[op.out] = out;
      for (const n in lastUse) if (lastUse[n] === i && !keep.has(n) && n !== op.out) delete this.tensors[n];
      if (opts.onProgress) opts.onProgress((i + 1) / ops.length);
      if (op.op === 'conv') await yieldNow();
    }
  };

  window.UnblurifyNetCPU = { create: () => new NetCPU(), resample: resample };
})();
