/* Unblurify - CPU image resampling helpers (separable filters on Float32 planar/interleaved data). */
(function () {
  'use strict';

  function sinc(x) { if (Math.abs(x) < 1e-6) return 1; const p = Math.PI * x; return Math.sin(p) / p; }
  const KERNELS = {
    lanczos3: { r: 3, f: function (x) { x = Math.abs(x); return x < 3 ? sinc(x) * sinc(x / 3) : 0; } },
    cubic: { r: 2, f: function (x) { // Catmull-Rom
      x = Math.abs(x);
      if (x < 1) return 1.5 * x * x * x - 2.5 * x * x + 1;
      if (x < 2) return -0.5 * x * x * x + 2.5 * x * x - 4 * x + 2;
      return 0;
    } },
    box: { r: 0.5, f: function (x) { return Math.abs(x) <= 0.5 ? 1 : 0; } },
    triangle: { r: 1, f: function (x) { x = Math.abs(x); return x < 1 ? 1 - x : 0; } }
  };

  /** Precompute filter taps mapping src length -> dst length. */
  function taps(srcLen, dstLen, kernel) {
    const K = KERNELS[kernel];
    const ratio = srcLen / dstLen;
    const f = Math.max(1, ratio);
    const sup = K.r * f;
    const list = new Array(dstLen);
    for (let i = 0; i < dstLen; i++) {
      const c = (i + 0.5) * ratio - 0.5;
      let j0 = Math.ceil(c - sup), j1 = Math.floor(c + sup);
      if (kernel === 'box') { j0 = Math.floor(c - sup + 0.5); j1 = Math.ceil(c + sup - 0.5); }
      const idx = [], w = [];
      let s = 0;
      for (let j = j0; j <= j1; j++) {
        let wt = K.f((j - c) / f);
        if (kernel === 'box') { // exact area coverage
          const a = Math.max(j - 0.5, c - sup), b = Math.min(j + 0.5, c + sup);
          wt = Math.max(0, b - a);
        }
        if (wt === 0) continue;
        idx.push(Math.min(srcLen - 1, Math.max(0, j))); w.push(wt); s += wt;
      }
      for (let k = 0; k < w.length; k++) w[k] /= s;
      list[i] = { idx: Int32Array.from(idx), w: Float32Array.from(w) };
    }
    return list;
  }

  /** Resample a single-channel Float32Array plane. */
  function resamplePlane(src, sw, sh, dw, dh, kernel) {
    const tx = taps(sw, dw, kernel), ty = taps(sh, dh, kernel);
    const tmp = new Float32Array(dw * sh);
    for (let y = 0; y < sh; y++) {
      const row = y * sw, orow = y * dw;
      for (let x = 0; x < dw; x++) {
        const t = tx[x]; let a = 0;
        for (let k = 0; k < t.w.length; k++) a += src[row + t.idx[k]] * t.w[k];
        tmp[orow + x] = a;
      }
    }
    const out = new Float32Array(dw * dh);
    for (let y = 0; y < dh; y++) {
      const t = ty[y], orow = y * dw;
      for (let k = 0; k < t.w.length; k++) {
        const wk = t.w[k], irow = t.idx[k] * dw;
        for (let x = 0; x < dw; x++) out[orow + x] += tmp[irow + x] * wk;
      }
    }
    return out;
  }

  /** Resample interleaved RGB Float32Array. */
  function resampleRGB(src, sw, sh, dw, dh, kernel) {
    const planes = splitRGB(src, sw * sh);
    return mergeRGB(planes.map(function (p) { return resamplePlane(p, sw, sh, dw, dh, kernel); }), dw * dh);
  }

  function splitRGB(src, n) {
    const r = new Float32Array(n), g = new Float32Array(n), b = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 3) { r[i] = src[j]; g[i] = src[j + 1]; b[i] = src[j + 2]; }
    return [r, g, b];
  }
  function mergeRGB(p, n) {
    const out = new Float32Array(n * 3);
    for (let i = 0, j = 0; i < n; i++, j += 3) { out[j] = p[0][i]; out[j + 1] = p[1][i]; out[j + 2] = p[2][i]; }
    return out;
  }

  /** Separable gaussian blur of a plane. */
  function gaussPlane(src, w, h, sigma) {
    if (sigma <= 0) return Float32Array.from(src);
    const r = Math.max(1, Math.ceil(sigma * 3));
    const k = new Float32Array(2 * r + 1);
    let s = 0;
    for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let i = -r; i <= r; i++) { let xx = x + i; xx = xx < 0 ? 0 : xx >= w ? w - 1 : xx; a += src[row + xx] * k[i + r]; }
        tmp[row + x] = a;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let i = -r; i <= r; i++) {
        let yy = y + i; yy = yy < 0 ? 0 : yy >= h ? h - 1 : yy;
        const wk = k[i + r], irow = yy * w, orow = y * w;
        for (let x = 0; x < w; x++) out[orow + x] += tmp[irow + x] * wk;
      }
    }
    return out;
  }

  /**
   * Resample an HR tile into part of a target image (CPU engine path; mirrors the GPU shader).
   * hr: RGB Float32Array (hw x hh) whose global origin in HR coords is (gx0, gy0).
   */
  function resampleTileInto(hr, hw, hh, gx0, gy0, ratioX, ratioY, ox0, oy0, ow, oh, out, outW, ar) {
    function axis(n0, n, ratio, src0, srcLen) {
      const f = Math.max(1, ratio), sup = 3 * f, list = [];
      for (let i = 0; i < n; i++) {
        const c = (n0 + i + 0.5) * ratio - 0.5 - src0;
        const j0 = Math.ceil(c - sup), j1 = Math.floor(c + sup);
        const idx = [], w = [], near = [];
        let s = 0;
        for (let j = j0; j <= j1; j++) {
          const d = (j - c) / f, wt = KERNELS.lanczos3.f(d);
          idx.push(Math.min(srcLen - 1, Math.max(0, j))); w.push(wt); near.push(Math.abs(d) < 1 ? 1 : 0); s += wt;
        }
        for (let k = 0; k < w.length; k++) w[k] /= s;
        list.push({ idx: idx, w: w, near: near });
      }
      return list;
    }
    const tx = axis(ox0, ow, ratioX, gx0, hw), ty = axis(oy0, oh, ratioY, gy0, hh);
    const tmp = new Float32Array(ow * hh * 3);
    for (let y = 0; y < hh; y++) {
      for (let x = 0; x < ow; x++) {
        const t = tx[x];
        for (let c = 0; c < 3; c++) {
          let a = 0, lo = 1e9, hi = -1e9;
          for (let k = 0; k < t.w.length; k++) {
            const v = hr[(y * hw + t.idx[k]) * 3 + c];
            a += v * t.w[k];
            if (t.near[k]) { if (v < lo) lo = v; if (v > hi) hi = v; }
          }
          const cl = Math.min(hi, Math.max(lo, a));
          tmp[(y * ow + x) * 3 + c] = a + (cl - a) * ar;
        }
      }
    }
    for (let y = 0; y < oh; y++) {
      const t = ty[y];
      for (let x = 0; x < ow; x++) {
        for (let c = 0; c < 3; c++) {
          let a = 0, lo = 1e9, hi = -1e9;
          for (let k = 0; k < t.w.length; k++) {
            const v = tmp[(t.idx[k] * ow + x) * 3 + c];
            a += v * t.w[k];
            if (t.near[k]) { if (v < lo) lo = v; if (v > hi) hi = v; }
          }
          const cl = Math.min(hi, Math.max(lo, a));
          const r = a + (cl - a) * ar;
          out[((oy0 + y) * outW + ox0 + x) * 3 + c] = r < 0 ? 0 : r > 1 ? 1 : r;
        }
      }
    }
  }

  window.UnblurifyResample = {
    taps: taps, resamplePlane: resamplePlane, resampleRGB: resampleRGB,
    splitRGB: splitRGB, mergeRGB: mergeRGB, gaussPlane: gaussPlane, resampleTileInto: resampleTileInto
  };
})();
