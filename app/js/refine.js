/* Unblurify - post-processing: pixel inspection maps, fidelity lock (back-projection),
 * halo-free detail sharpening and quality metrics. */
(function () {
  'use strict';
  const RS = () => window.UnblurifyResample;
  const yieldNow = () => window.UnblurifyGL.yieldNow();

  function toYCC(rgb, n) {
    const Y = new Float32Array(n), Cb = new Float32Array(n), Cr = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const r = rgb[j], g = rgb[j + 1], b = rgb[j + 2];
      Y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      Cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
      Cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
    }
    return [Y, Cb, Cr];
  }
  function fromYCC(p, n, out) {
    out = out || new Float32Array(n * 3);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const y = p[0][i], cb = p[1][i], cr = p[2][i];
      out[j] = clamp01(y + 1.402 * cr);
      out[j + 1] = clamp01(y - 0.344136 * cb - 0.714136 * cr);
      out[j + 2] = clamp01(y + 1.772 * cb);
    }
    return out;
  }
  function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

  /**
   * Per-pixel inspection of the source: returns maps that steer later stages.
   * classMap: 0 flat, 1 texture, 2 edge. Also local contrast + gradient direction histogram.
   */
  async function inspectPixels(rgb, w, h, progress) {
    const n = w * h;
    const ycc = toYCC(rgb, n);
    const Y = ycc[0];
    const mean = RS().gaussPlane(Y, w, h, 1.2);
    const sq = new Float32Array(n);
    for (let i = 0; i < n; i++) sq[i] = Y[i] * Y[i];
    const meanSq = RS().gaussPlane(sq, w, h, 1.2);
    const localStd = new Float32Array(n);
    for (let i = 0; i < n; i++) localStd[i] = Math.sqrt(Math.max(0, meanSq[i] - mean[i] * mean[i]));
    const sob = window.UnblurifyAnalyze.sobel(Y, w, h);
    const classMap = new Uint8Array(n);
    const dirHist = new Float32Array(8);
    let flat = 0, tex = 0, edge = 0;
    const rows = 64;
    for (let r0 = 0; r0 < h; r0 += rows) {
      for (let r = r0; r < Math.min(h, r0 + rows); r++) {
        for (let c = 0; c < w; c++) {
          const i = r * w + c;
          const m = sob.mag[i], s = localStd[i];
          let k = 0;
          if (m > 0.3 && m > s * 6) k = 2; else if (s > 0.025) k = 1;
          classMap[i] = k;
          if (k === 0) flat++; else if (k === 1) tex++; else edge++;
          if (m > 0.2) {
            let a = Math.atan2(sob.gy[i], sob.gx[i]); if (a < 0) a += Math.PI;
            dirHist[Math.min(7, Math.floor(a / Math.PI * 8))] += m;
          }
        }
      }
      if (progress) progress(Math.min(1, (r0 + rows) / h));
      await yieldNow();
    }
    return { ycc: ycc, localStd: localStd, sobel: sob, classMap: classMap, stats: { flat: flat / n, texture: tex / n, edge: edge / n }, dirHist: dirHist };
  }

  /** Consistency: PSNR between the original and the result shrunk back to the original size. */
  function consistency(out, ow, oh, orig, w, h) {
    const d = RS().resampleRGB(out, ow, oh, w, h, 'box');
    let se = 0;
    for (let i = 0; i < d.length; i++) { const e = (d[i] - orig[i]) * 255; se += e * e; }
    const mse = se / d.length;
    return { psnr: mse > 0 ? 10 * Math.log10(255 * 255 / mse) : 99, down: d };
  }

  /**
   * Fidelity lock: makes the shrunk-down result match the original's colours and tones,
   * without putting the blur back (only low-frequency residuals are fed back).
   */
  async function fidelityLock(out, ow, oh, orig, w, h, strength, iterations, log) {
    const n = w * h, N = ow * oh;
    let res = out;
    for (let it = 0; it < iterations; it++) {
      const down = RS().resampleRGB(res, ow, oh, w, h, 'box');
      const a = toYCC(orig, n), b = toYCC(down, n);
      const resid = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
      for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) resid[c][i] = a[c][i] - b[c][i];
      // residual is lightly low-passed so real detail comes back but JPEG noise / blockiness does not
      const sig = [0.6, 0.6, 0.6];
      const up = [];
      for (let c = 0; c < 3; c++) {
        const lf = RS().gaussPlane(resid[c], w, h, sig[c]);
        up.push(RS().resamplePlane(lf, w, h, ow, oh, 'cubic'));
        await yieldNow();
      }
      const cur = toYCC(res, N);
      for (let c = 0; c < 3; c++) for (let i = 0; i < N; i++) cur[c][i] += strength * up[c][i];
      res = fromYCC(cur, N);
      if (log) log(it);
      await yieldNow();
    }
    return res;
  }

  /**
   * Halo-free adaptive sharpening of luminance. Detail-weighted so flat areas (where noise lives) stay smooth;
   * overshoot is clamped to the local 3x3 min/max so edges never get bright/dark halos.
   */
  async function sharpen(out, ow, oh, amount, radius) {
    if (amount <= 0) return out;
    const N = ow * oh;
    const ycc = toYCC(out, N);
    const Y = ycc[0];
    const blur = RS().gaussPlane(Y, ow, oh, radius);
    await yieldNow();
    const sob = window.UnblurifyAnalyze.sobel(blur, ow, oh);
    const res = new Float32Array(N);
    for (let r = 0; r < oh; r++) {
      for (let c = 0; c < ow; c++) {
        const i = r * ow + c;
        const m = sob.mag[i];
        const wgt = Math.min(1, Math.max(0, (m - 0.02) / 0.15));
        let v = Y[i] + amount * wgt * (Y[i] - blur[i]);
        let lo = Y[i], hi = Y[i];
        for (let dy = -1; dy <= 1; dy++) {
          const rr = r + dy; if (rr < 0 || rr >= oh) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const cc = c + dx; if (cc < 0 || cc >= ow) continue;
            const q = Y[rr * ow + cc]; if (q < lo) lo = q; if (q > hi) hi = q;
          }
        }
        res[i] = v < lo ? lo : v > hi ? hi : v;
      }
      if ((r & 255) === 0) await yieldNow();
    }
    ycc[0] = res;
    return fromYCC(ycc, N);
  }

  /** Mean gradient energy (sharpness indicator) of luminance. */
  function sharpness(rgb, w, h) {
    const Y = window.UnblurifyAnalyze.luminance(rgb, w * h);
    let s = 0;
    for (let r = 1; r < h; r++) for (let c = 1; c < w; c++) {
      const i = r * w + c;
      const gx = Y[i] - Y[i - 1], gy = Y[i] - Y[i - w];
      s += Math.sqrt(gx * gx + gy * gy);
    }
    return s / (w * h);
  }

  window.UnblurifyRefine = { toYCC: toYCC, fromYCC: fromYCC, inspectPixels: inspectPixels, consistency: consistency, fidelityLock: fidelityLock, sharpen: sharpen, sharpness: sharpness };
})();
