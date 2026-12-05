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
   * Fidelity lock v2 (blur-aware). Compares the result, shrunk back to the original size, with the original - but only
   * the smooth (low-frequency) part of the difference is fed back: colours, tones and shading are held to the original
   * while its blur, noise and JPEG artefacts are NOT copied back (that is what made the old lock look fuzzy).
   * weight: optional Float32Array(ow*oh) 0..1, how strongly each output pixel is locked (restored faces get less).
   */
  async function fidelityLock2(out, ow, oh, orig, w, h, strength, iterations, sig, weight, log) {
    const n = w * h, N = ow * oh;
    let res = out;
    const a = toYCC(orig, n);
    for (let it = 0; it < iterations; it++) {
      const down = RS().resampleRGB(res, ow, oh, w, h, 'box');
      const b = toYCC(down, n);
      const cur = toYCC(res, N);
      for (let c = 0; c < 3; c++) {
        const r = new Float32Array(n);
        for (let i = 0; i < n; i++) r[i] = a[c][i] - b[c][i];
        const lf = RS().gaussPlane(r, w, h, sig[c]);
        const up = RS().resamplePlane(lf, w, h, ow, oh, 'cubic');
        const cc = cur[c];
        if (weight) for (let i = 0; i < N; i++) cc[i] += strength * weight[i] * up[i];
        else for (let i = 0; i < N; i++) cc[i] += strength * up[i];
        await yieldNow();
      }
      res = fromYCC(cur, N);
      if (log) log(it);
      await yieldNow();
    }
    return res;
  }

  /** Box mean of radius r (window 2r+1) with mirrored borders, separable running sums. */
  function boxMean(src, w, h, r) {
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h), k = 2 * r + 1;
    const mir = (i, n) => (i < 0 ? -i - 1 : i >= n ? 2 * n - i - 1 : i);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let s = 0;
      for (let i = -r; i <= r; i++) s += src[row + mir(i, w)];
      for (let x = 0; x < w; x++) {
        tmp[row + x] = s / k;
        s += src[row + mir(x + r + 1, w)] - src[row + mir(x - r, w)];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += tmp[mir(i, h) * w + x];
      for (let y = 0; y < h; y++) {
        out[y * w + x] = s / k;
        s += tmp[mir(y + r + 1, h) * w + x] - tmp[mir(y - r, h) * w + x];
      }
    }
    return out;
  }
  /** Guided filter (He et al.): keeps the parts of p that follow the structure of guide I, smooths away the rest. */
  function guidedFilter(p, I, w, h, r, eps) {
    const n = w * h, Ip = new Float32Array(n), II = new Float32Array(n);
    for (let i = 0; i < n; i++) { Ip[i] = I[i] * p[i]; II[i] = I[i] * I[i]; }
    const mI = boxMean(I, w, h, r), mp = boxMean(p, w, h, r), cIp = boxMean(Ip, w, h, r), vI = boxMean(II, w, h, r);
    const a = new Float32Array(n), b = new Float32Array(n);
    for (let i = 0; i < n; i++) { const v = vI[i] - mI[i] * mI[i]; a[i] = (cIp[i] - mI[i] * mp[i]) / (v + eps); b[i] = mp[i] - a[i] * mI[i]; }
    const ma = boxMean(a, w, h, r), mb = boxMean(b, w, h, r), q = new Float32Array(n);
    for (let i = 0; i < n; i++) q[i] = ma[i] * I[i] + mb[i];
    return q;
  }

  /**
   * Fidelity lock v3 (guided back-projection). The result is shrunk back to the original size and compared with the
   * original. The difference holds two things: real detail the network smoothed away, and the noise / grain it
   * correctly removed. A guided filter (guide = the shrunk result itself) keeps only the part of the difference that
   * follows real image structure, so detail and colours come back but grain does not (the old lock fed everything
   * back, which is what made results look fuzzy). weight: optional Float32Array(ow*oh) 0..1 per output pixel.
   */
  async function fidelityLockGuided(out, ow, oh, orig, w, h, strength, iterations, weight, log) {
    const n = w * h, N = ow * oh;
    let res = out;
    for (let it = 0; it < iterations; it++) {
      const down = RS().resampleRGB(res, ow, oh, w, h, 'box');
      const guide = new Float32Array(n);
      for (let i = 0; i < n; i++) guide[i] = 0.299 * down[i * 3] + 0.587 * down[i * 3 + 1] + 0.114 * down[i * 3 + 2];
      for (let c = 0; c < 3; c++) {
        const r = new Float32Array(n);
        for (let i = 0; i < n; i++) r[i] = orig[i * 3 + c] - down[i * 3 + c];
        const g = guidedFilter(r, guide, w, h, 2, 4e-4);
        const lf = RS().gaussPlane(g, w, h, 0.6);
        const up = RS().resamplePlane(lf, w, h, ow, oh, 'cubic');
        if (weight) for (let i = 0; i < N; i++) res[i * 3 + c] += strength * weight[i] * up[i];
        else for (let i = 0; i < N; i++) res[i * 3 + c] += strength * up[i];
        await yieldNow();
      }
      for (let i = 0; i < res.length; i++) res[i] = res[i] < 0 ? 0 : res[i] > 1 ? 1 : res[i];
      if (log) log(it);
      await yieldNow();
    }
    return res;
  }

  /** Separable min / max filter of radius r (for halo clamping). */
  function minMaxPlane(src, w, h, r) {
    const tmin = new Float32Array(w * h), tmax = new Float32Array(w * h), mn = new Float32Array(w * h), mx = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let lo = Infinity, hi = -Infinity;
        for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) { const v = src[row + k]; if (v < lo) lo = v; if (v > hi) hi = v; }
        tmin[row + x] = lo; tmax[row + x] = hi;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let lo = Infinity, hi = -Infinity;
        for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) { const i = k * w + x; if (tmin[i] < lo) lo = tmin[i]; if (tmax[i] > hi) hi = tmax[i]; }
        mn[y * w + x] = lo; mx[y * w + x] = hi;
      }
    }
    return { min: mn, max: mx };
  }

  /**
   * Deep deblur: Richardson-Lucy deconvolution of the brightness channel with a Gaussian point-spread function of the
   * measured blur radius (sigma, in output pixels). Every iteration re-blurs the estimate, compares it with the image
   * and corrects it, which pulls smeared edges back together. Overshoot is clamped to the local min/max, so there are
   * no halos; colour is left untouched. protect: optional Float32Array 0..1 of pixels to leave alone (restored faces).
   * gate: [lo, hi] local-contrast thresholds; flat areas below lo are left as they are, structure above hi gets the
   * full deconvolution (so noise in walls / sky is not amplified).
   */
  async function deblurRL(out, ow, oh, sigma, iterations, clampR, protect, progress, gate) {
    if (sigma <= 0.05 || iterations <= 0) return out;
    const gateLo = gate ? gate[0] : 0.008, gateHi = gate ? gate[1] : 0.035;
    const N = ow * oh;
    const ycc = toYCC(out, N);
    const Y = ycc[0];
    for (let i = 0; i < N; i++) Y[i] = Y[i] < 1e-4 ? 1e-4 : Y[i];
    let est = Float32Array.from(Y);
    for (let it = 0; it < iterations; it++) {
      const bl = RS().gaussPlane(est, ow, oh, sigma);
      for (let i = 0; i < N; i++) bl[i] = Y[i] / (bl[i] > 1e-4 ? bl[i] : 1e-4);
      await yieldNow();
      const corr = RS().gaussPlane(bl, ow, oh, sigma);
      for (let i = 0; i < N; i++) { const v = est[i] * corr[i]; est[i] = v > 1.5 ? 1.5 : v; }
      if (progress) progress((it + 1) / iterations);
      await yieldNow();
    }
    const mm = minMaxPlane(Y, ow, oh, clampR);
    // structure gate: deconvolve real edges and texture, leave flat areas (walls, sky, skin) alone so grain is not amplified
    const r = Math.max(1, 1.5 * sigma);
    const m1 = RS().gaussPlane(Y, ow, oh, r);
    const sq = new Float32Array(N);
    for (let i = 0; i < N; i++) sq[i] = Y[i] * Y[i];
    const m2 = RS().gaussPlane(sq, ow, oh, r);
    let gated = 0;
    for (let i = 0; i < N; i++) {
      let v = est[i];
      v = v < mm.min[i] ? mm.min[i] : v > mm.max[i] ? mm.max[i] : v;
      const sd = Math.sqrt(Math.max(0, m2[i] - m1[i] * m1[i]));
      let g = (sd - gateLo) / (gateHi - gateLo);
      g = g <= 0 ? 0 : g >= 1 ? 1 : g * g * (3 - 2 * g);
      if (protect) g *= 1 - protect[i];
      gated += g;
      Y[i] = Y[i] + (v - Y[i]) * g;
    }
    deblurRL.lastCoverage = gated / N;
    return fromYCC(ycc, N);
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

  /**
   * Natural texture: a fine, photographic grain so up-scaled surfaces (fabric, walls, skin) read as a real photo
   * instead of a smooth painting. Luminance grain (plus a little colour grain), slightly soft (sigma ~0.55 px),
   * strongest in mid-tones like a real sensor. strength 0..1 (0.5 = 2.5/255 standard deviation in mid-tones).
   * protect: optional Float32Array (0..1) where the grain is halved (rebuilt faces). Deterministic (fixed seed).
   */
  async function naturalTexture(rgb, w, h, strength, protect) {
    const N = w * h, out = new Float32Array(rgb.length);
    const g = strength * 5 / 255;
    let s = 0x9e3779b9 >>> 0;
    const rnd = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
    const gauss = () => { let u = rnd(); if (u < 1e-12) u = 1e-12; return Math.sqrt(-2 * Math.log(u)) * Math.cos(6.283185307 * rnd()); };
    // three noise planes (luma + 2 chroma), softened with a 3x3 Gaussian (sigma 0.55) and renormalised
    const k0 = 0.723, k1 = 0.1385, norm = 1 / 0.561;
    const planes = [];
    for (let p = 0; p < 3; p++) {
      const a = new Float32Array(N), t = new Float32Array(N);
      for (let i = 0; i < N; i++) a[i] = gauss();
      for (let y = 0; y < h; y++) {
        const r = y * w;
        for (let x = 0; x < w; x++) t[r + x] = k0 * a[r + x] + k1 * (a[r + (x > 0 ? x - 1 : x + 1)] + a[r + (x < w - 1 ? x + 1 : x - 1)]);
      }
      for (let y = 0; y < h; y++) {
        const up = (y > 0 ? y - 1 : y + 1) * w, dn = (y < h - 1 ? y + 1 : y - 1) * w, r = y * w;
        for (let x = 0; x < w; x++) a[r + x] = (k0 * t[r + x] + k1 * (t[up + x] + t[dn + x])) * norm;
      }
      planes.push(a);
      await yieldNow();
    }
    const [L, C1, C2] = planes;
    for (let i = 0; i < N; i++) {
      const R = rgb[i * 3], G = rgb[i * 3 + 1], B = rgb[i * 3 + 2];
      const Y = 0.299 * R + 0.587 * G + 0.114 * B;
      let amp = g * (0.55 + 1.8 * Y * (1 - Y));
      if (protect) amp *= 1 - 0.5 * protect[i];
      const l = L[i], c1 = 0.25 * C1[i], c2 = 0.25 * C2[i];
      const v0 = R + amp * (l + c1), v1 = G + amp * (l - 0.5 * c1 + c2), v2 = B + amp * (l - 0.5 * c1 - c2);
      out[i * 3] = v0 < 0 ? 0 : v0 > 1 ? 1 : v0;
      out[i * 3 + 1] = v1 < 0 ? 0 : v1 > 1 ? 1 : v1;
      out[i * 3 + 2] = v2 < 0 ? 0 : v2 > 1 ? 1 : v2;
      if ((i & 262143) === 0) await yieldNow();
    }
    return out;
  }

  window.UnblurifyRefine = { naturalTexture: naturalTexture, toYCC: toYCC, fromYCC: fromYCC, inspectPixels: inspectPixels, consistency: consistency, fidelityLock: fidelityLock, fidelityLock2: fidelityLock2, fidelityLockGuided: fidelityLockGuided, guidedFilter: guidedFilter, boxMean: boxMean, deblurRL: deblurRL, minMaxPlane: minMaxPlane, sharpen: sharpen, sharpness: sharpness };
})();
