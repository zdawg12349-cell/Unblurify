/* Unblurify - the deep scan. Every number shown in the scan is measured from the image. */
(function () {
  'use strict';
  const R = () => window.UnblurifyResample;
  const yieldNow = () => window.UnblurifyGL.yieldNow();

  const TIERS = [
    { p: 144, name: '144p' }, { p: 240, name: '240p' }, { p: 360, name: '360p' }, { p: 480, name: '480p', tag: 'SD' },
    { p: 720, name: '720p', tag: 'HD' }, { p: 1080, name: '1080p', tag: 'Full HD' }, { p: 1440, name: '1440p', tag: 'QHD / 2K' },
    { p: 2160, name: '2160p', tag: '4K UHD' }, { p: 2880, name: '2880p', tag: '5K' }, { p: 4320, name: '4320p', tag: '8K' }
  ];
  const MAX_OUT_PIXELS = 16.8e6;

  function classify(w, h) {
    const p = Math.min(w, h);
    let best = TIERS[0];
    for (const t of TIERS) if (p >= t.p * 0.93) best = t;
    return { p: p, tier: best, label: best.name + (best.tag ? ' (' + best.tag + ')' : ''), mp: (w * h / 1e6) };
  }

  function options(w, h) {
    const p = Math.min(w, h);
    const list = [];
    for (const t of TIERS) {
      if (t.p <= p * 1.05) continue;
      const s = t.p / p;
      if (s > 8) continue;
      const ow = Math.round(w * s), oh = Math.round(h * s);
      if (ow * oh > MAX_OUT_PIXELS) continue;
      list.push({ id: t.name, title: t.name, tag: t.tag || '', scale: s, w: ow, h: oh, beyondAI: s > 4 });
    }
    for (const s of [2, 4]) {
      const ow = w * s, oh = h * s;
      if (ow * oh > MAX_OUT_PIXELS) continue;
      if (list.some(o => Math.abs(o.scale - s) < 0.02)) continue;
      list.push({ id: 'x' + s, title: s + '× exact', tag: 'Exact', scale: s, w: ow, h: oh, beyondAI: false });
    }
    list.sort((a, b) => a.scale - b.scale);
    return list;
  }

  // ---------- JPEG quality from quantisation tables ----------
  const ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63];
  const STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];

  function jpegInfo(buf) {
    const b = new Uint8Array(buf);
    if (b.length < 4 || b[0] !== 0xFF || b[1] !== 0xD8) return null;
    let i = 2, luma = null, progressive = false, subsampling = null;
    while (i + 4 < b.length) {
      if (b[i] !== 0xFF) { i++; continue; }
      const m = b[i + 1];
      if (m === 0xD9 || m === 0xDA) break;
      const len = (b[i + 2] << 8) | b[i + 3];
      if (m === 0xDB) {
        let p = i + 4;
        while (p < i + 2 + len) {
          const pq = b[p] >> 4, tq = b[p] & 15; p++;
          const q = new Array(64);
          for (let k = 0; k < 64; k++) { q[k] = pq ? (b[p] << 8) | b[p + 1] : b[p]; p += pq ? 2 : 1; }
          if (tq === 0) luma = q;
        }
      }
      if (m === 0xC2) progressive = true;
      if (m === 0xC0 || m === 0xC1 || m === 0xC2) {
        const nc = b[i + 9];
        if (nc >= 3) {
          const h0 = b[i + 11] >> 4, v0 = b[i + 11] & 15;
          subsampling = (h0 === 2 && v0 === 2) ? '4:2:0' : (h0 === 2 && v0 === 1) ? '4:2:2' : '4:4:4';
        }
      }
      i += 2 + len;
    }
    if (!luma) return { quality: null, progressive: progressive, subsampling: subsampling };
    let sum = 0;
    for (let k = 0; k < 64; k++) sum += luma[k] * 100 / STD_LUMA[ZIGZAG[k]];
    const scale = sum / 64;
    let q = scale <= 100 ? (200 - scale) / 2 : 5000 / scale;
    q = Math.max(1, Math.min(100, Math.round(q)));
    return { quality: q, progressive: progressive, subsampling: subsampling };
  }

  // ---------- basic maps ----------
  function luminance(rgb, n) {
    const y = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 3) y[i] = 0.299 * rgb[j] + 0.587 * rgb[j + 1] + 0.114 * rgb[j + 2];
    return y;
  }
  function sobel(y, w, h) {
    const gx = new Float32Array(w * h), gy = new Float32Array(w * h), mag = new Float32Array(w * h);
    for (let r = 1; r < h - 1; r++) {
      for (let c = 1; c < w - 1; c++) {
        const i = r * w + c;
        const a = y[i - w - 1], b = y[i - w], cc = y[i - w + 1], d = y[i - 1], f = y[i + 1], g = y[i + w - 1], hh = y[i + w], k = y[i + w + 1];
        const X = (cc + 2 * f + k) - (a + 2 * d + g);
        const Y = (g + 2 * hh + k) - (a + 2 * b + cc);
        gx[i] = X; gy[i] = Y; mag[i] = Math.sqrt(X * X + Y * Y);
      }
    }
    return { gx: gx, gy: gy, mag: mag };
  }
  function percentile(arr, p, step) {
    step = step || 1;
    const s = [];
    for (let i = 0; i < arr.length; i += step) s.push(arr[i]);
    s.sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(p * s.length))];
  }

  /** Immerkaer noise estimate on non-edge pixels, returns sigma in 0..255 units, plus a noise map. */
  function noiseEstimate(y, w, h, mag, edgeThr) {
    let sum = 0, cnt = 0;
    const map = new Float32Array(w * h);
    for (let r = 1; r < h - 1; r++) {
      for (let c = 1; c < w - 1; c++) {
        const i = r * w + c;
        const v = y[i - w - 1] - 2 * y[i - w] + y[i - w + 1] - 2 * y[i - 1] + 4 * y[i] - 2 * y[i + 1] + y[i + w - 1] - 2 * y[i + w] + y[i + w + 1];
        map[i] = Math.abs(v);
        if (mag[i] < edgeThr) { sum += Math.abs(v); cnt++; }
      }
    }
    const sigma = cnt ? Math.sqrt(Math.PI / 2) * sum / (6 * cnt) * 255 : 0;
    return { sigma: sigma, map: map };
  }

  /** Average edge width (Marziliano) along the dominant gradient axis at strong edges. */
  function edgeWidth(y, w, h, sob) {
    const thr = percentile(sob.mag, 0.97, 7);
    const widths = [];
    for (let r = 2; r < h - 2; r += 1) {
      for (let c = 2; c < w - 2; c += 1) {
        const i = r * w + c, m = sob.mag[i];
        if (m < thr || m < 0.15) continue;
        const horiz = Math.abs(sob.gx[i]) >= Math.abs(sob.gy[i]);
        const step = horiz ? 1 : w;
        // non-max suppression along axis
        if (m < sob.mag[i - step] || m < sob.mag[i + step]) continue;
        const sgn = (horiz ? sob.gx[i] : sob.gy[i]) > 0 ? 1 : -1;
        // walk forward while increasing (in sgn direction)
        let a = 0, b = 0, p = i;
        const lim = horiz ? Math.min(c, w - 1 - c) : Math.min(r, h - 1 - r);
        for (let k = 1; k < Math.min(lim, 20); k++) { const q = i + k * step; if ((y[q] - y[q - step]) * sgn <= 0) break; b = k; }
        for (let k = 1; k < Math.min(lim, 20); k++) { const q = i - k * step; if ((y[q + step] - y[q]) * sgn <= 0) break; a = k; }
        p = a + b + 1;
        // only consider orientation-clean edges
        const ratio = horiz ? Math.abs(sob.gy[i]) / (Math.abs(sob.gx[i]) + 1e-6) : Math.abs(sob.gx[i]) / (Math.abs(sob.gy[i]) + 1e-6);
        if (ratio > 0.5) continue;
        widths.push(p);
      }
    }
    if (widths.length < 20) return { width: null, count: widths.length };
    widths.sort((a, b) => a - b);
    return { width: widths[Math.floor(widths.length / 2)], mean: widths.reduce((a, b) => a + b, 0) / widths.length, count: widths.length };
  }

  /**
   * Blur radius (Gaussian sigma of the point-spread function, in pixels), from sub-pixel edge-spread profiles:
   * at strong clean edges the brightness is sampled across the edge (along the gradient), normalised, and the
   * distance between the 20% and 80% crossings is converted to sigma (a Gaussian edge has 1.683 sigma there).
   * The softness every sampled edge has anyway (pixel aperture) is removed. Returns {sigma, raw, count}.
   */
  function psfSigma(y, w, h, sob) {
    const thr = Math.max(0.12, percentile(sob.mag, 0.96, 7));
    const sig = [];
    const S = 13, STEP = 0.5; // samples -6..+6 px
    const prof = new Float32Array(S * 2 + 1);
    const sample = (x, yy) => {
      if (x < 0 || yy < 0 || x > w - 1.001 || yy > h - 1.001) return NaN;
      const x0 = Math.floor(x), y0 = Math.floor(yy), fx = x - x0, fy = yy - y0, i = y0 * w + x0;
      return (y[i] * (1 - fx) + y[i + 1] * fx) * (1 - fy) + (y[i + w] * (1 - fx) + y[i + w + 1] * fx) * fy;
    };
    for (let r = 8; r < h - 8; r += 1) {
      for (let c = 8; c < w - 8; c += 1) {
        const i = r * w + c, m = sob.mag[i];
        if (m < thr) continue;
        const gx = sob.gx[i], gy = sob.gy[i], gl = Math.hypot(gx, gy);
        const nx = gx / gl, ny = gy / gl;
        // non-maximum suppression along the gradient
        const m1 = sob.mag[Math.round(r + ny) * w + Math.round(c + nx)], m2 = sob.mag[Math.round(r - ny) * w + Math.round(c - nx)];
        if (m < m1 || m < m2) continue;
        let ok = true;
        for (let k = -S; k <= S; k++) { const v = sample(c + nx * k * STEP, r + ny * k * STEP); if (v !== v) { ok = false; break; } prof[k + S] = v; }
        if (!ok) continue;
        const lo = (prof[0] + prof[1] + prof[2]) / 3, hi = (prof[2 * S] + prof[2 * S - 1] + prof[2 * S - 2]) / 3;
        const amp = hi - lo;
        if (amp < 0.08) continue;
        // the plateaus must be flat (an isolated edge, not a thin line or texture)
        const flat = Math.max(Math.abs(prof[0] - prof[2]), Math.abs(prof[2 * S] - prof[2 * S - 2]));
        if (flat > 0.12 * amp) continue;
        // monotonic check + crossings
        let x20 = null, x80 = null, mono = true;
        for (let k = 1; k <= 2 * S; k++) {
          const a = (prof[k - 1] - lo) / amp, b = (prof[k] - lo) / amp;
          if (b < a - 0.06) { mono = false; break; }
          if (x20 === null && a < 0.2 && b >= 0.2) x20 = (k - 1 + (0.2 - a) / (b - a)) * STEP;
          if (x80 === null && a < 0.8 && b >= 0.8) x80 = (k - 1 + (0.8 - a) / (b - a)) * STEP;
        }
        if (!mono || x20 === null || x80 === null) continue;
        sig.push((x80 - x20) / 1.683);
      }
    }
    if (sig.length < 15) return { sigma: null, raw: null, count: sig.length };
    sig.sort((a, b) => a - b);
    const raw = sig[Math.floor(sig.length * 0.4)];
    const base = 0.48; // what a perfectly sharp, correctly sampled edge measures (calibrated on synthetic edges)
    return { sigma: Math.sqrt(Math.max(0, raw * raw - base * base)), raw: raw, count: sig.length };
  }

  /** JPEG 8x8 blockiness ratio (>1.15 means visible block edges). */
  function blockiness(y, w, h) {
    let onB = 0, offB = 0, nOn = 0, nOff = 0;
    for (let r = 0; r < h; r++) {
      for (let c = 1; c < w; c++) {
        const d = Math.abs(y[r * w + c] - y[r * w + c - 1]);
        if (c % 8 === 0) { onB += d; nOn++; } else { offB += d; nOff++; }
      }
    }
    for (let r = 1; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const d = Math.abs(y[r * w + c] - y[(r - 1) * w + c]);
        if (r % 8 === 0) { onB += d; nOn++; } else { offB += d; nOff++; }
      }
    }
    return (onB / Math.max(1, nOn)) / (offB / Math.max(1, nOff) + 1e-9);
  }

  /** Text likelihood: dense, alternating, high-contrast strokes in small blocks. Returns block map. */
  function textMap(y, w, h, mag) {
    const B = 12;
    const bw = Math.ceil(w / B), bh = Math.ceil(h / B);
    const score = new Float32Array(bw * bh);
    for (let by = 0; by < bh; by++) {
      for (let bx = 0; bx < bw; bx++) {
        let flips = 0, strong = 0, lo = 1, hi = 0, n = 0;
        for (let r = by * B; r < Math.min(h, by * B + B); r++) {
          let prev = 0;
          for (let c = bx * B + 1; c < Math.min(w, bx * B + B); c++) {
            const d = y[r * w + c] - y[r * w + c - 1];
            if (Math.abs(d) > 0.04) { const s = d > 0 ? 1 : -1; if (prev && s !== prev) flips++; prev = s; }
            const v = y[r * w + c]; if (v < lo) lo = v; if (v > hi) hi = v;
            if (mag[r * w + c] > 0.35) strong++;
            n++;
          }
        }
        const contrast = hi - lo;
        score[by * bw + bx] = contrast > 0.18 ? Math.min(1, (flips / B) * 0.35) * Math.min(1, strong / (n * 0.12 + 1)) : 0;
      }
    }
    // smooth horizontally (text lines are horizontal runs)
    const sm = new Float32Array(bw * bh);
    for (let by = 0; by < bh; by++) for (let bx = 0; bx < bw; bx++) {
      let s = 0, c = 0;
      for (let k = -2; k <= 2; k++) { const x = bx + k; if (x >= 0 && x < bw) { s += score[by * bw + x]; c++; } }
      sm[by * bw + bx] = Math.min(score[by * bw + bx], s / c * 1.6);
    }
    let hot = 0;
    for (let i = 0; i < sm.length; i++) if (sm[i] > 0.35) hot++;
    return { block: B, bw: bw, bh: bh, score: sm, hotBlocks: hot, likely: hot >= 6 };
  }

  function colorStats(rgb, n) {
    let r = 0, g = 0, b = 0, sat = 0, lo = 1, hi = 0;
    const hist = new Uint32Array(64);
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const R = rgb[j], G = rgb[j + 1], B = rgb[j + 2];
      r += R; g += G; b += B;
      const mx = Math.max(R, G, B), mn = Math.min(R, G, B);
      sat += mx > 0 ? (mx - mn) / mx : 0;
      const yv = 0.299 * R + 0.587 * G + 0.114 * B;
      if (yv < lo) lo = yv; if (yv > hi) hi = yv;
      hist[Math.min(63, Math.floor(yv * 64))]++;
    }
    r /= n; g /= n; b /= n;
    const avg = (r + g + b) / 3;
    let cast = 'neutral';
    if (r - avg > 0.04 && r > b) cast = 'warm / yellow-orange';
    else if (b - avg > 0.04) cast = 'cool / blue';
    else if (g - avg > 0.04) cast = 'green';
    let used = 0; for (let i = 0; i < 64; i++) if (hist[i] > n * 0.001) used++;
    return { mean: [r, g, b], saturation: sat / n, range: [lo, hi], cast: cast, tonalBins: used, hist: hist };
  }

  /**
   * Run the full scan. log(text, kind) streams console lines; stage(i, state) updates the stage list;
   * maps are delivered through onMap(name, ImageData).
   */
  async function scan(img, cb) {
    const t0 = performance.now();
    const w = img.w, h = img.h, n = w * h;
    const log = cb.log, stage = cb.stage;
    const res = { w: w, h: h };

    stage(0, 'run');
    log('Reading file header (' + img.fileType + ', ' + fmtBytes(img.fileSize) + ')');
    await yieldNow();
    res.jpeg = img.fileType === 'image/jpeg' ? jpegInfo(img.buffer) : null;
    if (res.jpeg && res.jpeg.quality) log('JPEG quantisation tables found -> estimated quality ' + res.jpeg.quality + '/100' + (res.jpeg.subsampling ? ', chroma ' + res.jpeg.subsampling : ''));
    else if (img.fileType === 'image/jpeg') log('JPEG without readable quantisation tables');
    else log('Lossless / non-JPEG source (' + img.fileType + ')');
    log('Decoded ' + w + ' x ' + h + ' = ' + n.toLocaleString() + ' pixels, ' + (n * 3).toLocaleString() + ' colour samples');
    stage(0, 'done');

    stage(1, 'run');
    res.cls = classify(w, h);
    const g = gcd(w, h);
    log('Pixel grid: ' + w + ' x ' + h + '  aspect ' + (w / g) + ':' + (h / g) + '  (' + res.cls.mp.toFixed(2) + ' MP)');
    log('Resolution class: ' + res.cls.label, 'hi');
    stage(1, 'done');

    stage(2, 'run');
    log('Building luminance plane + Sobel gradient field (' + (n * 2).toLocaleString() + ' kernel evaluations)');
    await yieldNow();
    const y = luminance(img.rgb, n);
    const sob = sobel(y, w, h);
    res.lum = y; res.sobel = sob;
    cb.onMap && cb.onMap('edges', heat(sob.mag, w, h, percentile(sob.mag, 0.99, 5) || 1, 'edge'));
    const edgeThr = percentile(sob.mag, 0.85, 3);
    let edgePx = 0; for (let i = 0; i < n; i++) if (sob.mag[i] > 0.25) edgePx++;
    res.edgeDensity = edgePx / n;
    log('Edge pixels: ' + (res.edgeDensity * 100).toFixed(1) + '% of the frame');
    stage(2, 'done');

    stage(3, 'run');
    await yieldNow();
    const ns = noiseEstimate(y, w, h, sob.mag, edgeThr);
    res.noise = ns.sigma;
    cb.onMap && cb.onMap('noise', heat(gaussLite(ns.map, w, h), w, h, percentile(ns.map, 0.98, 5) || 1, 'noise'));
    log('Sensor / compression noise: sigma = ' + ns.sigma.toFixed(2) + ' (0-255 scale) -> ' + (ns.sigma < 1.5 ? 'clean' : ns.sigma < 3.5 ? 'light noise' : ns.sigma < 7 ? 'noticeable noise' : 'heavy noise'));
    res.blockiness = blockiness(y, w, h);
    log('8x8 JPEG block-edge ratio: ' + res.blockiness.toFixed(3) + (res.blockiness > 1.15 ? ' -> visible compression blocks' : ' -> no strong blocking'));
    stage(3, 'done');

    stage(4, 'run');
    await yieldNow();
    const ew = edgeWidth(y, w, h, sob);
    res.edgeWidth = ew.width;
    const SHARP_W = 3; // typical 10-90 extrema width of a crisp, correctly-sampled edge
    if (ew.width) {
      res.detailFactor = Math.min(1, SHARP_W / ew.width);
      res.effectiveP = Math.round(res.cls.p * res.detailFactor);
      log('Measured ' + ew.count.toLocaleString() + ' edge profiles, median width ' + ew.width.toFixed(1) + ' px');
      log('Real detail level ~ ' + res.effectiveP + 'p worth of sharpness (pixel grid says ' + res.cls.p + 'p)', 'hi');
    } else {
      res.detailFactor = 1; res.effectiveP = res.cls.p;
      log('Too few clean edges to measure blur precisely');
    }
    const psf = psfSigma(y, w, h, sob);
    res.blurSigma = psf.sigma; res.psfCount = psf.count;
    if (psf.sigma != null) {
      log('Edge-spread analysis: ' + psf.count.toLocaleString() + ' sub-pixel profiles -> point-spread function ~ Gaussian, blur radius sigma = ' + psf.sigma.toFixed(2) + ' px', 'hi');
      res.blurLevel = psf.sigma <= 0.45 ? 'sharp' : psf.sigma <= 0.9 ? 'slightly soft' : psf.sigma <= 1.6 ? 'blurry' : 'very blurry';
    } else {
      res.blurLevel = !ew.width ? 'unknown' : ew.width <= 3.5 ? 'sharp' : ew.width <= 4.5 ? 'slightly soft' : ew.width <= 6.5 ? 'blurry' : 'very blurry';
    }
    // deblur plan: the network removes roughly 0.6 px of blur itself; the rest is deconvolved afterwards
    const bs = psf.sigma != null ? psf.sigma : Math.max(0, (ew.width || 3) - 3) * 0.35;
    res.deblurSigma = Math.max(0.35, Math.min(1.4, 0.35 + 0.6 * bs));
    stage(4, 'done');

    stage(5, 'run');
    await yieldNow();
    res.color = colorStats(img.rgb, n);
    log('Colour: mean RGB (' + res.color.mean.map(v => Math.round(v * 255)).join(', ') + '), cast ' + res.color.cast + ', ' + res.color.tonalBins + '/64 tonal levels in use');
    stage(5, 'done');

    stage(6, 'run');
    await yieldNow();
    res.text = textMap(y, w, h, sob.mag);
    cb.onMap && cb.onMap('text', textHeat(res.text, w, h));
    log(res.text.likely ? 'Text-like stroke patterns found in ' + res.text.hotBlocks + ' regions' : 'No strong text patterns detected', res.text.likely ? 'hi' : '');
    stage(6, 'done');

    stage(7, 'run');
    await yieldNow();
    res.faces = [];
    if (cb.faces) {
      try { res.faces = await cb.faces(log) || []; }
      catch (e) { log('Face analysis skipped: ' + e.message, 'warn'); res.faces = []; }
    }
    stage(7, 'done');

    stage(8, 'run');
    // recommended denoise strength for the network (0 = keep grain, 1 = strong cleanup)
    // blurry sources have no fine texture worth keeping, so grain is all that would be enlarged: clean harder
    let dn = 0.4;
    if (res.blurSigma != null) dn += 0.6 * Math.max(0, Math.min(1, (res.blurSigma - 0.3) / 0.6));
    if (res.noise > 1.5) dn += (res.noise - 1.5) * 0.06;
    if (res.jpeg && res.jpeg.quality && res.jpeg.quality < 90) dn += (90 - res.jpeg.quality) * 0.008;
    if (res.blockiness > 1.15) dn += 0.1;
    res.denoise = Math.max(0.25, Math.min(1, dn));
    res.options = options(w, h);
    log('Recommended AI denoise strength: ' + Math.round(res.denoise * 100) + '%');
    if (cb.benchmark) {
      log('Benchmarking upscaling engine on this device...');
      res.speed = await cb.benchmark();
      log('Engine speed: ' + Math.round(res.speed).toLocaleString() + ' network-pixels / second', 'hi');
    }
    log('Restoration plan: denoise ' + Math.round(res.denoise * 100) + '%' + (res.blurSigma != null ? ', blur radius ' + res.blurSigma.toFixed(2) + ' px (deconvolution is measured again after the network)' : '') +
      (res.faces.length ? ', face restoration for ' + res.faces.length + ' face' + (res.faces.length > 1 ? 's' : '') : ', no faces to rebuild'), 'hi');
    stage(8, 'done');
    res.ms = performance.now() - t0;
    log('Scan complete in ' + (res.ms / 1000).toFixed(1) + ' s', 'ok');
    return res;
  }

  function gaussLite(m, w, h) { return R().gaussPlane(m, w, h, 1.5); }

  function heat(m, w, h, maxv, kind) {
    const id = new ImageData(w, h);
    const d = id.data;
    for (let i = 0; i < w * h; i++) {
      const v = Math.min(1, m[i] / maxv);
      let r, g, b;
      if (kind === 'edge') { r = v * 80; g = v * 255; b = v * 255; }
      else { r = v * 255; g = v * v * 200; b = (1 - v) * 60 * v; }
      d[i * 4] = r; d[i * 4 + 1] = g; d[i * 4 + 2] = b; d[i * 4 + 3] = 40 + v * 215;
    }
    return id;
  }
  function textHeat(t, w, h) {
    const id = new ImageData(w, h);
    const d = id.data;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const v = t.score[Math.floor(y / t.block) * t.bw + Math.floor(x / t.block)];
      const i = (y * w + x) * 4;
      d[i] = 255; d[i + 1] = 60 + 140 * v; d[i + 2] = 255 * (1 - v); d[i + 3] = v > 0.35 ? 170 : v * 120;
    }
    return id;
  }

  function gcd(a, b) { return b ? gcd(b, a % b) : a; }
  function fmtBytes(n) { return n > 1048576 ? (n / 1048576).toFixed(2) + ' MB' : (n / 1024).toFixed(1) + ' KB'; }

  window.UnblurifyAnalyze = { scan: scan, classify: classify, options: options, jpegInfo: jpegInfo, luminance: luminance, sobel: sobel, percentile: percentile, noiseEstimate: noiseEstimate, edgeWidth: edgeWidth, psfSigma: psfSigma, fmtBytes: fmtBytes };
})();
