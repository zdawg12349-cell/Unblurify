/* Unblurify - text reconstruction.
 * The user draws a box around blurry text and types what it says. We then:
 *  1. separate text from background inside the box (2-colour k-means + border test),
 *  2. find the font / weight / slant / angle / size / line spacing / blur that best reproduces the blurry
 *     original when rendered and blurred (normalised cross-correlation search),
 *  3. solve for the true text + background colours by regression against the fitted model,
 *  4. at the output resolution: erase the old blurry letters (push-pull inpainting) and draw razor-sharp text.
 */
(function () {
  'use strict';

  const SYSTEM_FONTS = ['Arial', 'Helvetica', 'Impact', 'Verdana', 'Tahoma', 'Trebuchet MS', 'Segoe UI', 'Georgia', 'Times New Roman', 'Courier New', 'Comic Sans MS', 'Arial Black'];
  const REF = 100; // reference font size for layout

  let fontList = null;
  function availableFonts() {
    if (fontList) return fontList;
    const list = (window.UNBLURIFY_FONTS || []).map(f => Object.assign({}, f));
    for (const f of SYSTEM_FONTS) if (systemFontExists(f)) list.push({ family: f, weights: f === 'Impact' || f === 'Arial Black' ? [400] : [400, 700], category: 'system', bundled: false });
    fontList = list;
    return list;
  }
  function systemFontExists(name) {
    const c = document.createElement('canvas').getContext('2d');
    const s = 'mmmmmmmmmmlli1WQ@#';
    const res = [];
    for (const base of ['monospace', 'serif', 'sans-serif']) {
      c.font = '72px ' + base; const bw = c.measureText(s).width;
      c.font = '72px "' + name + '", ' + base; const w = c.measureText(s).width;
      res.push(Math.abs(w - bw) > 0.5);
    }
    return res.some(Boolean);
  }
  async function loadFonts() {
    const fams = (window.UNBLURIFY_FONTS || []);
    const jobs = [];
    for (const f of fams) for (const w of f.weights) jobs.push(document.fonts.load(w + ' ' + REF + 'px "' + f.family + '"', 'AaBb'));
    try { await Promise.all(jobs); } catch (e) { /* ignore */ }
  }

  const HAS_SPACING = 'letterSpacing' in CanvasRenderingContext2D.prototype;
  function setFont(ctx, p) {
    ctx.font = fontString(p, REF);
    if (HAS_SPACING) ctx.letterSpacing = ((p.spacing || 0) * REF).toFixed(2) + 'px';
  }
  function fontString(p, size) {
    return (p.italic ? 'italic ' : '') + p.weight + ' ' + size + 'px "' + p.family + '", sans-serif';
  }

  const measureCtx = document.createElement('canvas').getContext('2d');

  /** Lay out lines in font space (REF px). Returns per-line origin offsets and the block's ink box. */
  function layout(p, lines) {
    setFont(measureCtx, p);
    const L = [];
    let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
    for (let i = 0; i < lines.length; i++) {
      const m = measureCtx.measureText(lines[i] || ' ');
      const l = -m.actualBoundingBoxLeft, r = m.actualBoundingBoxRight;
      const t = -m.actualBoundingBoxAscent, b = m.actualBoundingBoxDescent;
      const base = i * p.lineHeight * REF;
      let ox = 0;
      if (p.align === 'center') ox = -(l + r) / 2; else if (p.align === 'right') ox = -r; else ox = -l;
      L.push({ text: lines[i], ox: ox, oy: base });
      bx0 = Math.min(bx0, l + ox); bx1 = Math.max(bx1, r + ox);
      by0 = Math.min(by0, t + base); by1 = Math.max(by1, b + base);
    }
    return { lines: L, ink: { x0: bx0, y0: by0, x1: bx1, y1: by1 } };
  }

  /**
   * Render coverage (0..1) into a canvas representing original-image rect (rx0, ry0, rw, rh) at scale k.
   * p.box = target ink box in original image coordinates {x0,y0,x1,y1}; p.angle in degrees.
   */
  const renderCanvas = document.createElement('canvas');
  function renderCoverage(p, lines, rx0, ry0, rw, rh, k) {
    const cw = Math.max(1, Math.round(rw * k)), ch = Math.max(1, Math.round(rh * k));
    renderCanvas.width = cw; renderCanvas.height = ch;
    const ctx = renderCanvas.getContext('2d', { willReadFrequently: true });
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, cw, ch);
    const lay = layout(p, lines);
    const ink = lay.ink;
    const iw = Math.max(1e-3, ink.x1 - ink.x0), ih = Math.max(1e-3, ink.y1 - ink.y0);
    const bw = p.box.x1 - p.box.x0, bh = p.box.y1 - p.box.y0;
    const cx = (p.box.x0 + p.box.x1) / 2, cy = (p.box.y0 + p.box.y1) / 2;
    ctx.setTransform(k, 0, 0, k, -rx0 * k, -ry0 * k);
    ctx.translate(cx, cy);
    ctx.rotate((p.angle || 0) * Math.PI / 180);
    ctx.scale(bw / iw, bh / ih);
    ctx.translate(-(ink.x0 + ink.x1) / 2, -(ink.y0 + ink.y1) / 2);
    setFont(ctx, p);
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#fff';
    for (const l of lay.lines) ctx.fillText(l.text, l.ox, l.oy);
    const d = ctx.getImageData(0, 0, cw, ch).data;
    const cov = new Float32Array(cw * ch);
    for (let i = 0; i < cw * ch; i++) cov[i] = d[i * 4] / 255;
    return { cov: cov, w: cw, h: ch };
  }

  /** Draw the matched text straight onto a 2D context whose pixels = original coords * k (for previews). */
  function drawPreview(ctx, p, k, color) {
    const lay = layout(p, p.lines);
    const ink = lay.ink;
    const iw = Math.max(1e-3, ink.x1 - ink.x0), ih = Math.max(1e-3, ink.y1 - ink.y0);
    const bw = p.box.x1 - p.box.x0, bh = p.box.y1 - p.box.y0;
    ctx.save();
    ctx.setTransform(k, 0, 0, k, 0, 0);
    ctx.translate((p.box.x0 + p.box.x1) / 2, (p.box.y0 + p.box.y1) / 2);
    ctx.rotate((p.angle || 0) * Math.PI / 180);
    ctx.scale(bw / iw, bh / ih);
    ctx.translate(-(ink.x0 + ink.x1) / 2, -(ink.y0 + ink.y1) / 2);
    setFont(ctx, p);
    ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
    ctx.fillStyle = color;
    for (const l of lay.lines) ctx.fillText(l.text, l.ox, l.oy);
    ctx.restore();
  }

  function downsample(cov, cw, ch, k, w, h) {
    const out = new Float32Array(w * h);
    const sy = ch / h, sx = cw / w;
    for (let y = 0; y < h; y++) {
      const y0 = Math.floor(y * sy), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
      for (let x = 0; x < w; x++) {
        const x0 = Math.floor(x * sx), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx));
        let s = 0, n = 0;
        for (let yy = y0; yy < Math.min(ch, y1); yy++) for (let xx = x0; xx < Math.min(cw, x1); xx++) { s += cov[yy * cw + xx]; n++; }
        out[y * w + x] = n ? s / n : 0;
      }
    }
    return out;
  }

  function ncc(a, b) {
    const n = a.length;
    let ma = 0, mb = 0;
    for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    let sab = 0, saa = 0, sbb = 0;
    for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
    return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : 0;
  }

  /** Extract region + separate text/background. */
  function analyseRegion(src, box) {
    const W = src.w, H = src.h;
    const bx0 = Math.max(0, Math.floor(box.x)), by0 = Math.max(0, Math.floor(box.y));
    const bx1 = Math.min(W, Math.ceil(box.x + box.w)), by1 = Math.min(H, Math.ceil(box.y + box.h));
    const pad = Math.max(4, Math.round(Math.min(bx1 - bx0, by1 - by0) * 0.12));
    const rx0 = Math.max(0, bx0 - pad), ry0 = Math.max(0, by0 - pad);
    const rx1 = Math.min(W, bx1 + pad), ry1 = Math.min(H, by1 + pad);
    const rw = rx1 - rx0, rh = ry1 - ry0;
    const rgb = new Float32Array(rw * rh * 3);
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) for (let c = 0; c < 3; c++) rgb[(y * rw + x) * 3 + c] = src.rgb[((ry0 + y) * W + rx0 + x) * 3 + c];
    const inBox = (x, y) => x + rx0 >= bx0 && x + rx0 < bx1 && y + ry0 >= by0 && y + ry0 < by1;
    // k-means (2) on box pixels, init by darkest/brightest
    let lo = null, hi = null, ly = 9, hy = -9;
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) if (inBox(x, y)) {
      const i = (y * rw + x) * 3, l = 0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2];
      if (l < ly) { ly = l; lo = [rgb[i], rgb[i + 1], rgb[i + 2]]; }
      if (l > hy) { hy = l; hi = [rgb[i], rgb[i + 1], rgb[i + 2]]; }
    }
    if (!lo) return null;
    let C = [lo, hi];
    const assign = new Int8Array(rw * rh).fill(-1);
    for (let it = 0; it < 12; it++) {
      const s = [[0, 0, 0, 0], [0, 0, 0, 0]];
      for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) if (inBox(x, y)) {
        const i = (y * rw + x) * 3;
        let best = 0, bd = 1e9;
        for (let k = 0; k < 2; k++) { const d = (rgb[i] - C[k][0]) ** 2 + (rgb[i + 1] - C[k][1]) ** 2 + (rgb[i + 2] - C[k][2]) ** 2; if (d < bd) { bd = d; best = k; } }
        assign[y * rw + x] = best;
        s[best][0] += rgb[i]; s[best][1] += rgb[i + 1]; s[best][2] += rgb[i + 2]; s[best][3]++;
      }
      C = s.map((v, k) => v[3] ? [v[0] / v[3], v[1] / v[3], v[2] / v[3]] : C[k]);
    }
    // the background touches the box border more
    const border = [0, 0], count = [0, 0];
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) {
      const a = assign[y * rw + x]; if (a < 0) continue;
      count[a]++;
      const X = x + rx0, Y = y + ry0;
      if (X - bx0 < 2 || bx1 - 1 - X < 2 || Y - by0 < 2 || by1 - 1 - Y < 2) border[a]++;
    }
    const fr = [border[0] / Math.max(1, count[0]), border[1] / Math.max(1, count[1])];
    let textK = fr[0] < fr[1] ? 0 : 1;
    if (Math.abs(fr[0] - fr[1]) < 0.02) textK = count[0] < count[1] ? 0 : 1;
    const fg = C[textK], bg = C[1 - textK];
    const ax = [fg[0] - bg[0], fg[1] - bg[1], fg[2] - bg[2]];
    const al = ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2];
    // projection -> raw coverage
    const T = new Float32Array(rw * rh);
    for (let i = 0; i < rw * rh; i++) {
      const p = i * 3;
      T[i] = al > 1e-6 ? ((rgb[p] - bg[0]) * ax[0] + (rgb[p + 1] - bg[1]) * ax[1] + (rgb[p + 2] - bg[2]) * ax[2]) / al : 0;
    }
    // robust normalisation inside the box
    const vals = [];
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) if (inBox(x, y)) vals.push(T[y * rw + x]);
    vals.sort((a, b) => a - b);
    const p5 = vals[Math.floor(vals.length * 0.05)], p97 = vals[Math.floor(vals.length * 0.97)];
    const Tn = new Float32Array(rw * rh);
    for (let i = 0; i < rw * rh; i++) Tn[i] = Math.max(0, Math.min(1, (T[i] - p5) / Math.max(1e-3, p97 - p5)));
    // ink bounding box (thresholded inside the user box)
    let ix0 = 1e9, iy0 = 1e9, ix1 = -1, iy1 = -1;
    const colSum = new Float32Array(rw), rowSum = new Float32Array(rh);
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) if (inBox(x, y) && Tn[y * rw + x] > 0.45) { colSum[x]++; rowSum[y]++; }
    for (let x = 0; x < rw; x++) if (colSum[x] > 0) { ix0 = Math.min(ix0, x); ix1 = Math.max(ix1, x); }
    for (let y = 0; y < rh; y++) if (rowSum[y] > 0) { iy0 = Math.min(iy0, y); iy1 = Math.max(iy1, y); }
    if (ix1 < 0) return null;
    // principal axis of the ink -> text angle (for single lines)
    let sw = 0, mx = 0, my = 0;
    for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) { const v = inBox(x, y) ? Tn[y * rw + x] : 0; if (v > 0.3) { sw += v; mx += v * x; my += v * y; } }
    let cxx = 0, cyy = 0, cxy = 0;
    if (sw > 0) {
      mx /= sw; my /= sw;
      for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) { const v = inBox(x, y) ? Tn[y * rw + x] : 0; if (v > 0.3) { cxx += v * (x - mx) ** 2; cyy += v * (y - my) ** 2; cxy += v * (x - mx) * (y - my); } }
    }
    const pca = 0.5 * Math.atan2(2 * cxy, cxx - cyy) * 180 / Math.PI;
    return {
      pcaAngle: pca,
      rx0: rx0, ry0: ry0, rw: rw, rh: rh, bx0: bx0, by0: by0, bx1: bx1, by1: by1,
      rgb: rgb, T: Tn, fg0: fg, bg0: bg, contrast: Math.sqrt(al),
      ink: { x0: rx0 + ix0, y0: ry0 + iy0, x1: rx0 + ix1 + 1, y1: ry0 + iy1 + 1 }
    };
  }

  /** Unrotated text block whose rotation by `ang` degrees has the given axis-aligned bounding box. */
  function boxForAngle(ink, ang) {
    const cx = (ink.x0 + ink.x1) / 2, cy = (ink.y0 + ink.y1) / 2;
    const W = ink.x1 - ink.x0, H = ink.y1 - ink.y0;
    const t = Math.abs(ang) * Math.PI / 180, cs = Math.cos(t), sn = Math.sin(t), den = cs * cs - sn * sn;
    let w = (W * cs - H * sn) / den, h = (H * cs - W * sn) / den;
    w = Math.max(W * 0.5, w); h = Math.max(H * 0.2, h);
    return { x0: cx - w / 2, x1: cx + w / 2, y0: cy - h / 2, y1: cy + h / 2 };
  }

  function predict(p, lines, A) {
    const k = Math.max(2, Math.min(5, Math.floor(1400 / Math.max(A.rw, A.rh))));
    const r = renderCoverage(p, lines, A.rx0, A.ry0, A.rw, A.rh, k);
    let lr = downsample(r.cov, r.w, r.h, k, A.rw, A.rh);
    if (p.sigma > 0.05) lr = window.UnblurifyResample.gaussPlane(lr, A.rw, A.rh, p.sigma);
    return lr;
  }

  function cleanLines(text, caps) {
    let lines = String(text || '').split(/\r?\n/).map(s => s.replace(/\s+$/, '')).filter(s => s.length);
    if (caps) lines = lines.map(s => s.toUpperCase());
    return lines;
  }

  /**
   * Find the best rendering parameters for the text in a box.
   * spec: {x,y,w,h,text, font:'auto'|family, weight:'auto'|number, italic:'auto'|bool, angle:'auto'|deg, align:'auto'|..., color:'auto'|'#rrggbb'}
   */
  async function match(src, spec, onStep) {
    const lines = cleanLines(spec.text, spec.caps);
    if (!lines.length) return { ok: false, reason: 'Type what the text says first.' };
    const A = analyseRegion(src, spec);
    if (!A) return { ok: false, reason: 'Could not find any letters inside this box.' };
    await loadFonts();
    const fonts = availableFonts();
    const T = A.T;
    // initial blur guess from the ink edge softness
    const base = { box: Object.assign({}, A.ink), angle: 0, lineHeight: 1.18, align: 'center', sigma: 1.0, spacing: 0 };
    if (spec.align && spec.align !== 'auto') base.align = spec.align;
    if (spec.angle !== 'auto' && spec.angle !== undefined && spec.angle !== '') base.angle = +spec.angle || 0;
    // blur normally expands the thresholded ink box a little: shrink it by ~0.5 px
    base.box.x0 += 0.5; base.box.y0 += 0.5; base.box.x1 -= 0.5; base.box.y1 -= 0.5;
    A.ink0 = Object.assign({}, base.box);
    const angleAuto = spec.angle === 'auto' || spec.angle === undefined || spec.angle === '';
    if (angleAuto && lines.length === 1 && Math.abs(A.pcaAngle) > 0.7) base.angle = Math.max(-15, Math.min(15, A.pcaAngle));
    base.box = boxForAngle(A.ink0, base.angle);

    const cands = [];
    const famList = spec.font && spec.font !== 'auto' ? fonts.filter(f => f.family === spec.font) : fonts;
    const famUse = famList.length ? famList : [{ family: spec.font, weights: [400, 700] }];
    for (const f of famUse) {
      const ws = spec.weight && spec.weight !== 'auto' ? [+spec.weight] : f.weights;
      for (const wt of ws) {
        const italics = spec.italic === true ? [true] : [false];
        for (const it of italics) cands.push(Object.assign({}, base, { family: f.family, weight: wt, italic: it }));
      }
    }
    let scored = [];
    let step = 0;
    for (const c of cands) {
      let bs = -2, bsg = 1;
      for (const sg of [0.8, 1.4, 2.0]) { c.sigma = sg; const v = ncc(predict(c, lines, A), T); if (v > bs) { bs = v; bsg = sg; } }
      c.sigma = bsg; c.score = bs;
      scored.push(c);
      if (++step % 6 === 0) { if (onStep) onStep('font ' + step + '/' + cands.length); await new Promise(r => setTimeout(r, 0)); }
    }
    scored.sort((a, b) => b.score - a.score);
    // try italic on the top candidates (if allowed)
    if (spec.italic === 'auto' || spec.italic === undefined) {
      for (const c of scored.slice(0, 3)) {
        const ci = Object.assign({}, c, { italic: true });
        ci.score = ncc(predict(ci, lines, A), T);
        scored.push(ci);
      }
      scored.sort((a, b) => b.score - a.score);
    }
    // refine top few candidates with coordinate descent over geometry + blur
    const finals = [];
    for (const c0 of scored.slice(0, 6)) {
      finals.push(await refine(c0, lines, A, spec, onStep));
    }
    finals.sort((a, b) => b.score - a.score);
    const best = finals[0];
    const seen = new Set();
    best.ranking = finals.concat(scored).filter(c => { const k = c.family + '|' + c.weight + '|' + c.italic; if (seen.has(k)) return false; seen.add(k); return true; })
      .slice(0, 8).map(c => ({ family: c.family, weight: c.weight, italic: c.italic, score: c.score }));
    // colours: regression of observed pixels on the fitted (blurred) coverage
    const P = predict(best, lines, A);
    const col = regressColours(A, P);
    best.fg = spec.color && spec.color !== 'auto' ? hexToRgb(spec.color) : col.fg;
    best.bg = col.bg;
    best.lines = lines;
    best.region = { rx0: A.rx0, ry0: A.ry0, rw: A.rw, rh: A.rh, bx0: A.bx0, by0: A.by0, bx1: A.bx1, by1: A.by1 };
    best.T = A.T;
    best.ok = true;
    best.confidence = Math.max(0, Math.min(1, (best.score - 0.4) / 0.55));
    best.sizePx = (best.box.y1 - best.box.y0) / Math.max(1, lines.length);
    return best;
  }

  async function refine(c0, lines, A, spec, onStep) {
    let best = Object.assign({}, c0, { box: Object.assign({}, c0.box) });
    best.score = ncc(predict(best, lines, A), A.T);
    const tryP = (p) => { const s = ncc(predict(p, lines, A), A.T); if (s > best.score + 1e-5) { p.score = s; best = p; return true; } return false; };
    const clone = (o) => Object.assign({}, o, { box: Object.assign({}, o.box) });
    const angleFree = spec.angle === 'auto' || spec.angle === undefined || spec.angle === '';
    const alignFree = (spec.align === 'auto' || !spec.align) && lines.length > 1;
    for (const sg of [0.5, 0.8, 1.3, 1.8, 2.5, 3.2]) tryP(Object.assign(clone(best), { sigma: sg }));
    if (alignFree) for (const al of ['left', 'center', 'right']) tryP(Object.assign(clone(best), { align: al }));
    if (lines.length > 1) for (const lh of [0.95, 1.05, 1.12, 1.25, 1.35, 1.5]) tryP(Object.assign(clone(best), { lineHeight: lh }));
    if (angleFree) {
      const a0 = best.angle, list = [];
      if (lines.length === 1) for (let d = -4; d <= 4; d += 1) list.push(a0 + d); else for (let a = -8; a <= 8; a += 2) list.push(a);
      for (const a of list) if (Math.abs(a) <= 20 && a !== a0) tryP(Object.assign(clone(best), { angle: a, box: boxForAngle(A.ink0, a) }));
    }
    if (HAS_SPACING) for (const sp of [-0.06, -0.03, 0.03, 0.06, 0.1, 0.15]) tryP(Object.assign(clone(best), { spacing: sp }));
    const steps = [1, 0.5, 0.5, 0.25, 0.25, 0.125, 0.125];
    for (let round = 0; round < steps.length; round++) {
      let improved = false;
      const st = steps[round];
      // edges of the box
      for (const key of ['x0', 'x1', 'y0', 'y1']) for (const d of [-st, st]) {
        const p = clone(best); p.box[key] += d; if (tryP(p)) improved = true;
      }
      // translate
      for (const [dx, dy] of [[st, 0], [-st, 0], [0, st], [0, -st]]) {
        const p = clone(best); p.box.x0 += dx; p.box.x1 += dx; p.box.y0 += dy; p.box.y1 += dy; if (tryP(p)) improved = true;
      }
      if (angleFree) for (const d of [-st / 2, st / 2]) { const p = clone(best); p.angle += d; if (tryP(p)) improved = true; }
      for (const d of [-0.25, 0.25]) { const p = clone(best); p.sigma = Math.max(0.2, p.sigma + d); if (tryP(p)) improved = true; }
      if (lines.length > 1) for (const d of [-0.03, 0.03]) { const p = clone(best); p.lineHeight += d; if (tryP(p)) improved = true; }
      if (HAS_SPACING) for (const d of [-0.015, 0.015]) { const p = clone(best); p.spacing += d; if (tryP(p)) improved = true; }
      if (onStep) onStep('refining ' + best.family + ' (' + Math.round(best.score * 100) + '%)');
      await new Promise(r => setTimeout(r, 0));
      if (!improved && round > 2) break;
    }
    return best;
  }

  function regressColours(A, P) {
    // least squares: I = bg + (fg-bg) * P  per channel, over the region
    const n = A.rw * A.rh;
    let sp = 0, spp = 0;
    for (let i = 0; i < n; i++) { sp += P[i]; spp += P[i] * P[i]; }
    const fg = [0, 0, 0], bg = [0, 0, 0];
    const det = n * spp - sp * sp;
    for (let c = 0; c < 3; c++) {
      let si = 0, sip = 0;
      for (let i = 0; i < n; i++) { const v = A.rgb[i * 3 + c]; si += v; sip += v * P[i]; }
      if (Math.abs(det) < 1e-9) { fg[c] = A.fg0[c]; bg[c] = A.bg0[c]; continue; }
      const slope = (n * sip - sp * si) / det;
      const icpt = (si - slope * sp) / n;
      bg[c] = clamp01(icpt); fg[c] = clamp01(icpt + slope);
    }
    return { fg: fg, bg: bg };
  }

  /** Push-pull inpainting of an RGB image where known[i] = 0..1 weight. */
  function pushPull(rgb, known, w, h) {
    const levels = [{ c: rgb, k: known, w: w, h: h }];
    while (levels[levels.length - 1].w > 1 || levels[levels.length - 1].h > 1) {
      const L = levels[levels.length - 1];
      const w2 = Math.ceil(L.w / 2), h2 = Math.ceil(L.h / 2);
      const c2 = new Float32Array(w2 * h2 * 3), k2 = new Float32Array(w2 * h2);
      for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) {
        let s0 = 0, s1 = 0, s2 = 0, ks = 0;
        for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
          const X = x * 2 + dx, Y = y * 2 + dy; if (X >= L.w || Y >= L.h) continue;
          const i = Y * L.w + X, kv = L.k[i];
          s0 += L.c[i * 3] * kv; s1 += L.c[i * 3 + 1] * kv; s2 += L.c[i * 3 + 2] * kv; ks += kv;
        }
        const o = y * w2 + x;
        if (ks > 0) { c2[o * 3] = s0 / ks; c2[o * 3 + 1] = s1 / ks; c2[o * 3 + 2] = s2 / ks; }
        k2[o] = Math.min(1, ks);
      }
      levels.push({ c: c2, k: k2, w: w2, h: h2 });
    }
    for (let li = levels.length - 2; li >= 0; li--) {
      const F = levels[li], Cc = levels[li + 1];
      const out = new Float32Array(F.w * F.h * 3);
      for (let y = 0; y < F.h; y++) for (let x = 0; x < F.w; x++) {
        // bilinear sample of the coarse level
        const fx = Math.min(Cc.w - 1, Math.max(0, (x + 0.5) / 2 - 0.5)), fy = Math.min(Cc.h - 1, Math.max(0, (y + 0.5) / 2 - 0.5));
        const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(Cc.w - 1, x0 + 1), y1 = Math.min(Cc.h - 1, y0 + 1);
        const ax = fx - x0, ay = fy - y0;
        const i = y * F.w + x, kv = F.k[i];
        for (let c = 0; c < 3; c++) {
          const v = (Cc.c[(y0 * Cc.w + x0) * 3 + c] * (1 - ax) + Cc.c[(y0 * Cc.w + x1) * 3 + c] * ax) * (1 - ay) +
            (Cc.c[(y1 * Cc.w + x0) * 3 + c] * (1 - ax) + Cc.c[(y1 * Cc.w + x1) * 3 + c] * ax) * ay;
          out[i * 3 + c] = F.c[i * 3 + c] * kv + v * (1 - kv);
        }
      }
      F.c = out;
      F.k = new Float32Array(F.w * F.h).fill(1);
    }
    return levels[0].c;
  }

  /**
   * Apply a matched text spec to the upscaled image (in place).
   * out: RGB Float32Array (ow x oh); S = ow / original width.
   */
  function apply(out, ow, oh, S, m, opts) {
    opts = opts || {};
    const R = m.region;
    // working rect in output space, with context ring for the inpainting
    const ctxPad = Math.ceil(6 * S);
    const X0 = Math.max(0, Math.floor(R.rx0 * S) - ctxPad), Y0 = Math.max(0, Math.floor(R.ry0 * S) - ctxPad);
    const X1 = Math.min(ow, Math.ceil((R.rx0 + R.rw) * S) + ctxPad), Y1 = Math.min(oh, Math.ceil((R.ry0 + R.rh) * S) + ctxPad);
    const W = X1 - X0, H = Y1 - Y0;
    // crisp coverage at output resolution
    const r = renderCoverage(m, m.lines, X0 / S, Y0 / S, W / S, H / S, S);
    const cov = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) cov[y * W + x] = (y < r.h && x < r.w) ? r.cov[y * r.w + x] : 0;
    // old (blurry) text mask from the original analysis, dilated by the blur radius
    const dil = Math.ceil(m.sigma * 2 + 1);
    const oldLR = new Uint8Array(R.rw * R.rh);
    for (let y = 0; y < R.rh; y++) for (let x = 0; x < R.rw; x++) {
      if (m.T[y * R.rw + x] <= 0.12) continue;
      for (let dy = -dil; dy <= dil; dy++) for (let dx = -dil; dx <= dil; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < R.rh && xx >= 0 && xx < R.rw) oldLR[yy * R.rw + xx] = 1;
      }
    }
    const lim = { x0: (R.bx0 - dil) * S, y0: (R.by0 - dil) * S, x1: (R.bx1 + dil) * S, y1: (R.by1 + dil) * S };
    const mask = new Uint8Array(W * H);
    const nd = Math.max(1, Math.round(S * 0.75));
    // dilated new-text mask
    const newM = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (cov[y * W + x] > 0.02) {
      for (let dy = -nd; dy <= nd; dy++) for (let dx = -nd; dx <= nd; dx++) {
        const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < H && xx >= 0 && xx < W) newM[yy * W + xx] = 1;
      }
    }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const gx = X0 + x + 0.5, gy = Y0 + y + 0.5;
      if (gx < lim.x0 || gx > lim.x1 || gy < lim.y0 || gy > lim.y1) continue;
      const lx = Math.floor(gx / S) - R.rx0, ly = Math.floor(gy / S) - R.ry0;
      const old = lx >= 0 && ly >= 0 && lx < R.rw && ly < R.rh ? oldLR[ly * R.rw + lx] : 0;
      if (old || newM[y * W + x]) mask[y * W + x] = 1;
    }
    const rgb = new Float32Array(W * H * 3), known = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x, s = ((Y0 + y) * ow + X0 + x) * 3;
      rgb[i * 3] = out[s]; rgb[i * 3 + 1] = out[s + 1]; rgb[i * 3 + 2] = out[s + 2];
      known[i] = mask[i] ? 0 : 1;
    }
    const filled = opts.keepBackground ? rgb : pushPull(rgb, known, W, H);
    const fg = m.fg;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x, s = ((Y0 + y) * ow + X0 + x) * 3, a = cov[i];
      for (let c = 0; c < 3; c++) out[s + c] = filled[i * 3 + c] * (1 - a) + fg[c] * a;
    }
  }

  function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
  function hexToRgb(h) { h = h.replace('#', ''); return [parseInt(h.slice(0, 2), 16) / 255, parseInt(h.slice(2, 4), 16) / 255, parseInt(h.slice(4, 6), 16) / 255]; }
  function rgbToHex(c) { return '#' + c.map(v => Math.round(clamp01(v) * 255).toString(16).padStart(2, '0')).join(''); }

  window.UnblurifyText = { drawPreview: drawPreview, availableFonts: availableFonts, loadFonts: loadFonts, match: match, apply: apply, renderCoverage: renderCoverage, rgbToHex: rgbToHex, hexToRgb: hexToRgb, cleanLines: cleanLines, fontString: fontString };
})();
