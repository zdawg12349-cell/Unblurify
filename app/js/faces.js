/* Unblurify - face restoration.
 *  1. RetinaFace finds every face and its 5 landmarks (eyes, nose, mouth corners).
 *  2. Each face is aligned to a 512x512 template (similarity transform fitted to the landmarks).
 *  3. GFPGAN v1.4 rebuilds the face (U-Net encoder -> style code -> StyleGAN2 decoder with spatial feature transforms).
 *  4. Geometry lock: dense optical flow warps the rebuilt face so eyelids, brows, hairline and mouth sit where they
 *     are on YOUR face. Identity lock: the coarse shape / colour / shading comes from your face (the AI upscaled
 *     original), only the fine detail comes from the face network, so it still looks like the same person.
 *  5. BiSeNet parses the face into skin, eyes, brows, nose, lips, ears and hair, giving a precise soft mask.
 *  6. The rebuilt face is super-resolved to the output scale and blended back into the picture.
 * Images are {data: Float32Array RGB interleaved 0..1, w, h}.
 */
(function () {
  'use strict';
  const yieldNow = () => window.UnblurifyGL.yieldNow();
  const TEMPLATE = [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]];
  const FACE = 512;
  // BiSeNet classes: 0 bg, 1 skin, 2/3 brows, 4/5 eyes, 6 glasses, 7/8 ears, 9 earring, 10 nose, 11 mouth, 12/13 lips,
  // 14 neck, 15 necklace, 16 cloth, 17 hair, 18 hat
  const CLASS_NAMES = ['background', 'skin', 'left brow', 'right brow', 'left eye', 'right eye', 'glasses', 'left ear', 'right ear', 'earring', 'nose', 'mouth', 'upper lip', 'lower lip', 'neck', 'necklace', 'clothes', 'hair', 'hat'];
  const PASTE = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 17];

  let exec = null;
  function executor(forceCPU) {
    if (forceCPU) { if (!exec || exec.kind !== 'cpu') exec = window.UnblurifyNetCPU.create(); return exec; }
    if (exec && exec.kind === 'gpu' && !exec.lost) return exec;
    try { exec = window.UnblurifyNetGL.create({ precision: 16 }); } catch (e) { exec = window.UnblurifyNetCPU.create(); }
    return exec;
  }

  // ---------- image helpers ----------
  function toCHW(rgb, w, h, fn) {
    const n = w * h, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { const v = fn(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]); out[i] = v[0]; out[n + i] = v[1]; out[2 * n + i] = v[2]; }
    return out;
  }
  function fromCHW(chw, w, h, fn) {
    const n = w * h, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { const v = fn(chw[i], chw[n + i], chw[2 * n + i]); out[i * 3] = v[0]; out[i * 3 + 1] = v[1]; out[i * 3 + 2] = v[2]; }
    return out;
  }
  function bilinear(src, sw, sh, x, y, out, o) {
    if (x < 0) x = 0; if (y < 0) y = 0; if (x > sw - 1) x = sw - 1; if (y > sh - 1) y = sh - 1;
    const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, sw - 1), y1 = Math.min(y0 + 1, sh - 1);
    const fx = x - x0, fy = y - y0;
    const a = (y0 * sw + x0) * 3, b = (y0 * sw + x1) * 3, c = (y1 * sw + x0) * 3, d = (y1 * sw + x1) * 3;
    for (let k = 0; k < 3; k++) {
      out[o + k] = (src[a + k] * (1 - fx) + src[b + k] * fx) * (1 - fy) + (src[c + k] * (1 - fx) + src[d + k] * fx) * fy;
    }
  }
  function cubicW(t) { // Catmull-Rom weights for offsets -1..2
    const t2 = t * t, t3 = t2 * t;
    return [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2];
  }
  function bicubic(src, sw, sh, x, y, out, o) {
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const wx = cubicW(x - x0), wy = cubicW(y - y0);
    let r = 0, g = 0, b = 0;
    for (let j = 0; j < 4; j++) {
      const yy = Math.min(sh - 1, Math.max(0, y0 - 1 + j));
      let rr = 0, gg = 0, bb = 0;
      for (let i = 0; i < 4; i++) {
        const xx = Math.min(sw - 1, Math.max(0, x0 - 1 + i)), p = (yy * sw + xx) * 3, w = wx[i];
        rr += src[p] * w; gg += src[p + 1] * w; bb += src[p + 2] * w;
      }
      r += rr * wy[j]; g += gg * wy[j]; b += bb * wy[j];
    }
    out[o] = r; out[o + 1] = g; out[o + 2] = b;
  }
  /** Resize RGB with bilinear sampling (for the detector input). */
  function resizeBilinear(img, dw, dh) {
    const out = new Float32Array(dw * dh * 3);
    const rx = img.w / dw, ry = img.h / dh;
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) bilinear(img.data, img.w, img.h, (x + 0.5) * rx - 0.5, (y + 0.5) * ry - 0.5, out, (y * dw + x) * 3);
    return out;
  }
  /**
   * Warp: out(u,v) = src(M * [u, v, 1]) with M a 2x3 (dst -> src). ss = supersampling per axis (anti-aliasing when
   * shrinking). Pixels mapping outside the source get `border`; a validity mask is returned too.
   */
  function warp(src, sw, sh, M, dw, dh, ss, border) {
    const out = new Float32Array(dw * dh * 3), valid = new Float32Array(dw * dh), tmp = [0, 0, 0];
    ss = Math.max(1, ss | 0);
    for (let v = 0; v < dh; v++) for (let u = 0; u < dw; u++) {
      let r = 0, g = 0, b = 0, inside = 0;
      for (let j = 0; j < ss; j++) for (let i = 0; i < ss; i++) {
        const uu = u - 0.5 + (i + 0.5) / ss, vv = v - 0.5 + (j + 0.5) / ss;
        const x = M[0] * uu + M[1] * vv + M[2], y = M[3] * uu + M[4] * vv + M[5];
        if (x < -0.5 || y < -0.5 || x > sw - 0.5 || y > sh - 0.5) { r += border[0]; g += border[1]; b += border[2]; continue; }
        bilinear(src, sw, sh, x, y, tmp, 0);
        r += tmp[0]; g += tmp[1]; b += tmp[2]; inside++;
      }
      const n = ss * ss, o = (v * dw + u) * 3;
      out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n; valid[v * dw + u] = inside / n;
    }
    return { data: out, valid: valid };
  }
  function invert(M) { // 2x3 affine inverse
    const [a, b, c, d, e, f] = M, det = a * e - b * d;
    return [e / det, -b / det, (b * f - c * e) / det, -d / det, a / det, (c * d - a * f) / det];
  }
  function compose(A, B) { // A after B (both 2x3)
    return [A[0] * B[0] + A[1] * B[3], A[0] * B[1] + A[1] * B[4], A[0] * B[2] + A[1] * B[5] + A[2],
      A[3] * B[0] + A[4] * B[3], A[3] * B[1] + A[4] * B[4], A[3] * B[2] + A[4] * B[5] + A[5]];
  }
  /** Least-squares similarity transform mapping src points onto dst points (2x3). */
  function similarity(src, dst) {
    // unknowns a, b, tx, ty with x' = a x - b y + tx, y' = b x + a y + ty
    const N = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], R = [0, 0, 0, 0];
    for (let i = 0; i < src.length; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      const rows = [[x, -y, 1, 0, u], [y, x, 0, 1, v]];
      for (const r of rows) for (let p = 0; p < 4; p++) { R[p] += r[p] * r[4]; for (let q = 0; q < 4; q++) N[p][q] += r[p] * r[q]; }
    }
    // solve 4x4
    const A = N.map((r, i) => r.concat([R[i]]));
    for (let c = 0; c < 4; c++) {
      let piv = c;
      for (let r = c + 1; r < 4; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
      [A[c], A[piv]] = [A[piv], A[c]];
      for (let r = 0; r < 4; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let k = c; k < 5; k++) A[r][k] -= f * A[c][k]; }
    }
    const [a, b, tx, ty] = A.map((r, i) => r[4] / r[i]);
    return [a, -b, tx, b, a, ty];
  }

  function gaussRGB(rgb, w, h, sigma) {
    const RS = window.UnblurifyResample;
    const n = w * h, out = new Float32Array(n * 3);
    for (let c = 0; c < 3; c++) {
      const p = new Float32Array(n);
      for (let i = 0; i < n; i++) p[i] = rgb[i * 3 + c];
      const g = RS.gaussPlane(p, w, h, sigma);
      for (let i = 0; i < n; i++) out[i * 3 + c] = g[i];
    }
    return out;
  }
  function gaussMask(m, w, h, sigma) { return window.UnblurifyResample.gaussPlane(m, w, h, sigma); }

  // ---------- geometry lock (dense optical flow) ----------
  function grayOf(rgb, n) { const g = new Float32Array(n); for (let i = 0; i < n; i++) g[i] = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]; return g; }
  function half(p, w, h) {
    const W = w >> 1, H = h >> 1, o = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = 2 * y * w + 2 * x; o[y * W + x] = 0.25 * (p[i] + p[i + 1] + p[i + w] + p[i + w + 1]); }
    return o;
  }
  function sample(p, w, h, x, y) {
    if (x < 0) x = 0; if (y < 0) y = 0; if (x > w - 1) x = w - 1; if (y > h - 1) y = h - 1;
    const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), fx = x - x0, fy = y - y0;
    return (p[y0 * w + x0] * (1 - fx) + p[y0 * w + x1] * fx) * (1 - fy) + (p[y1 * w + x0] * (1 - fx) + p[y1 * w + x1] * fx) * fy;
  }
  /**
   * Dense optical flow (coarse-to-fine Lucas-Kanade with Gaussian windows and flow smoothing): finds, for every pixel
   * of `ref`, where the same structure sits in `mov`, so that mov(x + flow(x)) ~ ref(x). Grayscale planes, size n x n.
   */
  function denseFlow(mov, ref, n, opts) {
    opts = opts || {};
    const levels = opts.levels || 4, iters = opts.iters || 6, win = opts.win || 4, smooth = opts.smooth || 1.5, maxStep = 1;
    const G = window.UnblurifyResample.gaussPlane;
    const pm = [mov], pr = [ref];
    for (let l = 1; l < levels; l++) { const s = n >> (l - 1); pm.push(half(pm[l - 1], s, s)); pr.push(half(pr[l - 1], s, s)); }
    let fu = null, fv = null;
    for (let l = levels - 1; l >= 0; l--) {
      const s = n >> l, N = s * s, M = pm[l], R = pr[l];
      if (!fu) { fu = new Float32Array(N); fv = new Float32Array(N); }
      else { // upsample the coarser flow
        const S = s >> 1, nu = new Float32Array(N), nv = new Float32Array(N);
        for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
          const sx = (x + 0.5) / 2 - 0.5, sy = (y + 0.5) / 2 - 0.5;
          nu[y * s + x] = 2 * sample(fu, S, S, sx, sy); nv[y * s + x] = 2 * sample(fv, S, S, sx, sy);
        }
        fu = nu; fv = nv;
      }
      const wv = new Float32Array(N), ix = new Float32Array(N), iy = new Float32Array(N);
      const a11 = new Float32Array(N), a12 = new Float32Array(N), a22 = new Float32Array(N), b1 = new Float32Array(N), b2 = new Float32Array(N);
      for (let it = 0; it < iters; it++) {
        for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) { const i = y * s + x; wv[i] = sample(M, s, s, x + fu[i], y + fv[i]); }
        for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
          const i = y * s + x;
          const gx = 0.5 * (wv[y * s + Math.min(s - 1, x + 1)] - wv[y * s + Math.max(0, x - 1)]);
          const gy = 0.5 * (wv[Math.min(s - 1, y + 1) * s + x] - wv[Math.max(0, y - 1) * s + x]);
          const r = wv[i] - R[i];
          ix[i] = gx; iy[i] = gy;
          a11[i] = gx * gx; a12[i] = gx * gy; a22[i] = gy * gy; b1[i] = gx * r; b2[i] = gy * r;
        }
        const A11 = G(a11, s, s, win), A12 = G(a12, s, s, win), A22 = G(a22, s, s, win), B1 = G(b1, s, s, win), B2 = G(b2, s, s, win);
        const lam = 4e-5;
        for (let i = 0; i < N; i++) {
          const p = A11[i] + lam, q = A12[i], t = A22[i] + lam, det = p * t - q * q;
          let du = -(t * B1[i] - q * B2[i]) / det, dv = -(p * B2[i] - q * B1[i]) / det;
          du = du > maxStep ? maxStep : du < -maxStep ? -maxStep : du;
          dv = dv > maxStep ? maxStep : dv < -maxStep ? -maxStep : dv;
          fu[i] += du; fv[i] += dv;
        }
        fu = G(fu, s, s, smooth); fv = G(fv, s, s, smooth);
      }
    }
    return { u: fu, v: fv };
  }
  /**
   * Geometry lock: warps the rebuilt face so its eyelids, eyes, brows, fringe and mouth sit exactly where they are in
   * YOUR face (the face network tends to open eyes wider and restyle hair). Returns the warped RGB and the mean shift.
   */
  function geometryLock(g, base, n, maxShift, passes) {
    const G = window.UnblurifyResample.gaussPlane;
    const N = n * n;
    passes = passes || 2;
    // band-pass both faces (structure only): overall tone / colour differences are the identity lock's job, not the flow's
    const band = (rgb) => { const y = grayOf(rgb, N), a = G(y, n, n, 2), b = G(y, n, n, 10); for (let i = 0; i < N; i++) a[i] -= b[i]; return a; };
    const mov = band(g), ref = band(base);
    // several flow passes, composed into one field so the colour image is resampled only once
    let U = new Float32Array(N), V = new Float32Array(N);
    for (let p = 0; p < passes; p++) {
      const mw = new Float32Array(N);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = y * n + x; mw[i] = sample(mov, n, n, x + U[i], y + V[i]); }
      const f = denseFlow(mw, ref, n, {});
      const nu = new Float32Array(N), nv = new Float32Array(N);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const i = y * n + x, sx = x + f.u[i], sy = y + f.v[i];
        nu[i] = f.u[i] + sample(U, n, n, sx, sy); nv[i] = f.v[i] + sample(V, n, n, sx, sy);
      }
      U = nu; V = nv;
    }
    const out = new Float32Array(N * 3), px = [0, 0, 0];
    let sum = 0, mx = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x;
      let u = U[i], v = V[i];
      const m = Math.hypot(u, v);
      if (m > maxShift) { u *= maxShift / m; v *= maxShift / m; }
      sum += Math.min(m, maxShift); mx = Math.max(mx, m);
      bicubic(g, n, n, x + u, y + v, px, 0);
      out[i * 3] = px[0]; out[i * 3 + 1] = px[1]; out[i * 3 + 2] = px[2];
    }
    return { data: out, mean: sum / N, max: Math.min(mx, maxShift) };
  }

  // ---------- detection ----------
  function nms(boxes, scores, th) {
    const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
    const keep = [];
    const area = (b) => (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
    while (order.length) {
      const i = order.shift();
      keep.push(i);
      for (let k = order.length - 1; k >= 0; k--) {
        const j = order[k], a = boxes[i], b = boxes[j];
        const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]) + 1), ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]) + 1);
        const inter = iw * ih;
        if (inter / (area(a) + area(b) - inter) > th) order.splice(k, 1);
      }
    }
    return keep;
  }

  /**
   * Find faces. Returns [{box:[x0,y0,x1,y1], score, lm:[[x,y] x5], eyeDist, size}] in source pixel coordinates.
   */
  async function detect(img, opts) {
    opts = opts || {};
    const thr = opts.threshold || 0.9;
    const accept = opts.accept || 0.97; // restoration needs a confident, clearly human face (animals score ~0.8-0.95)
    const T = await window.UnblurifyNets.load('retinaface', opts.onLoad);
    const ex = executor(opts.cpu);
    const s = Math.min(Math.max(1, 640 / Math.min(img.w, img.h)), 1600 / Math.max(img.w, img.h));
    const iw = Math.max(32, Math.round(img.w * s)), ih = Math.max(32, Math.round(img.h * s));
    const PW = Math.ceil(iw / 32) * 32, PH = Math.ceil(ih / 32) * 32;
    const rs = (iw === img.w && ih === img.h) ? img.data : resizeBilinear(img, iw, ih);
    const chw = new Float32Array(3 * PW * PH);
    const P = PW * PH;
    for (let y = 0; y < ih; y++) for (let x = 0; x < iw; x++) {
      const i = (y * iw + x) * 3, j = y * PW + x;
      chw[j] = rs[i + 2] * 255 - 104; chw[P + j] = rs[i + 1] * 255 - 117; chw[2 * P + j] = rs[i] * 255 - 123; // BGR - mean
    }
    ex.upload('img', { c: 3, h: PH, w: PW, data: chw });
    await ex.run(window.UnblurifyNetDefs.retinaface(T), { signal: opts.signal });
    const steps = [8, 16, 32], mins = [[16, 32], [64, 128], [256, 512]];
    const boxes = [], scores = [], lms = [];
    for (let lv = 0; lv < 3; lv++) {
      const cls = ex.download('cls' + lv), box = ex.download('box' + lv), ldm = ex.download('ldm' + lv);
      ex.free('cls' + lv); ex.free('box' + lv); ex.free('ldm' + lv);
      const fh = cls.h, fw = cls.w, pl = fh * fw;
      for (let i = 0; i < fh; i++) for (let j = 0; j < fw; j++) for (let a = 0; a < 2; a++) {
        const px = i * fw + j;
        const c0 = cls.data[(a * 2) * pl + px], c1 = cls.data[(a * 2 + 1) * pl + px];
        const sc = 1 / (1 + Math.exp(c0 - c1));
        if (sc < thr) continue;
        const pcx = (j + 0.5) * steps[lv] / PW, pcy = (i + 0.5) * steps[lv] / PH, pw = mins[lv][a] / PW, ph = mins[lv][a] / PH;
        const L = (k) => box.data[(a * 4 + k) * pl + px];
        const cx = pcx + L(0) * 0.1 * pw, cy = pcy + L(1) * 0.1 * ph, bw = pw * Math.exp(L(2) * 0.2), bh = ph * Math.exp(L(3) * 0.2);
        boxes.push([(cx - bw / 2) * PW / s, (cy - bh / 2) * PH / s, (cx + bw / 2) * PW / s, (cy + bh / 2) * PH / s]);
        const lm = [];
        for (let q = 0; q < 5; q++) {
          const lx = ldm.data[(a * 10 + 2 * q) * pl + px], ly = ldm.data[(a * 10 + 2 * q + 1) * pl + px];
          lm.push([(pcx + lx * 0.1 * pw) * PW / s, (pcy + ly * 0.1 * ph) * PH / s]);
        }
        scores.push(sc); lms.push(lm);
      }
    }
    let anchors = 0;
    for (const st of steps) anchors += 2 * Math.ceil(PW / st) * Math.ceil(PH / st);
    const keep = nms(boxes, scores, 0.4);
    let rejected = 0;
    const faces = keep.map((i) => {
      const lm = lms[i], ed = Math.hypot(lm[1][0] - lm[0][0], lm[1][1] - lm[0][1]);
      const b = boxes[i];
      return { box: b, score: scores[i], lm: lm, eyeDist: ed, size: Math.max(b[2] - b[0], b[3] - b[1]) };
    }).filter((f) => {
      // human proportions: eye distance is ~0.45 of the face box width (animal faces ~0.25)
      const ok = f.eyeDist >= (opts.minEyeDist || 6) && f.score >= accept && f.eyeDist / Math.max(1, f.box[2] - f.box[0]) >= 0.32;
      if (!ok) rejected++;
      return ok;
    });
    faces.sort((a, b) => b.size - a.size);
    faces.anchors = anchors; faces.candidates = boxes.length; faces.rejected = rejected; faces.inputSize = [PW, PH];
    return faces;
  }

  /**
   * Scan-time face analysis: aligns the face to the template and parses it into regions (skin, eyes, brows, nose,
   * lips, ears, hair...). Returns {labels (512x512), A (source -> crop), scale, regions: {name: fraction}}.
   */
  async function analyzeFace(src, f, opts) {
    opts = opts || {};
    const TB = await window.UnblurifyNets.load('bisenet', opts.onLoad);
    const ex = executor(opts.cpu);
    const al = alignment(f);
    const crop = warp(src.data, src.w, src.h, invert(al.A), FACE, FACE, al.scale < 1 ? Math.ceil(1 / al.scale) : 1, [135 / 255, 133 / 255, 132 / 255]);
    const labels = await runParse(TB, ex, crop.data, opts.signal);
    const counts = new Array(19).fill(0);
    for (let i = 0; i < labels.length; i++) counts[labels[i]]++;
    let faceTotal = 0;
    for (const c of PASTE) faceTotal += counts[c];
    const regions = {};
    const groups = { skin: [1], eyes: [4, 5], brows: [2, 3], nose: [10], lips: [11, 12, 13], ears: [7, 8], hair: [17], glasses: [6] };
    for (const g in groups) { const v = groups[g].reduce((a, c) => a + counts[c], 0); if (v > 150) regions[g] = v / Math.max(1, faceTotal); }
    return { labels: labels, A: al.A, scale: al.scale, regions: regions };
  }

  /** Similarity transform source -> 512 crop for a face, and the crop's scale (crop px per source px). */
  function alignment(face) {
    const A = similarity(face.lm, TEMPLATE);
    return { A: A, scale: Math.hypot(A[0], A[3]) };
  }

  // ---------- networks ----------
  async function runGFPGAN(T, ex, crop, seed, signal, onProgress) {
    const D = window.UnblurifyNetDefs;
    ex.upload('x', { c: 3, h: FACE, w: FACE, data: toCHW(crop, FACE, FACE, (r, g, b) => [r * 2 - 1, g * 2 - 1, b * 2 - 1]) });
    await ex.run(D.gfpganEncoder(T), { signal: signal, onProgress: (f) => onProgress && onProgress(f * 0.45) });
    const f4 = ex.download('f4').data;
    ex.free('f4');
    const style = D.gfpganStyle(T, f4);
    ex.upload('const', { c: 512, h: 4, w: 4, data: T['stylegan_decoder.constant_input.weight'].data() });
    await yieldNow();
    const g = D.gfpganDecoder(T, style, { seed: seed || 7 });
    await ex.run(g, { signal: signal, onProgress: (f) => onProgress && onProgress(0.45 + f * 0.55) });
    const out = ex.download(g.outputs[0]);
    ex.free(g.outputs[0]);
    for (let i = 0; i < 7; i++) { ex.free('cs' + i); ex.free('ct' + i); }
    return fromCHW(out.data, FACE, FACE, (r, g, b) => [Math.min(1, Math.max(0, (r + 1) / 2)), Math.min(1, Math.max(0, (g + 1) / 2)), Math.min(1, Math.max(0, (b + 1) / 2))]);
  }

  async function runParse(T, ex, face, signal) {
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    ex.upload('x', { c: 3, h: FACE, w: FACE, data: toCHW(face, FACE, FACE, (r, g, b) => [(r - mean[0]) / std[0], (g - mean[1]) / std[1], (b - mean[2]) / std[2]]) });
    await ex.run(window.UnblurifyNetDefs.bisenet(T), { signal: signal });
    const lo = ex.download('logits');
    ex.free('logits');
    // bilinear (align_corners = true) upsample of the 19 logit maps to 512, then argmax
    const n = lo.h, labels = new Uint8Array(FACE * FACE), pl = n * n, sc = (n - 1) / (FACE - 1);
    for (let y = 0; y < FACE; y++) {
      const sy = y * sc, y0 = Math.floor(sy), y1 = Math.min(n - 1, y0 + 1), fy = sy - y0;
      for (let x = 0; x < FACE; x++) {
        const sx = x * sc, x0 = Math.floor(sx), x1 = Math.min(n - 1, x0 + 1), fx = sx - x0;
        let best = -1e30, bi = 0;
        for (let c = 0; c < lo.c; c++) {
          const b = c * pl;
          const v = (lo.data[b + y0 * n + x0] * (1 - fx) + lo.data[b + y0 * n + x1] * fx) * (1 - fy) + (lo.data[b + y1 * n + x0] * (1 - fx) + lo.data[b + y1 * n + x1] * fx) * fy;
          if (v > best) { best = v; bi = c; }
        }
        labels[y * FACE + x] = bi;
      }
    }
    return labels;
  }

  /**
   * Restore all faces into `out` (target-resolution RGB, modified in place).
   * ctx: {src (original image), out, tw, th, faces, strength (0..1 identity-vs-detail), srFace(rgb512, size) -> Promise<rgb>,
   *       log(msg), onProgress(frac), signal, cpu}
   * Returns {mask: Float32Array(tw*th) face weight map, restored: n, previews: [...]}
   */
  async function restore(ctx) {
    const { src, out, tw, th } = ctx;
    const log = ctx.log || (() => {});
    const sx = tw / src.w, sy = th / src.h;
    const faces = ctx.faces.filter((f) => !f.skip);
    const weight = new Float32Array(tw * th), skin = new Float32Array(tw * th);
    if (!faces.length) return { mask: weight, skin: skin, restored: 0, previews: [] };
    log('Loading the face networks (detector, parser, restorer)...');
    const TG = await window.UnblurifyNets.load('gfpgan', (f, mb, tot) => ctx.onLoad && ctx.onLoad('face restorer', f, mb, tot));
    const TB = await window.UnblurifyNets.load('bisenet', (f, mb, tot) => ctx.onLoad && ctx.onLoad('face parser', f, mb, tot));
    const ex = executor(ctx.cpu);
    // identity lock radius (in 512-crop pixels): smaller = closer to the original face, larger = more AI detail
    const sigma = 1.5 + 6 * Math.max(0, Math.min(1, ctx.strength == null ? 0.25 : ctx.strength));
    const previews = [];
    let done = 0;
    for (const f of faces) {
      if (ctx.signal && ctx.signal.aborted) throw new Error('Cancelled');
      const al = alignment(f);
      const A = al.A;                       // source -> crop
      // target pixel (u,v) -> source ((u+.5)/sx - .5, ...) -> crop
      const T2S = [1 / sx, 0, 0.5 / sx - 0.5, 0, 1 / sy, 0.5 / sy - 0.5];
      const T2C = compose(A, T2S);
      const C2T = invert(T2C), C2S = invert(A);
      const mag = Math.hypot(C2T[0], C2T[3]); // target px per crop px
      log(`Face ${done + 1}: eyes ${f.eyeDist.toFixed(0)} px apart, aligned to the 512 x 512 template (zoom ${al.scale.toFixed(2)}x, tilt ${(Math.atan2(A[3], A[0]) * 180 / Math.PI).toFixed(1)}°)`);
      const border = [135 / 255, 133 / 255, 132 / 255];
      const crop = warp(src.data, src.w, src.h, C2S, FACE, FACE, al.scale < 1 ? Math.ceil(1 / al.scale) : 1, border);
      // the same crop taken from the AI-upscaled picture (clean base for the identity lock)
      const base = warp(out, tw, th, C2T, FACE, FACE, Math.min(6, Math.ceil(mag)), border);
      const t0 = performance.now();
      const g = await runGFPGAN(TG, ex, crop.data, 7 + done, ctx.signal, (p) => ctx.onProgress && ctx.onProgress((done + p * 0.6) / faces.length));
      log(`Face ${done + 1}: rebuilt by GFPGAN (U-Net -> 16 style vectors -> 17 modulated StyleGAN2 layers) in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
      // geometry lock: move eyelids, brows, fringe and mouth back to where they are on the real face
      const geo = geometryLock(g, base.data, FACE, 12);
      log(`Face ${done + 1}: geometry lock - 2-pass dense optical flow realigned eyelids, brows, hairline and mouth to your face (mean shift ${geo.mean.toFixed(2)} px, max ${geo.max.toFixed(1)} px)`);
      await yieldNow();
      // identity lock: keep the coarse structure of the real face, take only finer detail from the network
      const gw = geo.data;
      const gl = gaussRGB(gw, FACE, FACE, sigma), bl = gaussRGB(base.data, FACE, FACE, sigma);
      const locked = new Float32Array(g.length);
      for (let i = 0; i < g.length; i++) locked[i] = Math.min(1, Math.max(0, gw[i] - gl[i] + bl[i]));
      log(`Face ${done + 1}: identity lock - shape, colour and shading kept from your face (radius ${sigma.toFixed(1)} px), detail from the network`);
      await yieldNow();
      const labels = await runParse(TB, ex, locked, ctx.signal);
      const counts = new Array(19).fill(0);
      for (let i = 0; i < labels.length; i++) counts[labels[i]]++;
      const parts = PASTE.filter((c) => counts[c] > 200).map((c) => CLASS_NAMES[c]);
      log(`Face ${done + 1}: parsed into ${parts.length} regions (${parts.join(', ')})`);
      // soft mask in crop space
      let m = new Float32Array(FACE * FACE);
      const paste = new Set(PASTE);
      let ms = new Float32Array(FACE * FACE); // the face itself, without hair
      for (let i = 0; i < m.length; i++) { m[i] = paste.has(labels[i]) ? 1 : 0; ms[i] = m[i] && labels[i] !== 17 ? 1 : 0; }
      m = gaussMask(m, FACE, FACE, 11); m = gaussMask(m, FACE, FACE, 11);
      ms = gaussMask(ms, FACE, FACE, 11); ms = gaussMask(ms, FACE, FACE, 11);
      for (let y = 0; y < FACE; y++) for (let x = 0; x < FACE; x++) {
        const i = y * FACE + x;
        if (y < 10 || x < 10 || y >= FACE - 10 || x >= FACE - 10) m[i] = 0;
        else m[i] *= crop.valid[i] > 0.999 ? 1 : 0;
        ms[i] = Math.min(ms[i], m[i]);
      }
      // super-resolve the rebuilt face to the output scale
      let face = locked, fs = FACE;
      if (mag > 1.05 && ctx.srFace) {
        fs = Math.min(4096, Math.round(FACE * mag));
        face = await ctx.srFace(locked, fs);
        log(`Face ${done + 1}: super-resolved to ${fs} x ${fs} px to match the output`);
      }
      const k = fs / FACE;
      // paste into the output
      let minx = tw, miny = th, maxx = 0, maxy = 0;
      for (const [cx, cy] of [[0, 0], [FACE, 0], [0, FACE], [FACE, FACE]]) {
        const u = C2T[0] * cx + C2T[1] * cy + C2T[2], v = C2T[3] * cx + C2T[4] * cy + C2T[5];
        minx = Math.min(minx, u); maxx = Math.max(maxx, u); miny = Math.min(miny, v); maxy = Math.max(maxy, v);
      }
      minx = Math.max(0, Math.floor(minx)); miny = Math.max(0, Math.floor(miny));
      maxx = Math.min(tw - 1, Math.ceil(maxx)); maxy = Math.min(th - 1, Math.ceil(maxy));
      const px = [0, 0, 0];
      const shrink = k / mag > 1.3; // face image denser than the output: average a few samples
      for (let v = miny; v <= maxy; v++) {
        for (let u = minx; u <= maxx; u++) {
          const cx = T2C[0] * u + T2C[1] * v + T2C[2], cy = T2C[3] * u + T2C[4] * v + T2C[5];
          if (cx < 0 || cy < 0 || cx > FACE - 1 || cy > FACE - 1) continue;
          const x0 = Math.floor(cx), y0 = Math.floor(cy), fx = cx - x0, fy = cy - y0;
          const x1 = Math.min(FACE - 1, x0 + 1), y1 = Math.min(FACE - 1, y0 + 1);
          const a = (m[y0 * FACE + x0] * (1 - fx) + m[y0 * FACE + x1] * fx) * (1 - fy) + (m[y1 * FACE + x0] * (1 - fx) + m[y1 * FACE + x1] * fx) * fy;
          if (a < 0.002) continue;
          const fxp = (cx + 0.5) * k - 0.5, fyp = (cy + 0.5) * k - 0.5;
          if (shrink) {
            const r = 0.25 * k / mag;
            let s0 = 0, s1 = 0, s2 = 0;
            for (const [dx, dy] of [[-r, -r], [r, -r], [-r, r], [r, r]]) { bilinear(face, fs, fs, fxp + dx, fyp + dy, px, 0); s0 += px[0]; s1 += px[1]; s2 += px[2]; }
            px[0] = s0 / 4; px[1] = s1 / 4; px[2] = s2 / 4;
          } else bicubic(face, fs, fs, fxp, fyp, px, 0);
          const o = (v * tw + u) * 3;
          for (let c = 0; c < 3; c++) out[o + c] = out[o + c] * (1 - a) + Math.min(1, Math.max(0, px[c])) * a;
          weight[v * tw + u] = Math.max(weight[v * tw + u], a);
          const as = (ms[y0 * FACE + x0] * (1 - fx) + ms[y0 * FACE + x1] * fx) * (1 - fy) + (ms[y1 * FACE + x0] * (1 - fx) + ms[y1 * FACE + x1] * fx) * fy;
          skin[v * tw + u] = Math.max(skin[v * tw + u], as);
        }
        if ((v & 63) === 0) await yieldNow();
      }
      previews.push({ crop: crop.data, restored: locked, labels: labels });
      done++;
      if (ctx.onProgress) ctx.onProgress(done / faces.length);
    }
    return { mask: weight, skin: skin, restored: done, previews: previews };
  }

  window.UnblurifyFaces = {
    detect: detect, analyzeFace: analyzeFace, restore: restore, alignment: alignment, executor: executor, warp: warp, similarity: similarity,
    TEMPLATE: TEMPLATE, CLASS_NAMES: CLASS_NAMES, runParse: runParse, denseFlow: denseFlow, geometryLock: geometryLock
  };
})();
