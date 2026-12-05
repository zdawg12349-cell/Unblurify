/* Unblurify - "Ultra" upscaler: Real-ESRGAN RRDBNet x4plus (16.7 M parameters, 23 residual-in-residual dense blocks).
 * Much stronger than the compact network for small or badly compressed photos: smooth, clean edges and logos,
 * no wobbly JPEG blocks. Runs tile by tile on the GPU (NetGL) - or, slowly, on the CPU (NetCPU) - and then
 * resamples the exact 4x result to the requested size with Lanczos-3.
 */
(function () {
  'use strict';
  const RS = () => window.UnblurifyResample;
  let exec = null, graph = null, T = null;

  function executor(forceCPU) {
    if (forceCPU) { if (!exec || exec.kind !== 'cpu') exec = window.UnblurifyNetCPU.create(); return exec; }
    if (exec && exec.kind === 'gpu' && !exec.lost) return exec;
    try { exec = window.UnblurifyNetGL.create({ precision: 16 }); } catch (e) { exec = window.UnblurifyNetCPU.create(); }
    return exec;
  }

  async function load(onLoad) {
    if (!T) { T = await window.UnblurifyNets.load('rrdb', onLoad); graph = null; }
    if (!graph) graph = window.UnblurifyNetDefs.rrdb(T);
    return graph;
  }

  /** MACs per input pixel (for time estimates): 23 blocks x 3 dense blocks + upsampling convs. */
  const MACS_PER_PX = (function () {
    const rdb = 9 * (64 * 32 + 96 * 32 + 128 * 32 + 160 * 32 + 192 * 64);
    return 69 * rdb + 9 * 64 * 3 + 9 * 64 * 64 * (2 + 4 + 16 + 16) + 9 * 64 * 3 * 16;
  })();

  /**
   * src {data: interleaved RGB float 0..1, w, h}; target {w, h}.
   * opts: signal ({aborted}), onProgress(f, info), onTile(x, y, w, h, rgb) in target space, onLoad(f, mb, total), forceCPU.
   * Returns interleaved RGB float32 of target size.
   */
  async function upscale(src, target, opts) {
    opts = opts || {};
    const g = await load(opts.onLoad);
    let ex = executor(opts.forceCPU);
    const w = src.w, h = src.h, W4 = w * 4, H4 = h * 4;
    const core = ex.kind === 'gpu' ? 128 : 64, pad = 12;
    const tiles = [];
    for (let y0 = 0; y0 < h; y0 += core) for (let x0 = 0; x0 < w; x0 += core) tiles.push([x0, y0, Math.min(w, x0 + core), Math.min(h, y0 + core)]);
    const hr = new Float32Array(W4 * H4 * 3);
    const sx = target.w / W4, sy = target.h / H4;
    for (let ti = 0; ti < tiles.length; ti++) {
      if (opts.signal && opts.signal.aborted) throw new Error('Cancelled');
      const [x0, y0, x1, y1] = tiles[ti];
      const px0 = Math.max(0, x0 - pad), py0 = Math.max(0, y0 - pad), px1 = Math.min(w, x1 + pad), py1 = Math.min(h, y1 + pad);
      const tw = px1 - px0, th = py1 - py0, P = tw * th;
      const chw = new Float32Array(3 * P);
      for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
        const i = ((py0 + y) * w + px0 + x) * 3, j = y * tw + x;
        chw[j] = src.data[i]; chw[P + j] = src.data[i + 1]; chw[2 * P + j] = src.data[i + 2];
      }
      ex.upload('x', { c: 3, h: th, w: tw, data: chw });
      await ex.run(g, {
        signal: opts.signal,
        onProgress: (f) => opts.onProgress && opts.onProgress((ti + f) / tiles.length, { tile: ti, tiles: tiles.length, layer: Math.round(f * 100), layers: 100 })
      });
      const o = ex.download('out'); ex.free('out');
      const OW = o.w, OP = o.h * o.w, d = o.data;
      for (let y = y0 * 4; y < y1 * 4; y++) for (let x = x0 * 4; x < x1 * 4; x++) {
        const j = (y - py0 * 4) * OW + (x - px0 * 4), i = (y * W4 + x) * 3;
        hr[i] = d[j]; hr[i + 1] = d[OP + j]; hr[i + 2] = d[2 * OP + j];
      }
      if (opts.onTile) { // preview of this tile in target space (nearest sampling)
        const tx0 = Math.floor(x0 * 4 * sx), ty0 = Math.floor(y0 * 4 * sy), tx1 = Math.min(target.w, Math.ceil(x1 * 4 * sx)), ty1 = Math.min(target.h, Math.ceil(y1 * 4 * sy));
        const pw = tx1 - tx0, ph = ty1 - ty0;
        if (pw > 0 && ph > 0) {
          const prev = new Float32Array(pw * ph * 3);
          for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
            const hx = Math.min(W4 - 1, Math.floor((tx0 + x + 0.5) / sx)), hy = Math.min(H4 - 1, Math.floor((ty0 + y + 0.5) / sy));
            const i = (hy * W4 + hx) * 3, k = (y * pw + x) * 3;
            prev[k] = hr[i]; prev[k + 1] = hr[i + 1]; prev[k + 2] = hr[i + 2];
          }
          opts.onTile(tx0, ty0, pw, ph, prev);
        }
      }
    }
    for (let i = 0; i < hr.length; i++) hr[i] = hr[i] < 0 ? 0 : hr[i] > 1 ? 1 : hr[i];
    if (target.w === W4 && target.h === H4) return hr;
    const out = RS().resampleRGB(hr, W4, H4, target.w, target.h, 'lanczos3');
    for (let i = 0; i < out.length; i++) out[i] = out[i] < 0 ? 0 : out[i] > 1 ? 1 : out[i];
    return out;
  }

  function kind() { return exec ? exec.kind : null; }
  window.UnblurifyUltra = { upscale: upscale, load: load, MACS_PER_PX: MACS_PER_PX, kind: kind, sizeMB: 16.7 };
})();
