/* Unblurify - CPU fallback engine. Same network, run in parallel Web Workers (created from a Blob,
 * so it also works when index.html is opened straight from a folder / zip). Slower, but works anywhere. */
(function () {
  'use strict';

  function workerMain() {
    let convs = null;
    self.onmessage = function (e) {
      const m = e.data;
      if (m.type === 'init') { convs = m.convs; return; }
      if (m.type !== 'tile') return;
      const tw = m.tw, th = m.th, n = tw * th;
      let cur = m.data, curC = 3;
      for (let li = 0; li < convs.length; li++) {
        const L = convs[li], inC = L.inC, outC = L.outC, w = L.w, b = L.b, al = L.alpha;
        const out = new Float32Array(n * outC);
        for (let y = 0; y < th; y++) {
          for (let x = 0; x < tw; x++) {
            const op = (y * tw + x) * outC;
            for (let o = 0; o < outC; o++) out[op + o] = b[o];
            for (let ky = 0; ky < 3; ky++) {
              const yy = y + ky - 1;
              if (yy < 0 || yy >= th) continue;
              for (let kx = 0; kx < 3; kx++) {
                const xx = x + kx - 1;
                if (xx < 0 || xx >= tw) continue;
                const ip = (yy * tw + xx) * inC;
                const wt = (ky * 3 + kx) * inC * outC;
                for (let i = 0; i < inC; i++) {
                  const v = cur[ip + i];
                  if (v === 0) continue;
                  const wi = wt + i * outC;
                  for (let o = 0; o < outC; o++) out[op + o] += v * w[wi + o];
                }
              }
            }
            if (al) for (let o = 0; o < outC; o++) { const v = out[op + o]; if (v < 0) out[op + o] = v * al[o]; }
          }
        }
        cur = out; curC = outC;
        self.postMessage({ type: 'progress', id: m.id, layer: li + 1 });
      }
      const HW = tw * 4, HH = th * 4;
      const hr = new Float32Array(HW * HH * 3);
      for (let Y = 0; Y < HH; Y++) {
        for (let X = 0; X < HW; X++) {
          const x = X >> 2, y = Y >> 2, sub = (Y & 3) * 4 + (X & 3);
          const p = y * tw + x;
          for (let c = 0; c < 3; c++) {
            let v = cur[p * curC + c * 16 + sub] + m.data[p * 3 + c];
            hr[(Y * HW + X) * 3 + c] = v < 0 ? 0 : v > 1 ? 1 : v;
          }
        }
      }
      self.postMessage({ type: 'done', id: m.id, hr: hr }, [hr.buffer]);
    };
  }

  function CPUEngine() {
    this.kind = 'cpu';
    this.threads = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4)));
    this.renderer = 'CPU (' + this.threads + ' threads)';
    const src = '(' + workerMain.toString() + ')();';
    this.url = URL.createObjectURL(new Blob([src], { type: 'application/javascript' }));
    this.workers = [];
    for (let i = 0; i < this.threads; i++) this.workers.push(new Worker(this.url));
  }

  CPUEngine.prototype.setLayers = function (layers) {
    const convs = [];
    for (let li = 0; li < layers.length; li++) {
      const L = layers[li];
      if (L.type !== 'conv') continue;
      const next = layers[li + 1];
      // reorder weights to [tap][in][out]
      const w = new Float32Array(9 * L.inC * L.outC);
      for (let o = 0; o < L.outC; o++) for (let i = 0; i < L.inC; i++) for (let t = 0; t < 9; t++) {
        w[(t * L.inC + i) * L.outC + o] = L.w[(o * L.inC + i) * 9 + t];
      }
      convs.push({ inC: L.inC, outC: L.outC, w: w, b: Float32Array.from(L.b), alpha: next && next.type === 'prelu' ? Float32Array.from(next.a) : null });
    }
    this.nConvs = convs.length;
    for (const wk of this.workers) wk.postMessage({ type: 'init', convs: convs });
  };

  CPUEngine.prototype.coreFor = function () { return 192; };

  CPUEngine.prototype.upscale = function (src, target, opts) {
    opts = opts || {};
    const self = this;
    const W = src.w, H = src.h;
    const sx = target.w / W, sy = target.h / H;
    const tiles = window.UnblurifyGL.planTiles(W, H, this.coreFor(), window.UnblurifyGL.MARGIN, sx, sy, target);
    const out = new Float32Array(target.w * target.h * 3);
    const total = tiles.reduce((s, t) => s + t.tw * t.th, 0) * (this.nConvs + 1);
    const layerDone = new Array(tiles.length).fill(0);
    let finished = 0, next = 0;
    const ar = opts.antiRinging == null ? 0.5 : opts.antiRinging;
    return new Promise(function (resolve, reject) {
      function report(info) {
        let d = 0;
        for (let i = 0; i < tiles.length; i++) d += layerDone[i] * tiles[i].tw * tiles[i].th;
        if (opts.onProgress) opts.onProgress(d / total, info);
      }
      function feed(wk) {
        if (opts.signal && opts.signal.aborted) { reject(new Error('Cancelled')); return; }
        if (next >= tiles.length) return;
        const id = next++, T = tiles[id];
        const data = new Float32Array(T.tw * T.th * 3);
        for (let y = 0; y < T.th; y++) {
          const s = ((T.ty0 + y) * W + T.tx0) * 3;
          data.set(src.data.subarray(s, s + T.tw * 3), y * T.tw * 3);
        }
        wk.onmessage = function (e) {
          const m = e.data;
          if (m.type === 'progress') { layerDone[m.id] = m.layer; report({ tile: finished, tiles: tiles.length, layer: m.layer, layers: self.nConvs }); return; }
          const T2 = tiles[m.id];
          window.UnblurifyResample.resampleTileInto(m.hr, T2.tw * 4, T2.th * 4, T2.tx0 * 4, T2.ty0 * 4, 4 / sx, 4 / sy, T2.ox0, T2.oy0, T2.ow, T2.oh, out, target.w, ar);
          layerDone[m.id] = self.nConvs + 1;
          finished++;
          if (opts.onTile) {
            const t = new Float32Array(T2.ow * T2.oh * 3);
            for (let y = 0; y < T2.oh; y++) t.set(out.subarray(((T2.oy0 + y) * target.w + T2.ox0) * 3, ((T2.oy0 + y) * target.w + T2.ox0 + T2.ow) * 3), y * T2.ow * 3);
            opts.onTile(T2.ox0, T2.oy0, T2.ow, T2.oh, t);
          }
          report({ tile: finished, tiles: tiles.length, layer: self.nConvs, layers: self.nConvs });
          if (finished === tiles.length) resolve(out); else feed(wk);
        };
        wk.onerror = function (err) { reject(new Error('CPU worker failed: ' + (err.message || err))); };
        wk.postMessage({ type: 'tile', id: id, data: data, tw: T.tw, th: T.th }, [data.buffer]);
      }
      for (const wk of self.workers) feed(wk);
    });
  };

  CPUEngine.prototype.raw4x = function (src) { return this.upscale(src, { w: src.w * 4, h: src.h * 4 }, { antiRinging: 0 }); };

  window.UnblurifyCPU = { create: function () { return new CPUEngine(); } };
})();
