/* Unblurify - model weight loading + denoise blending (DNI).
 * Network: Real-ESRGAN SRVGGNetCompact (realesr-general-x4v3), 4x super-resolution.
 *   conv3x3(3->64) PReLU, 32 x [conv3x3(64->64) PReLU], conv3x3(64->48), PixelShuffle(4),
 *   + nearest-upsampled input.
 */
(function () {
  'use strict';

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  // float16 -> float32 lookup
  const F16 = new Float32Array(65536);
  (function buildTable() {
    for (let h = 0; h < 65536; h++) {
      const s = (h & 0x8000) ? -1 : 1;
      const e = (h >> 10) & 0x1f;
      const m = h & 0x3ff;
      let v;
      if (e === 0) v = s * Math.pow(2, -14) * (m / 1024);
      else if (e === 31) v = m ? NaN : s * Infinity;
      else v = s * Math.pow(2, e - 15) * (1 + m / 1024);
      F16[h] = v;
    }
  })();

  function decode(b64) {
    const bytes = b64ToBytes(b64);
    const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const f = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) f[i] = F16[u16[i]];
    return f;
  }

  let cache = null;
  function raw() {
    if (!cache) {
      const M = window.UNBLURIFY_MODEL;
      if (!M) throw new Error('Model weights missing (js/weights.js did not load).');
      cache = { shapes: M.shapes, strong: decode(M.strong), weak: decode(M.weak) };
    }
    return cache;
  }

  /**
   * Returns layers: [{type:'conv', inC, outC, w: Float32Array(outC*inC*9) [o][i][ky][kx], b}, {type:'prelu', a}]
   * denoise in [0,1]: 1 = strong denoise model, 0 = weak denoise model; in between = weight interpolation.
   */
  function getLayers(denoise) {
    const r = raw();
    const s = Math.max(0, Math.min(1, denoise));
    const n = r.strong.length;
    const mix = new Float32Array(n);
    for (let i = 0; i < n; i++) mix[i] = s * r.strong[i] + (1 - s) * r.weak[i];
    const layers = [];
    let off = 0;
    const shapes = r.shapes;
    for (let k = 0; k < shapes.length; k++) {
      const sh = shapes[k];
      const size = sh.reduce((a, b) => a * b, 1);
      const arr = mix.subarray(off, off + size);
      off += size;
      if (sh.length === 4) {
        const bsh = shapes[k + 1];
        const bsize = bsh[0];
        const b = mix.subarray(off, off + bsize);
        off += bsize;
        k++;
        layers.push({ type: 'conv', outC: sh[0], inC: sh[1], w: arr, b: b });
      } else {
        layers.push({ type: 'prelu', a: arr });
      }
    }
    return layers;
  }

  window.UnblurifyModel = { getLayers: getLayers, paramCount: function () { return raw().strong.length; } };
})();
