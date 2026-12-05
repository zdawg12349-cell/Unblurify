/* Unblurify - lazy loader for the big neural networks (face detector, face parser, face restorer, ...).
 * Weights live in js/nets/<name>.js (tensor table) + js/nets/<name>.<i>.js (base64 chunks). They are pulled in
 * with <script> tags only when needed, so the app opens instantly and still works from file:// (no fetch needed).
 * Formats: f16 = half floats, q8 = int8 with one half-float scale per output row, q4 = int4 with a scale per 32 values.
 */
(function () {
  'use strict';
  const pending = {};   // name -> {chunks: [], resolve...}
  const cache = {};     // name -> Promise<tensors>

  const F16 = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    F16[h] = e === 0 ? s * Math.pow(2, -14) * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + m / 1024);
  }

  function b64ToBytes(b64, out, off) {
    const bin = atob(b64);
    for (let i = 0; i < bin.length; i++) out[off + i] = bin.charCodeAt(i);
    return bin.length;
  }

  function scriptBase() {
    const s = document.querySelector('script[src*="nets.js"]');
    return s ? s.getAttribute('src').replace(/nets\.js.*$/, 'nets/') : 'js/nets/';
  }

  function addScript(src) {
    return new Promise((resolve, reject) => {
      const el = document.createElement('script');
      el.src = src;
      el.onload = () => resolve();
      el.onerror = () => reject(new Error('Could not load ' + src + ' (is the js/nets folder next to index.html?)'));
      document.head.appendChild(el);
    });
  }

  function dequant(t, bytes) {
    const n = t.s.reduce((a, b) => a * b, 1);
    const out = new Float32Array(n);
    const o = t.o;
    if (t.f === 'f16') {
      const u = new Uint16Array(bytes.buffer, bytes.byteOffset + o, n);
      for (let i = 0; i < n; i++) out[i] = F16[u[i]];
    } else if (t.f === 'q8') {
      const rows = t.s[0], cols = n / rows;
      const sc = new Uint16Array(bytes.buffer, bytes.byteOffset + o, rows);
      const q = new Int8Array(bytes.buffer, bytes.byteOffset + o + rows * 2, n);
      for (let r = 0; r < rows; r++) {
        const s = F16[sc[r]], base = r * cols;
        for (let c = 0; c < cols; c++) out[base + c] = q[base + c] * s;
      }
    } else if (t.f === 'q4') {
      const groups = n / 32;
      const sc = new Uint16Array(bytes.buffer, bytes.byteOffset + o, groups);
      const q = new Uint8Array(bytes.buffer, bytes.byteOffset + o + groups * 2, n / 2);
      for (let g = 0; g < groups; g++) {
        const s = F16[sc[g]];
        for (let j = 0; j < 16; j++) {
          const b = q[g * 16 + j];
          out[g * 32 + 2 * j] = ((b & 15) - 8) * s;
          out[g * 32 + 2 * j + 1] = ((b >> 4) - 8) * s;
        }
      }
    } else throw new Error('Unknown tensor format ' + t.f);
    return out;
  }

  /** Wrap a fully loaded net as {tensorName: {shape, fmt, data()}}. Weights stay quantised in memory and are
   *  expanded to float32 only when a layer is uploaded / used, which keeps memory use low. */
  function decodeNet(meta, bytes) {
    const T = {};
    for (const t of meta.tensors) {
      T[t.n] = { name: t.n, shape: t.s, fmt: t.f, size: t.s.reduce((a, b) => a * b, 1), data: () => dequant(t, bytes), raw: t, bytes: bytes };
    }
    return T;
  }

  /**
   * Load a network by name. onProgress(fractionLoaded, mbLoaded, mbTotal).
   * In Node (tests) a loader function can be injected via UnblurifyNets.nodeLoad.
   */
  function load(name, onProgress) {
    if (cache[name]) return cache[name];
    cache[name] = (async function () {
      const NETS = (window.UNBLURIFY_NETS = window.UNBLURIFY_NETS || {});
      if (window.UnblurifyNets.nodeLoad) return window.UnblurifyNets.nodeLoad(name);
      const base = scriptBase();
      if (!NETS[name]) await addScript(base + name + '.js');
      const meta = NETS[name];
      const bytes = new Uint8Array(meta.bytes + 8);
      let off = 0;
      for (let i = 0; i < meta.chunks; i++) {
        const got = new Promise((resolve) => { pending[name + '/' + i] = resolve; });
        await addScript(base + name + '.' + i + '.js');
        const b64 = await got;
        off += b64ToBytes(b64, bytes, off);
        // free the big string + script element
        const el = document.querySelector('script[src$="' + name + '.' + i + '.js"]');
        if (el) el.remove();
        if (onProgress) onProgress((i + 1) / meta.chunks, off / 1e6, meta.bytes / 1e6);
        await new Promise((r) => setTimeout(r, 0));
      }
      return decodeNet(meta, bytes);
    })();
    cache[name].catch(() => { delete cache[name]; });
    return cache[name];
  }

  function chunk(name, i, b64) {
    const k = name + '/' + i;
    if (pending[k]) { pending[k](b64); delete pending[k]; }
  }

  function sizeMB(name) {
    const m = (window.UNBLURIFY_NETS || {})[name];
    return m ? m.bytes / 1e6 : null;
  }

  window.UnblurifyNets = { load: load, chunk: chunk, decodeNet: decodeNet, dequant: dequant, sizeMB: sizeMB, F16: F16 };
})();
