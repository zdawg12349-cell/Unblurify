const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  const p = await b.newPage();
  p.on('pageerror', e => console.log('ERR', e.message));
  await p.goto('file://' + require('path').resolve(__dirname, '../app/index.html'));
  const png = fs.readFileSync(process.env.IMG).toString('base64');
  const r = await p.evaluate(async (png) => {
    const img = new Image(); img.src = 'data:image/png;base64,' + png; await img.decode();
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    c.getContext('2d').drawImage(img, 0, 0);
    const id = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    const data = new Float32Array(c.width * c.height * 3);
    for (let i = 0; i < c.width * c.height; i++) for (let k = 0; k < 3; k++) data[i*3+k] = id[i*4+k] / 255;
    const layers = UnblurifyModel.getLayers(0.5);
    const gpu = UnblurifyGL.create(); gpu.setLayers(layers);
    const cpu = UnblurifyCPU.create(); cpu.setLayers(layers);
    const src = { data, w: c.width, h: c.height };
    const tgt = { w: Math.round(c.width * 2.25), h: Math.round(c.height * 2.25) };
    let t0 = performance.now(); const a = await gpu.upscale(src, tgt, {}); const tg = performance.now() - t0;
    t0 = performance.now(); const bb = await cpu.upscale(src, tgt, {}); const tc = performance.now() - t0;
    let mx = 0, se = 0; for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - bb[i]); mx = Math.max(mx, d); se += d * d; }
    // raw 4x on CPU for comparison with numpy reference
    const raw = await cpu.raw4x(src);
    const u8 = new Uint8Array(raw.length); for (let i = 0; i < raw.length; i++) u8[i] = Math.round(raw[i] * 255);
    let s = ''; for (let i = 0; i < u8.length; i += 8192) s += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
    return { tg, tc, mx: mx * 255, psnr: 10 * Math.log10(1 / (se / a.length)), threads: cpu.threads, raw: btoa(s), w: c.width * 4, h: c.height * 4 };
  }, png);
  console.log('gpu ms', r.tg.toFixed(0), 'cpu ms', r.tc.toFixed(0), 'threads', r.threads, 'GPU vs CPU maxdiff(255)', r.mx.toFixed(2), 'PSNR', r.psnr.toFixed(1));
  fs.writeFileSync(process.env.OUT, Buffer.from(r.raw, 'base64'));
  await b.close();
})();
