const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const args = process.argv[2] ? process.argv[2].split(' ') : [];
  const b = await chromium.launch({ args });
  const p = await b.newPage();
  p.on('console', m => console.log('PAGE:', m.text()));
  p.on('pageerror', e => console.log('ERR:', e.message));
  await p.setContent('<html><body></body></html>');
  for (const f of ['weights.js','model.js','engine-gl.js']) await p.addScriptTag({ path: require('path').resolve(__dirname, '../app/js/' + f) });
  const png = fs.readFileSync(process.env.IMG).toString('base64');
  const res = await p.evaluate(async (png) => {
    const img = new Image(); img.src = 'data:image/png;base64,' + png; await img.decode();
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0);
    const id = ctx.getImageData(0, 0, c.width, c.height).data;
    const data = new Float32Array(c.width * c.height * 3);
    for (let i = 0; i < c.width * c.height; i++) for (let k = 0; k < 3; k++) data[i*3+k] = id[i*4+k] / 255;
    let eng; try { eng = UnblurifyGL.create(); } catch (e) { return { err: e.message }; }
    eng.setLayers(UnblurifyModel.getLayers(0.5));
    const t0 = performance.now();
    const out = await eng.raw4x({ data, w: c.width, h: c.height });
    const ms = performance.now() - t0;
    const u8 = new Uint8Array(out.length); for (let i = 0; i < out.length; i++) u8[i] = Math.round(out[i] * 255);
    let s = ''; for (let i = 0; i < u8.length; i += 8192) s += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
    return { renderer: eng.renderer, ms, w: c.width * 4, h: c.height * 4, b64: btoa(s) };
  }, png);
  if (res.err) { console.log('ERROR', res.err); await b.close(); return; }
  console.log(res.renderer, res.ms.toFixed(0) + 'ms', res.w, res.h);
  fs.writeFileSync(process.env.OUT, Buffer.from(res.b64, 'base64'));
  await b.close();
})();
