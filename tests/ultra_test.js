// Runs the Ultra (RRDB x4plus) upscaler on an image in headless Chromium and saves the result.
// usage: node tests/ultra_test.js <in.png|jpg> <out.png> [targetW targetH]
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const [IN, OUT, TW, TH] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--enable-unsafe-swiftshader'] });
  const p = await b.newPage();
  p.on('pageerror', (e) => console.log('PAGEERROR', e.message));
  const js = (n) => `<script src="file://${path.resolve(__dirname, '../app/js/' + n)}"></script>`;
  fs.writeFileSync('/tmp/ultra_test.html', '<html><body>' + ['engine-gl.js', 'resample.js', 'nets.js', 'netdefs.js', 'netgl.js', 'netcpu.js', 'ultra.js'].map(js).join('') + '</body></html>');
  await p.goto('file:///tmp/ultra_test.html');
  const dataUrl = 'data:image/' + (IN.endsWith('png') ? 'png' : 'jpeg') + ';base64,' + fs.readFileSync(IN).toString('base64');
  const r = await p.evaluate(async ({ dataUrl, TW, TH }) => {
    const img = new Image(); img.src = dataUrl; await img.decode();
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0);
    const id = ctx.getImageData(0, 0, c.width, c.height).data, n = c.width * c.height, rgb = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) rgb[i * 3 + k] = id[i * 4 + k] / 255;
    const tw = TW ? +TW : c.width * 4, th = TH ? +TH : c.height * 4;
    await window.UnblurifyUltra.load();
    const t0 = performance.now();
    const out = await window.UnblurifyUltra.upscale({ data: rgb, w: c.width, h: c.height }, { w: tw, h: th }, {});
    const secs = (performance.now() - t0) / 1000;
    const oc = document.createElement('canvas'); oc.width = tw; oc.height = th;
    const o = oc.getContext('2d').createImageData(tw, th);
    for (let i = 0; i < tw * th; i++) { for (let k = 0; k < 3; k++) o.data[i * 4 + k] = Math.round(out[i * 3 + k] * 255); o.data[i * 4 + 3] = 255; }
    oc.getContext('2d').putImageData(o, 0, 0);
    return { secs, kind: window.UnblurifyUltra.kind(), png: oc.toDataURL('image/png'), pxs: n / secs };
  }, { dataUrl, TW, TH });
  fs.writeFileSync(OUT, Buffer.from(r.png.split(',')[1], 'base64'));
  console.log('engine', r.kind, 'secs', r.secs.toFixed(1), 'input px/s', r.pxs.toFixed(0));
  await b.close();
})();
