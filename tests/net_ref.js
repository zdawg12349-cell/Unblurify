// Checks the JS network graphs (CPU executor, run in Node) against PyTorch reference outputs.
// usage: node tests/net_ref.js <refdir> <net: retinaface|bisenet|gfpgan>
const fs = require('fs'), path = require('path'), vm = require('vm');
global.window = global;
global.atob = (s) => Buffer.from(s, 'base64').toString('binary');
const APP = path.resolve(__dirname, '../app/js');
for (const f of ['nets.js', 'netdefs.js', 'netcpu.js']) vm.runInThisContext(fs.readFileSync(path.join(APP, f), 'utf8'), { filename: f });
window.UnblurifyNets.nodeLoad = async (name) => {
  vm.runInThisContext(fs.readFileSync(path.join(APP, 'nets', name + '.js'), 'utf8'));
  const meta = window.UNBLURIFY_NETS[name];
  const bytes = new Uint8Array(meta.bytes + 8);
  let off = 0;
  const save = window.UnblurifyNets.chunk;
  for (let i = 0; i < meta.chunks; i++) {
    window.UnblurifyNets.chunk = (n, j, b64) => { const b = Buffer.from(b64, 'base64'); bytes.set(b, off); off += b.length; };
    vm.runInThisContext(fs.readFileSync(path.join(APP, 'nets', name + '.' + i + '.js'), 'utf8'));
  }
  window.UnblurifyNets.chunk = save;
  return window.UnblurifyNets.decodeNet(meta, bytes);
};
const REF = process.argv[2], NET = process.argv[3];
const rd = (n) => { const b = fs.readFileSync(path.join(REF, n + '.bin')); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
function cmp(name, a, b) {
  let se = 0, mx = 0, ref = 0;
  for (let i = 0; i < b.length; i++) { const d = a[i] - b[i]; se += d * d; mx = Math.max(mx, Math.abs(d)); ref = Math.max(ref, Math.abs(b[i])); }
  console.log(`${name}: n=${b.length} (got ${a.length}) rmse=${Math.sqrt(se / b.length).toExponential(3)} maxabs=${mx.toExponential(3)} refmax=${ref.toFixed(3)}`);
}
(async () => {
  const D = window.UnblurifyNetDefs;
  const T = await window.UnblurifyNets.load(NET);
  const ex = window.UnblurifyNetCPU.create();
  const t0 = Date.now();
  if (NET === 'retinaface') {
    const inp = rd('rf_in');
    ex.upload('img', { c: 3, h: 640, w: 864, data: inp });
    const g = D.retinaface(T);
    await ex.run(g);
    for (let i = 0; i < 3; i++) for (const k of ['cls', 'box', 'ldm']) cmp(k + i, ex.download(k + i).data, rd('rf_' + k + i));
  } else if (NET === 'bisenet') {
    ex.upload('x', { c: 3, h: 512, w: 512, data: rd('bs_in') });
    await ex.run(D.bisenet(T));
    cmp('logits', ex.download('logits').data, rd('bs_logits'));
  } else if (NET === 'gfpgan') {
    ex.upload('x', { c: 3, h: 512, w: 512, data: rd('gf_in') });
    await ex.run(D.gfpganEncoder(T));
    const f4 = ex.download('f4').data;
    cmp('f4', f4, rd('gf_f4'));
    const style = D.gfpganStyle(T, f4);
    cmp('style', style, rd('gf_style'));
    ex.upload('const', { c: 512, h: 4, w: 4, data: T['stylegan_decoder.constant_input.weight'].data() });
    const g = D.gfpganDecoder(T, style, { noise: 0 });
    await ex.run(g);
    cmp('image', ex.download(g.outputs[0]).data, rd('gf_out'));
  }
  console.log('secs', (Date.now() - t0) / 1000);
})();
