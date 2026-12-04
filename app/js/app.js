/* Unblurify - main controller. */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const A = window.UnblurifyAnalyze, RF = window.UnblurifyRefine, RS = window.UnblurifyResample, TX = window.UnblurifyText;

  const state = {
    img: null, boxes: [], scan: null, option: null, result: null,
    engine: null, gpu: null, cpu: null, engineError: null,
    mapImgs: {}, mapShown: 'none', selBox: -1, drawMode: false, abort: null, busy: false
  };
  let boxSeq = 1;

  // ---------------- engine ----------------
  function initEngine() {
    const badge = $('engineBadge'), txt = $('engineText');
    try {
      state.gpu = window.UnblurifyGL.create();
      badge.className = 'engine gpu';
      txt.textContent = 'GPU engine: ' + state.gpu.renderer;
    } catch (e) {
      state.engineError = e.message;
      badge.className = 'engine cpu';
      txt.textContent = 'CPU engine (' + (navigator.hardwareConcurrency || 4) + ' threads) — GPU unavailable: ' + e.message;
    }
  }
  function getEngine() {
    const want = $('engineSel').value;
    if (want !== 'cpu' && state.gpu && !state.gpu.lost) return state.gpu;
    if (!state.cpu) state.cpu = window.UnblurifyCPU.create();
    return state.cpu;
  }
  let layersFor = null, layersCache = null;
  function setModel(engine, denoise) {
    const key = denoise.toFixed(3) + engine.kind;
    if (engine._modelKey === key) return;
    if (layersFor !== denoise) { layersCache = window.UnblurifyModel.getLayers(denoise); layersFor = denoise; }
    engine.setLayers(layersCache);
    engine._modelKey = key;
  }

  // ---------------- phases ----------------
  function show(phase) {
    for (const p of document.querySelectorAll('.phase')) p.classList.toggle('active', p.id === phase);
    $('panel').scrollTop = 0;
  }
  function screen(id) { for (const s of document.querySelectorAll('.screen')) s.classList.toggle('active', s.id === id); }

  function modal(title, text, buttons) {
    return new Promise((resolve) => {
      $('modalTitle').textContent = title;
      $('modalText').textContent = text;
      const box = $('modalBtns');
      box.innerHTML = '';
      for (const b of buttons) {
        const el = document.createElement('button');
        el.className = 'btn ' + (b.cls || '');
        el.textContent = b.label;
        el.onclick = () => { $('modal').hidden = true; resolve(b.value); };
        box.appendChild(el);
      }
      $('modal').hidden = false;
    });
  }

  // ---------------- viewer ----------------
  const viewer = new window.UnblurifyViewer({
    viewer: $('viewer'), stage: $('stage'), before: $('cvBefore'), after: $('cvAfter'), overlay: $('cvOverlay'),
    divider: $('divider'), zoomLabel: $('zoomLabel'), info: $('viewerInfo')
  });
  $('zoomIn').onclick = () => viewer.setZoom(viewer.zoom * 1.25);
  $('zoomOut').onclick = () => viewer.setZoom(viewer.zoom / 1.25);
  $('zoomFit').onclick = () => viewer.fitView();
  $('zoom100').onclick = () => {
    const after = $('cvAfter');
    const px = state.result ? after.width : state.img.w;
    viewer.setZoom(viewer.w / px);
  };
  for (const c of document.querySelectorAll('#viewChips .chip')) c.onclick = () => {
    for (const d of document.querySelectorAll('#viewChips .chip')) d.classList.toggle('active', d === c);
    viewer.setMode(c.dataset.view);
  };
  for (const c of document.querySelectorAll('#mapChips .chip')) c.onclick = () => {
    for (const d of document.querySelectorAll('#mapChips .chip')) d.classList.toggle('active', d === c);
    state.mapShown = c.dataset.map;
    drawOverlay();
  };

  function overlayK() {
    // overlay canvas pixels per original pixel
    const w = state.img.w, h = state.img.h;
    return Math.max(1, Math.min(4, Math.ceil(1600 / Math.max(w, h))));
  }
  function resetOverlay() {
    const ov = $('cvOverlay'), k = overlayK();
    ov.width = state.img.w * k; ov.height = state.img.h * k;
  }

  function drawOverlay() {
    if (!state.img) return;
    const ov = $('cvOverlay'), ctx = ov.getContext('2d');
    const k = ov.width / state.img.w;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, ov.width, ov.height);
    if (state.mapShown !== 'none' && state.mapImgs[state.mapShown]) {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(state.mapImgs[state.mapShown], 0, 0, ov.width, ov.height);
    }
    const inText = $('phaseText').classList.contains('active');
    if (!inText && !state.showBoxesAlways) return;
    state.boxes.forEach((b, i) => {
      const sel = i === state.selBox;
      if (b.match && b.match.ok && b.preview) TX.drawPreview(ctx, b.match, k, 'rgba(' + b.match.fg.map(v => Math.round(v * 255)).join(',') + ',0.92)');
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.lineWidth = Math.max(1.5, k * 0.8);
      ctx.strokeStyle = sel ? '#ffcc4d' : 'rgba(255,204,77,.75)';
      ctx.setLineDash(sel ? [] : [6, 4]);
      ctx.strokeRect(b.x * k, b.y * k, b.w * k, b.h * k);
      ctx.setLineDash([]);
      const r = Math.max(9, 7 * k);
      ctx.fillStyle = '#ffcc4d';
      ctx.beginPath(); ctx.arc(b.x * k, b.y * k, r, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#000'; ctx.font = 'bold ' + Math.round(r * 1.1) + 'px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(String(i + 1), b.x * k, b.y * k + 1);
      if (sel) { ctx.fillStyle = '#ffcc4d'; ctx.fillRect((b.x + b.w) * k - r * 0.6, (b.y + b.h) * k - r * 0.6, r * 1.2, r * 1.2); }
    });
  }

  // ---------------- loading ----------------
  async function loadFile(file) {
    if (!file || !/^image\//.test(file.type || 'image/')) { await modal('Not an image', 'Please choose a picture file (JPG, PNG, WEBP…).', [{ label: 'OK', value: 1 }]); return; }
    const buffer = await file.arrayBuffer();
    const url = URL.createObjectURL(file);
    const im = new Image();
    im.src = url;
    try { await im.decode(); } catch (e) { await modal('Could not open image', 'This file could not be decoded by your browser.', [{ label: 'OK', value: 1 }]); return; }
    const w = im.naturalWidth, h = im.naturalHeight;
    if (w * h > 40e6) { await modal('Image too large', 'This image is ' + (w * h / 1e6).toFixed(1) + ' MP. Unblurify handles up to 40 MP.', [{ label: 'OK', value: 1 }]); return; }
    const c = $('cvBefore');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(im, 0, 0);
    URL.revokeObjectURL(url);
    const d = ctx.getImageData(0, 0, w, h).data;
    const n = w * h, rgb = new Float32Array(n * 3);
    let alpha = null;
    for (let i = 0; i < n; i++) {
      rgb[i * 3] = d[i * 4] / 255; rgb[i * 3 + 1] = d[i * 4 + 1] / 255; rgb[i * 3 + 2] = d[i * 4 + 2] / 255;
      if (d[i * 4 + 3] !== 255 && !alpha) { alpha = new Float32Array(n); for (let j = 0; j < i; j++) alpha[j] = 1; }
      if (alpha) alpha[i] = d[i * 4 + 3] / 255;
    }
    state.img = { rgb: rgb, alpha: alpha, w: w, h: h, name: file.name || 'pasted-image.png', fileType: file.type || 'image/png', fileSize: file.size || buffer.byteLength, buffer: buffer };
    state.boxes = []; state.scan = null; state.result = null; state.option = null; state.mapImgs = {}; state.mapShown = 'none'; state.selBox = -1;
    $('cvAfter').width = 1; $('cvAfter').height = 1;
    screen('screenWork');
    viewer.infoScale = 1;
    viewer.setMode('single');
    viewer.before.style.display = '';
    viewer.after.style.display = 'none';
    viewer.setSize(w, h);
    resetOverlay();
    $('mapChips').hidden = true; $('viewChips').hidden = true;
    for (const d2 of document.querySelectorAll('#mapChips .chip')) d2.classList.toggle('active', d2.dataset.map === 'none');
    $('fileName').textContent = state.img.name;
    const cls = A.classify(w, h);
    $('fileMeta').textContent = w + ' × ' + h + ' px · ' + A.fmtBytes(state.img.fileSize) + ' · ' + (state.img.fileType.replace('image/', '').toUpperCase());
    updateTextSummary();
    show('phaseReady');
    drawOverlay();
    const ans = await modal('Is there any text in this picture?', 'If the picture has words in it (signs, titles, captions, game menus…), Unblurify can rebuild them perfectly sharp. You just draw a box around each bit of text and type what it says.', [
      { label: 'No text', value: false, cls: 'ghost' }, { label: 'Yes, there is text', value: true, cls: 'primary' }]);
    if (ans) enterTextMode(true);
  }

  // ---------------- text boxes ----------------
  function updateTextSummary() {
    const n = state.boxes.filter(b => b.text && b.text.trim()).length;
    $('textSummary').textContent = state.boxes.length ? state.boxes.length + ' box' + (state.boxes.length > 1 ? 'es' : '') + ', ' + n + ' with text typed in.' : 'No text boxes.';
  }

  function enterTextMode(startDrawing) {
    show('phaseText');
    viewer.setMode('single'); viewer.before.style.display = ''; viewer.after.style.display = 'none';
    renderBoxList();
    if (startDrawing && !state.boxes.length) setDrawMode(true);
    drawOverlay();
  }
  function setDrawMode(on) {
    state.drawMode = on;
    $('drawHint').hidden = !on;
    $('viewer').classList.toggle('drawing', on);
  }

  let dragBox = null;
  viewer.drawHandler = function (type, lx, ly) {
    if (!$('phaseText').classList.contains('active') || !state.img) return false;
    const x = lx * state.img.w / viewer.w, y = ly * state.img.h / viewer.h;
    const k = $('cvOverlay').width / state.img.w;
    if (type === 'hover') {
      let cur = state.drawMode ? 'crosshair' : '';
      const b = state.boxes[state.selBox];
      if (!cur && b) {
        const hs = Math.max(9, 7 * k) / k;
        if (Math.abs(x - (b.x + b.w)) < hs && Math.abs(y - (b.y + b.h)) < hs) cur = 'nwse-resize';
        else if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) cur = 'move';
      }
      $('viewer').style.cursor = cur;
      return false;
    }
    if (type === 'down') {
      if (state.drawMode) {
        const b = newBox(x, y);
        dragBox = { mode: 'new', b: b, x0: x, y0: y };
        return true;
      }
      // resize handle of selected box
      const sb = state.boxes[state.selBox];
      const hs = Math.max(9, 7 * k) / k;
      if (sb && Math.abs(x - (sb.x + sb.w)) < hs && Math.abs(y - (sb.y + sb.h)) < hs) { dragBox = { mode: 'resize', b: sb }; return true; }
      for (let i = state.boxes.length - 1; i >= 0; i--) {
        const b = state.boxes[i];
        if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
          selectBox(i);
          dragBox = { mode: 'move', b: b, dx: x - b.x, dy: y - b.y };
          return true;
        }
      }
      return false;
    }
    if (!dragBox) return false;
    const b = dragBox.b;
    const W = state.img.w, H = state.img.h;
    if (dragBox.mode === 'new') {
      b.x = Math.max(0, Math.min(x, dragBox.x0)); b.y = Math.max(0, Math.min(y, dragBox.y0));
      b.w = Math.min(W, Math.max(x, dragBox.x0)) - b.x; b.h = Math.min(H, Math.max(y, dragBox.y0)) - b.y;
    } else if (dragBox.mode === 'move') {
      b.x = Math.max(0, Math.min(W - b.w, x - dragBox.dx)); b.y = Math.max(0, Math.min(H - b.h, y - dragBox.dy));
    } else if (dragBox.mode === 'resize') {
      b.w = Math.max(3, Math.min(W - b.x, x - b.x)); b.h = Math.max(3, Math.min(H - b.y, y - b.y));
    }
    b.match = null;
    if (type === 'up') {
      if (dragBox.mode === 'new') {
        setDrawMode(false);
        if (b.w < 3 || b.h < 3) { state.boxes.splice(state.boxes.indexOf(b), 1); state.selBox = -1; }
      }
      dragBox = null;
      renderBoxList();
      const ta = document.querySelector('.boxcard.sel textarea');
      if (ta && !ta.value) ta.focus();
    }
    drawOverlay();
    return true;
  };

  function newBox(x, y) {
    const b = { id: boxSeq++, x: x, y: y, w: 0, h: 0, text: '', font: 'auto', weight: 'auto', italic: 'auto', angle: 'auto', align: 'auto', color: 'auto', caps: false, match: null, preview: true };
    state.boxes.push(b);
    state.selBox = state.boxes.length - 1;
    return b;
  }
  function selectBox(i) { state.selBox = i; renderBoxList(); drawOverlay(); }

  function renderBoxList() {
    const list = $('boxList');
    list.innerHTML = '';
    const fonts = TX.availableFonts();
    state.boxes.forEach((b, i) => {
      const el = document.createElement('div');
      el.className = 'boxcard' + (i === state.selBox ? ' sel' : '');
      const fontOpts = '<option value="auto">Auto-detect</option>' + fonts.map(f => '<option' + (b.font === f.family ? ' selected' : '') + '>' + f.family + '</option>').join('');
      const sel = (v, opts) => opts.map(o => '<option value="' + o[0] + '"' + (String(v) === String(o[0]) ? ' selected' : '') + '>' + o[1] + '</option>').join('');
      el.innerHTML =
        '<div class="hdr"><div><span class="num">' + (i + 1) + '</span><b>Text box</b></div><button class="btn small danger" data-act="del">Delete</button></div>' +
        '<textarea placeholder="Type exactly what this text says (use Enter for a new line)">' + escapeHtml(b.text) + '</textarea>' +
        '<div class="grid">' +
        '<label>Font<select data-k="font">' + fontOpts + '</select></label>' +
        '<label>Thickness<select data-k="weight">' + sel(b.weight, [['auto', 'Auto'], [400, 'Regular'], [700, 'Bold'], [900, 'Black']]) + '</select></label>' +
        '<label>Slant<select data-k="italic">' + sel(b.italic, [['auto', 'Auto'], [false, 'Upright'], [true, 'Italic']]) + '</select></label>' +
        '<label>Alignment<select data-k="align">' + sel(b.align, [['auto', 'Auto'], ['left', 'Left'], ['center', 'Center'], ['right', 'Right']]) + '</select></label>' +
        '<label>Angle (°)<input type="text" data-k="angle" value="' + b.angle + '" placeholder="auto"></label>' +
        '<label>Text colour<div class="colrow"><select data-k="colorMode"><option value="auto"' + (b.color === 'auto' ? ' selected' : '') + '>Auto</option><option value="custom"' + (b.color !== 'auto' ? ' selected' : '') + '>Pick</option></select><input type="color" data-k="color" value="' + (b.color !== 'auto' ? b.color : (b.match && b.match.ok ? TX.rgbToHex(b.match.fg) : '#ffffff')) + '"></div></label>' +
        '</div>' +
        '<label class="checkline"><input type="checkbox" data-k="caps"' + (b.caps ? ' checked' : '') + '> ALL CAPS</label>' +
        '<label class="checkline"><input type="checkbox" data-k="preview"' + (b.preview ? ' checked' : '') + '> Show preview on picture</label>' +
        '<button class="btn small" data-act="match">Auto-match font &amp; preview</button>' +
        '<div class="match">' + matchText(b) + '</div>' +
        '<div class="alts"></div>';
      el.addEventListener('pointerdown', () => { if (state.selBox !== i) { state.selBox = i; for (const c of list.children) c.classList.toggle('sel', c === el); drawOverlay(); } });
      const ta = el.querySelector('textarea');
      ta.addEventListener('input', () => { b.text = ta.value; b.match = null; el.querySelector('.match').innerHTML = matchText(b); updateTextSummary(); drawOverlay(); scheduleMatch(b, el); });
      for (const inp of el.querySelectorAll('[data-k]')) {
        inp.addEventListener('change', () => {
          const k = inp.dataset.k;
          if (k === 'caps' || k === 'preview') b[k] = inp.checked;
          else if (k === 'italic') b.italic = inp.value === 'auto' ? 'auto' : inp.value === 'true';
          else if (k === 'colorMode') b.color = inp.value === 'auto' ? 'auto' : el.querySelector('[data-k=color]').value;
          else if (k === 'color') { b.color = inp.value; el.querySelector('[data-k=colorMode]').value = 'custom'; }
          else if (k === 'angle') b.angle = inp.value.trim() === '' || inp.value.trim().toLowerCase() === 'auto' ? 'auto' : (parseFloat(inp.value) || 0);
          else b[k] = inp.value;
          if (k !== 'preview') { b.match = null; scheduleMatch(b, el); }
          el.querySelector('.match').innerHTML = matchText(b);
          drawOverlay();
        });
      }
      el.querySelector('[data-act=del]').onclick = (e) => { e.stopPropagation(); state.boxes.splice(i, 1); state.selBox = Math.min(state.selBox, state.boxes.length - 1); renderBoxList(); updateTextSummary(); drawOverlay(); };
      el.querySelector('[data-act=match]').onclick = () => runMatch(b, el);
      renderAlts(b, el);
      list.appendChild(el);
    });
    updateTextSummary();
  }
  const matchTimers = new Map();
  function scheduleMatch(b, el) {
    clearTimeout(matchTimers.get(b));
    if (!b.text || !b.text.trim()) return;
    matchTimers.set(b, setTimeout(() => runMatch(b, el), 900));
  }
  async function runMatch(b, el) {
    if (!b.text || !b.text.trim()) { b.match = { ok: false, reason: 'Type what the text says first.' }; if (el) el.querySelector('.match').innerHTML = matchText(b); return null; }
    const token = {}; b._token = token;
    const out = el && el.querySelector('.match');
    if (out) out.innerHTML = 'Analysing…';
    const m = await TX.match(state.img, b, (s) => { if (out && b._token === token) out.innerHTML = 'Analysing: ' + s; });
    if (b._token !== token) return b.match;
    b.match = m;
    if (out) { out.innerHTML = matchText(b); out.classList.toggle('err', !m.ok); }
    if (el && m.ok && b.color === 'auto') { const ci = el.querySelector('[data-k=color]'); if (ci) ci.value = TX.rgbToHex(m.fg); }
    if (el) renderAlts(b, el);
    drawOverlay();
    return m;
  }
  function renderAlts(b, el) {
    const box = el.querySelector('.alts');
    if (!box) return;
    box.innerHTML = '';
    if (!b.match || !b.match.ok || !b.match.ranking) return;
    const lab = document.createElement('div');
    lab.className = 'muted small'; lab.textContent = 'Not quite right? Try a close match:';
    box.appendChild(lab);
    const wn = { 400: 'Regular', 700: 'Bold', 800: 'ExtraBold', 900: 'Black' };
    for (const r of b.match.ranking.slice(1, 7)) {
      const c = document.createElement('button');
      c.className = 'chip';
      c.style.fontFamily = '"' + r.family + '"'; c.style.fontWeight = r.weight; c.style.fontStyle = r.italic ? 'italic' : 'normal';
      c.textContent = r.family + ' ' + (wn[r.weight] || r.weight) + (r.italic ? ' Italic' : '');
      c.onclick = () => { b.font = r.family; b.weight = r.weight; b.italic = r.italic; b.match = null; renderBoxList(); const card = document.querySelectorAll('#boxList .boxcard')[state.boxes.indexOf(b)]; runMatch(b, card); };
      box.appendChild(c);
    }
    if (b.font !== 'auto') {
      const c = document.createElement('button');
      c.className = 'chip'; c.textContent = '↺ Back to auto-detect';
      c.onclick = () => { b.font = 'auto'; b.weight = 'auto'; b.italic = 'auto'; b.match = null; renderBoxList(); const card = document.querySelectorAll('#boxList .boxcard')[state.boxes.indexOf(b)]; runMatch(b, card); };
      box.appendChild(c);
    }
  }
  function matchText(b) {
    if (!b.match) return b.text && b.text.trim() ? 'Not matched yet — it will auto-match in a moment.' : 'Draw the box tightly around the text, then type it above.';
    if (!b.match.ok) return '<b>⚠</b> ' + b.match.reason;
    const m = b.match;
    return 'Matched <b>' + m.family + ' ' + ({ 400: 'Regular', 700: 'Bold', 800: 'ExtraBold', 900: 'Black' }[m.weight] || m.weight) + (m.italic ? ' Italic' : '') + '</b> · ' +
      m.sizePx.toFixed(1) + ' px tall · ' + (Math.abs(m.angle) > 0.2 ? m.angle.toFixed(1) + '° · ' : '') + 'colour ' + TX.rgbToHex(m.fg) + ' · fit ' + Math.round(m.score * 100) + '%';
  }
  function escapeHtml(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  $('addTextBtn').onclick = () => setDrawMode(true);
  $('textDoneBtn').onclick = () => {
    setDrawMode(false);
    state.boxes = state.boxes.filter(b => b.w >= 3 && b.h >= 3);
    updateTextSummary();
    if (state.scan) showChoose(); else show('phaseReady');
    drawOverlay();
  };
  $('editTextBtn').onclick = () => enterTextMode(false);

  // ---------------- logging helpers ----------------
  function makeLogger(el) {
    const t0 = performance.now();
    el.innerHTML = '';
    return function (msg, kind) {
      const line = document.createElement('div');
      const t = ((performance.now() - t0) / 1000).toFixed(2).padStart(6, ' ');
      line.innerHTML = '<span class="ts">[' + t + 's]</span> <span class="' + (kind || '') + '">' + escapeHtml(msg) + '</span>';
      el.appendChild(line);
      el.scrollTop = el.scrollHeight;
    };
  }
  function makeStages(el, defs) {
    el.innerHTML = '';
    const items = defs.map((d) => {
      const li = document.createElement('li');
      li.innerHTML = '<span class="st"></span><span class="t"><b>' + d[0] + '</b><small>' + d[1] + '</small><span class="mini"><i></i></span></span>';
      el.appendChild(li);
      return li;
    });
    return {
      set: function (i, st) { items[i].className = st === 'run' ? 'run' : st === 'done' ? 'done' : st === 'skip' ? 'skip' : ''; if (st === 'run') items[i].scrollIntoView({ block: 'nearest' }); },
      prog: function (i, f) { items[i].querySelector('.mini i').style.width = Math.round(f * 100) + '%'; },
      note: function (i, s) { items[i].querySelector('small').textContent = s; }
    };
  }

  // ---------------- scan ----------------
  const SCAN_STAGES = [
    ['File forensics', 'Format, compression tables, metadata'],
    ['Resolution detection', 'Pixel grid, aspect ratio, resolution class'],
    ['Gradient field', 'Sobel edge map of every pixel'],
    ['Noise & compression', 'Sensor noise and JPEG block analysis'],
    ['Sharpness profiling', 'Measures real edge widths to find the true detail level'],
    ['Colour analysis', 'Tone range, colour cast, saturation'],
    ['Text detection', 'Looks for letter-like stroke patterns'],
    ['Engine calibration', 'Picks AI settings and benchmarks this device']
  ];

  async function runScan() {
    if (state.busy) return;
    state.busy = true;
    show('phaseScan');
    $('scanfx').hidden = false;
    const st = makeStages($('scanStages'), SCAN_STAGES);
    const log = makeLogger($('scanConsole'));
    log('Unblurify deep scan started', 'hi');
    try {
      const engine = getEngine();
      setModel(engine, 0.5);
      const res = await A.scan(state.img, {
        log: log,
        stage: (i, s) => { st.set(i, s); },
        onMap: (name, id) => {
          const c = document.createElement('canvas'); c.width = id.width; c.height = id.height;
          c.getContext('2d').putImageData(id, 0, 0);
          state.mapImgs[name] = c;
          $('mapChips').hidden = false;
        },
        benchmark: async () => {
          const s = engine.kind === 'gpu' ? 128 : 40;
          const bw = Math.min(s, state.img.w), bh = Math.min(s, state.img.h);
          const x0 = Math.floor((state.img.w - bw) / 2), y0 = Math.floor((state.img.h - bh) / 2);
          const data = new Float32Array(bw * bh * 3);
          for (let y = 0; y < bh; y++) data.set(state.img.rgb.subarray(((y0 + y) * state.img.w + x0) * 3, ((y0 + y) * state.img.w + x0 + bw) * 3), y * bw * 3);
          await engine.raw4x({ data: data, w: bw, h: bh }); // warm-up (shader compile)
          const t0 = performance.now();
          await engine.raw4x({ data: data, w: bw, h: bh });
          return (bw * bh) / ((performance.now() - t0) / 1000);
        }
      });
      res.engineKind = engine.kind;
      state.scan = res;
      $('dnRange').value = Math.round(res.denoise * 100);
      updateSliders();
      await sleep(350);
      showChoose();
    } catch (e) {
      console.error(e);
      log('Scan failed: ' + e.message, 'warn');
      await modal('Scan failed', e.message, [{ label: 'OK', value: 1 }]);
      show('phaseReady');
    } finally {
      $('scanfx').hidden = true;
      state.busy = false;
    }
  }
  $('scanBtn').onclick = runScan;

  /** Blur rescue: shrink a very blurry input to its real detail level first, so the network sees crisp pixels. */
  function rescueFactor(opt) {
    const s = state.scan, mode = $('rescueSel').value;
    if (!s || mode === 'off') return 1;
    if (mode === 'auto' && s.detailFactor >= 0.65) return 1;
    const f = Math.max(opt.scale / 4, Math.min(1, s.detailFactor * 1.35));
    return f > 0.97 ? 1 : f;
  }

  function estimateSeconds(opt) {
    const s = state.scan;
    if (!s || !s.speed) return null;
    const engine = getEngine();
    const f = rescueFactor(opt), pw = Math.round(s.w * f), ph = Math.round(s.h * f);
    const tiles = window.UnblurifyGL.planTiles(pw, ph, engine.coreFor(opt.w / pw), window.UnblurifyGL.MARGIN, opt.w / pw, opt.h / ph, { w: opt.w, h: opt.h });
    const work = tiles.reduce((a, t) => a + t.tw * t.th, 0);
    let speed = engine.kind === s.engineKind ? s.speed : s.speed / (engine.kind === 'cpu' ? 20 : 0.05);
    if (engine.kind === 'cpu') speed *= Math.min(engine.threads || 1, tiles.length) * 0.85; // tiles run in parallel workers
    return work / speed + opt.w * opt.h * 1.6e-6 + state.boxes.length * 2 + 1;
  }
  function fmtTime(sec) {
    if (sec == null) return '?';
    if (sec < 60) return Math.max(1, Math.round(sec)) + ' s';
    const m = Math.floor(sec / 60), s = Math.round(sec % 60);
    return m + ' min ' + (s ? s + ' s' : '');
  }

  function metric(k, v, sub, wide) { return '<div class="metric' + (wide ? ' wide' : '') + '"><div class="k">' + k + '</div><div class="v">' + v + (sub ? ' <small>' + sub + '</small>' : '') + '</div></div>'; }

  function showChoose() {
    const s = state.scan;
    show('phaseChoose');
    $('resBig').textContent = s.cls.tier.name;
    $('resDims').textContent = s.w + ' × ' + s.h + ' pixels' + (s.cls.tier.tag ? ' · ' + s.cls.tier.tag : '') + ' · ' + s.cls.mp.toFixed(2) + ' MP';
    $('metrics').innerHTML =
      metric('Real detail level', '~' + s.effectiveP + 'p', s.edgeWidth ? 'edges ' + s.edgeWidth.toFixed(1) + ' px wide' : '') +
      metric('Sharpness', s.blurLevel) +
      metric('Noise', s.noise.toFixed(1), s.noise < 1.5 ? 'clean' : s.noise < 3.5 ? 'light' : s.noise < 7 ? 'noticeable' : 'heavy') +
      metric('Compression', s.jpeg && s.jpeg.quality ? 'JPEG Q' + s.jpeg.quality : (state.img.fileType.split('/')[1] || '').toUpperCase(), s.blockiness > 1.15 ? 'blocky' : '') +
      metric('Colour', s.color.cast) +
      metric('Text', s.text.likely ? 'likely' : 'not obvious', state.boxes.length ? state.boxes.length + ' box(es)' : '');
    const box = $('options');
    box.innerHTML = '';
    if (!s.options.length) {
      box.innerHTML = '<div class="card muted">This image is already very high resolution — there is no bigger standard size Unblurify can make within the memory limits of a browser.</div>';
    }
    const recMax = s.detailFactor < 0.6 ? 2.3 : 3.1;
    let rec = null;
    for (const o of s.options) if (o.scale <= recMax + 1e-6 && !o.beyondAI) rec = o;
    if (!rec && s.options.length) rec = s.options[0];
    for (const o of s.options) {
      const el = document.createElement('button');
      el.className = 'opt';
      const est = estimateSeconds(o);
      el.innerHTML = '<div class="res">' + o.title + '</div><div class="info"><b>' + o.w + ' × ' + o.h + '</b> · ' + o.scale.toFixed(2).replace(/\.?0+$/, '') + '× bigger<br>' + (o.tag ? o.tag + ' · ' : '') + 'about ' + fmtTime(est) + '</div>' +
        (o === rec ? '<span class="badge best">Recommended</span>' : o.beyondAI ? '<span class="badge warn">Beyond 4× AI</span>' : '');
      el.onclick = () => {
        state.option = o;
        for (const c of box.children) c.classList.toggle('sel', c === el);
        $('upgradeBtn').disabled = false;
        $('upgradeBtn').textContent = 'UPGRADE TO ' + o.title.toUpperCase();
      };
      box.appendChild(el);
      if (state.option && state.option.id === o.id) el.click();
    }
    if (!state.option || !s.options.some(o => o.id === state.option.id)) { $('upgradeBtn').disabled = true; $('upgradeBtn').textContent = 'Choose a resolution'; }
  }
  $('backReadyBtn').onclick = () => show('phaseReady');

  function updateSliders() {
    $('dnVal').textContent = $('dnRange').value + '%';
    $('shVal').textContent = $('shRange').value + '%';
    $('flVal').textContent = $('flRange').value + '%';
  }
  for (const id of ['dnRange', 'shRange', 'flRange']) $(id).addEventListener('input', updateSliders);
  $('engineSel').addEventListener('change', () => { if (state.scan) showChoose(); });
  $('rescueSel').addEventListener('change', () => { if (state.scan) showChoose(); });

  // ---------------- upgrade ----------------
  const UP_STAGES = [
    ['Pixel mapping', 'Maps every pixel into brightness + colour planes'],
    ['Deep pixel inspection', 'Classifies each pixel as flat, texture or edge'],
    ['Noise profile & AI tuning', 'Blends two neural networks to match this photo\'s noise'],
    ['Neural pixel reconstruction', '34-layer network creates 16 new pixels for every original pixel'],
    ['Resolution mapping', 'Fits the reconstruction to the exact target size'],
    ['Fidelity lock', 'Checks the result against the original and corrects colour / tone drift'],
    ['Edge refinement', 'Halo-free sharpening of real edges only'],
    ['Text reconstruction', 'Rebuilds your typed text in the matched font'],
    ['Final verification', 'Quality checks and image encoding']
  ];

  async function runUpgrade() {
    if (state.busy || !state.option) return;
    state.busy = true;
    const o = state.option, img = state.img, s = state.scan;
    const abort = { aborted: false };
    state.abort = abort;
    show('phaseUpgrade');
    $('upTarget').textContent = o.title + ' (' + o.w + '×' + o.h + ')';
    const st = makeStages($('upStages'), UP_STAGES);
    const log = makeLogger($('upConsole'));
    const t0 = performance.now();
    let prog = 0, nnStart = 0, nnFrac = 0;
    const est = estimateSeconds(o) || 30;
    const W = { pre: 0.06, nn: 0.78, post: 0.16 };
    const setProg = (f) => { prog = Math.max(prog, Math.min(1, f)); $('upBar').style.width = (prog * 100).toFixed(1) + '%'; $('upPct').textContent = Math.floor(prog * 100) + '%'; };
    const timer = setInterval(() => {
      const el = (performance.now() - t0) / 1000;
      $('upElapsed').textContent = fmtTime(el) + ' elapsed';
      let remain = null;
      if (nnStart && nnFrac > 0.03) remain = (performance.now() - nnStart) / 1000 / nnFrac * (1 - nnFrac) + est * 0.12;
      else if (!nnStart) remain = est - el;
      $('upEta').textContent = remain != null ? '~' + fmtTime(Math.max(1, remain)) + ' left' : 'estimating…';
    }, 500);
    const check = () => { if (abort.aborted) throw new Error('Cancelled'); };

    // show the original under a live canvas
    const after = $('cvAfter');
    after.width = o.w; after.height = o.h;
    const actx = after.getContext('2d');
    actx.clearRect(0, 0, o.w, o.h);
    viewer.setMode('stack');
    viewer.before.style.display = ''; viewer.after.style.display = '';
    viewer.setSize(o.w, o.h);
    viewer.infoScale = 1;
    state.mapShown = 'none'; drawOverlay();
    $('mapChips').hidden = true; $('viewChips').hidden = true;

    try {
      const engine = getEngine();
      log('Target ' + o.w + ' × ' + o.h + ' (' + o.scale.toFixed(3) + '×) on ' + engine.renderer, 'hi');
      // 1. pixel mapping
      st.set(0, 'run');
      const n = img.w * img.h;
      log('Mapping ' + n.toLocaleString() + ' pixels into Y/Cb/Cr planes');
      await window.UnblurifyGL.yieldNow();
      let ycc = RF.toYCC(img.rgb, n);
      let lumMean = 0; for (let i = 0; i < n; i++) lumMean += ycc[0][i];
      log('Average brightness ' + Math.round(lumMean / n * 255) + '/255');
      st.set(0, 'done'); setProg(0.01); check();

      // 2. deep pixel inspection
      st.set(1, 'run');
      log('Inspecting every pixel: local contrast, gradient strength and direction');
      const insp = await RF.inspectPixels(img.rgb, img.w, img.h, (f) => { st.prog(1, f); setProg(0.01 + f * 0.04); });
      const dirs = ['—', '⟋', '/', '⟋', '|', '⟍', '\\', '⟍'];
      let dmax = 0; for (let i = 1; i < 8; i++) if (insp.dirHist[i] > insp.dirHist[dmax]) dmax = i;
      log('Pixel classes: ' + (insp.stats.flat * 100).toFixed(1) + '% flat, ' + (insp.stats.texture * 100).toFixed(1) + '% texture, ' + (insp.stats.edge * 100).toFixed(1) + '% edge');
      log('Dominant edge direction: ' + dirs[dmax] + ' (' + Math.round(dmax * 22.5) + '°)');
      st.set(1, 'done'); setProg(W.pre - 0.01); check();
      ycc = null;

      // 3. AI tuning
      st.set(2, 'run');
      const dn = +$('dnRange').value / 100;
      log('Noise cleanup strength ' + Math.round(dn * 100) + '% → blending strong/weak denoise networks');
      setModel(engine, dn);
      log('Loaded ' + window.UnblurifyModel.paramCount().toLocaleString() + ' neural network weights onto the ' + (engine.kind === 'gpu' ? 'GPU' : 'CPU'));
      let src = { data: img.rgb, w: img.w, h: img.h };
      const rf = rescueFactor(o);
      if (rf < 1) {
        const pw = Math.max(Math.ceil(o.w / 4), Math.round(img.w * rf)), ph = Math.max(Math.ceil(o.h / 4), Math.round(img.h * rf));
        const pre = RS.resampleRGB(img.rgb, img.w, img.h, pw, ph, 'lanczos3');
        for (let i = 0; i < pre.length; i++) pre[i] = pre[i] < 0 ? 0 : pre[i] > 1 ? 1 : pre[i];
        src = { data: pre, w: pw, h: ph };
        log('Blur rescue: real detail is only ~' + Math.round(s.detailFactor * 100) + '% of the pixel grid → feeding the network a ' + pw + '×' + ph + ' crisp version');
      }
      st.set(2, 'done'); setProg(W.pre); check();

      // 4+5. neural reconstruction + resolution mapping
      st.set(3, 'run'); st.set(4, 'run');
      nnStart = performance.now();
      let lastTile = -1;
      const runNN = (eng) => eng.upscale(src, { w: o.w, h: o.h }, {
        signal: abort,
        onProgress: (f, info) => {
          nnFrac = f;
          st.prog(3, f); st.prog(4, f);
          setProg(W.pre + f * W.nn);
          if (info.tile !== lastTile && info.layer === info.layers) { /* tile finished */ }
          if (info.layer % 8 === 0 || info.layer === 1) st.note(3, 'Tile ' + Math.min(info.tiles, info.tile + 1) + '/' + info.tiles + ' · layer ' + info.layer + '/' + info.layers);
        },
        onTile: (x, y, w, h, rgbT) => {
          lastTile++;
          actx.putImageData(toImageData(rgbT, w, h, null), x, y);
          log('Tile ' + (lastTile + 1) + ' reconstructed → ' + w + '×' + h + ' px at (' + x + ', ' + y + ')');
        }
      });
      let up;
      try { up = await runNN(engine); }
      catch (e) {
        if (e.message === 'Cancelled' || engine.kind === 'cpu') throw e;
        log('GPU failed (' + e.message + ') → switching to CPU engine', 'warn');
        state.gpu = null;
        const cpu = getEngine(); setModel(cpu, dn);
        actx.clearRect(0, 0, o.w, o.h);
        nnStart = performance.now();
        up = await runNN(cpu);
      }
      st.note(3, '34-layer network created ' + (16 * src.w * src.h).toLocaleString() + ' new pixels from ' + (src.w * src.h).toLocaleString());
      st.set(3, 'done'); st.set(4, 'done');
      log('Neural reconstruction finished in ' + ((performance.now() - nnStart) / 1000).toFixed(1) + ' s', 'ok');
      setProg(W.pre + W.nn); check();

      // 6. fidelity lock
      st.set(5, 'run');
      const fl = +$('flRange').value / 100;
      const c0 = RF.consistency(up, o.w, o.h, img.rgb, img.w, img.h).psnr;
      log('Consistency vs original before lock: ' + c0.toFixed(2) + ' dB');
      if (fl > 0) {
        up = await RF.fidelityLock(up, o.w, o.h, img.rgb, img.w, img.h, fl, 3, (it) => { st.prog(5, (it + 1) / 3); log('Back-projection pass ' + (it + 1) + '/3'); });
        const c1 = RF.consistency(up, o.w, o.h, img.rgb, img.w, img.h).psnr;
        log('Consistency after lock: ' + c1.toFixed(2) + ' dB', 'ok');
      }
      actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
      st.set(5, 'done'); setProg(W.pre + W.nn + 0.05); check();

      // 7. edge refinement
      st.set(6, 'run');
      const sh = +$('shRange').value / 100;
      if (sh > 0) {
        log('Sharpening edges (strength ' + Math.round(sh * 100) + '%, halo clamp on)');
        up = await RF.sharpen(up, o.w, o.h, sh * 0.8, Math.max(0.8, o.scale * 0.45));
        actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
        st.set(6, 'done');
      } else { log('Edge refinement off'); st.set(6, 'skip'); }
      setProg(W.pre + W.nn + 0.08); check();

      // 8. text
      const boxes = state.boxes.filter(b => b.text && b.text.trim());
      if (boxes.length) {
        st.set(7, 'run');
        await TX.loadFonts();
        for (let i = 0; i < boxes.length; i++) {
          const b = boxes[i];
          log('Text box ' + (i + 1) + ': "' + b.text.replace(/\n/g, ' / ') + '"');
          let m = b.match;
          if (!m || !m.ok) m = b.match = await TX.match(img, b, (x) => st.note(7, 'Box ' + (i + 1) + ': ' + x));
          if (!m.ok) { log('  skipped: ' + m.reason, 'warn'); continue; }
          log('  font ' + m.family + ' ' + m.weight + (m.italic ? ' italic' : '') + ', ' + m.sizePx.toFixed(1) + ' px, angle ' + m.angle.toFixed(1) + '°, colour ' + TX.rgbToHex(m.fg) + ', fit ' + Math.round(m.score * 100) + '%');
          TX.apply(up, o.w, o.h, o.w / img.w, m);
          st.prog(7, (i + 1) / boxes.length);
          await window.UnblurifyGL.yieldNow();
        }
        actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
        st.set(7, 'done');
      } else { st.set(7, 'skip'); log('No text boxes to rebuild'); }
      setProg(W.pre + W.nn + 0.11); check();

      // 9. verification
      st.set(8, 'run');
      let bad = 0;
      for (let i = 0; i < up.length; i++) if (!(up[i] >= 0 && up[i] <= 1)) { bad++; up[i] = up[i] > 0.5 ? 1 : 0; }
      if (bad) log('Fixed ' + bad + ' out-of-range samples', 'warn');
      const cons = RF.consistency(up, o.w, o.h, img.rgb, img.w, img.h).psnr;
      const plain = RS.resampleRGB(img.rgb, img.w, img.h, o.w, o.h, 'lanczos3');
      const gain = RF.sharpness(up, o.w, o.h) / Math.max(1e-6, RF.sharpness(plain, o.w, o.h));
      log('Matches original (shrunk back down): ' + cons.toFixed(2) + ' dB PSNR');
      log('Edge detail vs a normal resize: ' + gain.toFixed(2) + '×');
      let alphaUp = null;
      if (img.alpha) { alphaUp = RS.resamplePlane(img.alpha, img.w, img.h, o.w, o.h, 'lanczos3'); log('Transparency channel upscaled'); }
      actx.putImageData(toImageData(up, o.w, o.h, alphaUp), 0, 0);
      st.set(8, 'done'); setProg(1);
      const secs = (performance.now() - t0) / 1000;
      log('Done in ' + fmtTime(secs), 'ok');
      state.result = { rgb: up, w: o.w, h: o.h, option: o, secs: secs, consistency: cons, gain: gain, texts: boxes.filter(b => b.match && b.match.ok).length, engine: engine.renderer };
      clearInterval(timer);
      await sleep(400);
      showDone();
    } catch (e) {
      clearInterval(timer);
      console.error(e);
      if (e.message === 'Cancelled') log('Cancelled', 'warn');
      else { log('Error: ' + e.message, 'warn'); await modal('Upgrade failed', e.message, [{ label: 'OK', value: 1 }]); }
      viewer.setMode('single'); viewer.before.style.display = ''; viewer.after.style.display = 'none';
      viewer.setSize(img.w, img.h);
      showChoose();
    } finally {
      state.busy = false;
      state.abort = null;
    }
  }
  $('upgradeBtn').onclick = runUpgrade;
  $('cancelBtn').onclick = () => { if (state.abort) state.abort.aborted = true; };

  function showDone() {
    const r = state.result;
    show('phaseDone');
    $('doneRes').textContent = r.option.title;
    $('doneDims').textContent = r.w + ' × ' + r.h + ' pixels (' + (r.w * r.h / 1e6).toFixed(2) + ' MP)';
    const q = r.consistency >= 35 ? 'excellent' : r.consistency >= 30 ? 'very good' : r.consistency >= 26 ? 'good' : 'fair';
    $('doneMetrics').innerHTML =
      metric('Time', fmtTime(r.secs)) +
      metric('Engine', r.engine.length > 24 ? r.engine.slice(0, 22) + '…' : r.engine) +
      metric('Faithful to original', r.consistency.toFixed(1) + ' dB', q) +
      metric('Edge detail', r.gain.toFixed(2) + '×', 'vs normal resize') +
      metric('Text rebuilt', String(r.texts), r.texts ? 'box(es)' : '') +
      metric('Pixels', (r.w * r.h).toLocaleString(), 'was ' + (state.img.w * state.img.h).toLocaleString());
    $('honestNote').textContent = 'Drag the white line on the picture to compare before/after; scroll to zoom. AI upscaling rebuilds detail from patterns it has learned — it makes images far sharper, but it cannot read information the camera never captured (like tiny unreadable text). For that, use the text helper.';
    $('viewChips').hidden = false;
    for (const d of document.querySelectorAll('#viewChips .chip')) d.classList.toggle('active', d.dataset.view === 'compare');
    viewer.split = 0.5;
    viewer.setMode('compare');
    viewer.fitView();
  }

  $('downloadBtn').onclick = () => {
    const r = state.result; if (!r) return;
    const fmt = $('fmtSel').value;
    const base = state.img.name.replace(/\.[^.]+$/, '');
    $('cvAfter').toBlob((blob) => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = base + '_unblurified_' + r.option.title.replace(/[^a-z0-9]+/gi, '') + '.' + (fmt === 'jpeg' ? 'jpg' : 'png');
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    }, fmt === 'jpeg' ? 'image/jpeg' : 'image/png', 0.95);
  };
  $('againBtn').onclick = () => {
    viewer.setMode('single'); viewer.before.style.display = ''; viewer.after.style.display = 'none';
    viewer.setSize(state.img.w, state.img.h);
    $('viewChips').hidden = true;
    $('mapChips').hidden = false;
    showChoose();
  };
  async function newImage() {
    if (state.busy) return;
    screen('screenUpload');
    $('fileInput').value = '';
  }
  $('newImageBtn1').onclick = newImage;
  $('newImageBtn2').onclick = newImage;

  function toImageData(rgb, w, h, alpha) {
    const id = new ImageData(w, h), d = id.data;
    for (let i = 0, j = 0; i < w * h; i++, j += 3) {
      d[i * 4] = rgb[j] * 255 + 0.5; d[i * 4 + 1] = rgb[j + 1] * 255 + 0.5; d[i * 4 + 2] = rgb[j + 2] * 255 + 0.5;
      d[i * 4 + 3] = alpha ? Math.max(0, Math.min(255, alpha[i] * 255 + 0.5)) : 255;
    }
    return id;
  }
  function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

  // ---------------- input wiring ----------------
  const drop = $('drop');
  drop.onclick = (e) => { if (e.target.id !== 'browseBtn') $('fileInput').click(); };
  $('browseBtn').onclick = (e) => { e.stopPropagation(); $('fileInput').click(); };
  $('fileInput').onchange = (e) => { if (e.target.files[0]) loadFile(e.target.files[0]); };
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); const f = e.dataTransfer.files[0]; if (f) loadFile(f); });
  document.addEventListener('paste', (e) => {
    if (state.busy) return;
    for (const it of (e.clipboardData || {}).items || []) if (it.type.startsWith('image/')) { loadFile(it.getAsFile()); break; }
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.drawMode) setDrawMode(false);
    if ((e.key === 'Delete') && $('phaseText').classList.contains('active') && state.selBox >= 0 && document.activeElement.tagName !== 'TEXTAREA' && document.activeElement.tagName !== 'INPUT') {
      state.boxes.splice(state.selBox, 1); state.selBox = -1; renderBoxList(); drawOverlay();
    }
  });

  initEngine();
  TX.loadFonts();
  window.Unblurify = { state: state, loadFile: loadFile, runScan: runScan, runUpgrade: runUpgrade, runMatch: runMatch, newBox: newBox, renderBoxList: renderBoxList };
})();
