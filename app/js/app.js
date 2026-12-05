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
    ['Face analysis', 'Finds faces + 5 landmarks, maps skin, eyes, brows, lips and hair'],
    ['Engine calibration', 'Builds the restoration plan and benchmarks this device']
  ];

  const FACE_COLORS = { 1: [255, 170, 120], 2: [90, 200, 255], 3: [90, 200, 255], 4: [80, 255, 170], 5: [80, 255, 170], 6: [255, 255, 255],
    7: [255, 120, 210], 8: [255, 120, 210], 10: [255, 225, 90], 11: [255, 70, 70], 12: [255, 60, 130], 13: [255, 60, 130], 17: [175, 125, 255] };
  /** Faces scan map: parsed face regions, boxes and landmarks, drawn at overlay resolution. */
  function drawFaceMap(faces) {
    const k = overlayK(), W = state.img.w * k, H = state.img.h * k;
    const c = document.createElement('canvas'); c.width = W; c.height = H;
    const g = c.getContext('2d');
    const id = g.createImageData(W, H), d = id.data;
    for (const f of faces) {
      if (!f.labels) continue;
      const A = f.A, det = A[0] * A[4] - A[1] * A[3];
      const Ai = [A[4] / det, -A[1] / det, (A[1] * A[5] - A[2] * A[4]) / det, -A[3] / det, A[0] / det, (A[2] * A[3] - A[0] * A[5]) / det];
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const [u, v] of [[0, 0], [512, 0], [0, 512], [512, 512]]) {
        const x = Ai[0] * u + Ai[1] * v + Ai[2], y = Ai[3] * u + Ai[4] * v + Ai[5];
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      }
      const ox0 = Math.max(0, Math.floor(x0 * k)), ox1 = Math.min(W - 1, Math.ceil(x1 * k)), oy0 = Math.max(0, Math.floor(y0 * k)), oy1 = Math.min(H - 1, Math.ceil(y1 * k));
      for (let oy = oy0; oy <= oy1; oy++) for (let ox = ox0; ox <= ox1; ox++) {
        const sx = (ox + 0.5) / k - 0.5, sy = (oy + 0.5) / k - 0.5;
        const cx = Math.round(A[0] * sx + A[1] * sy + A[2]), cy = Math.round(A[3] * sx + A[4] * sy + A[5]);
        if (cx < 0 || cy < 0 || cx > 511 || cy > 511) continue;
        const col = FACE_COLORS[f.labels[cy * 512 + cx]];
        if (!col) continue;
        const o = (oy * W + ox) * 4;
        d[o] = col[0]; d[o + 1] = col[1]; d[o + 2] = col[2]; d[o + 3] = 105;
      }
    }
    g.putImageData(id, 0, 0);
    faces.forEach((f, i) => {
      const b = f.box;
      g.lineWidth = Math.max(2, k); g.strokeStyle = '#39d0ff';
      g.strokeRect(b[0] * k, b[1] * k, (b[2] - b[0]) * k, (b[3] - b[1]) * k);
      g.fillStyle = '#ffcc4d';
      for (const [x, y] of f.lm) { g.beginPath(); g.arc(x * k, y * k, Math.max(3, 1.6 * k), 0, Math.PI * 2); g.fill(); }
      const fs = Math.max(14, Math.round(Math.max(W, H) / 48));
      g.font = 'bold ' + fs + 'px sans-serif'; g.textBaseline = 'bottom';
      const label = 'Face ' + (i + 1) + ' · ' + (Math.floor(f.score * 10000) / 100).toFixed(2) + '%';
      const tw = g.measureText(label).width;
      g.fillStyle = 'rgba(0,0,0,.65)'; g.fillRect(b[0] * k, b[1] * k - fs * 1.3, tw + fs * 0.6, fs * 1.3);
      g.fillStyle = '#39d0ff'; g.fillText(label, b[0] * k + fs * 0.3, b[1] * k - fs * 0.15);
    });
    state.mapImgs.faces = c;
  }

  /** Scan step: find faces, then parse each one into regions (feeds the Faces map and the restoration plan). */
  async function scanFaces(log) {
    const F = window.UnblurifyFaces;
    if (!F) return [];
    const src = { data: state.img.rgb, w: state.img.w, h: state.img.h };
    log('Loading face detector network (RetinaFace, MobileNet-0.25 backbone)');
    let t0 = performance.now();
    const cpu = $('engineSel').value === 'cpu';
    const faces = await F.detect(src, { cpu: cpu });
    log('Face detector: ' + faces.anchors.toLocaleString() + ' anchor boxes at 3 scales checked on a ' + faces.inputSize.join(' x ') + ' grid -> ' + faces.length + ' face' + (faces.length === 1 ? '' : 's') + ' (' + ((performance.now() - t0) / 1000).toFixed(1) + ' s)', faces.length ? 'hi' : '');
    if (faces.rejected) log(faces.rejected + ' face-like pattern' + (faces.rejected > 1 ? 's' : '') + ' rejected (not a clear human face: low confidence or non-human proportions, e.g. an animal)');
    const MAX_FACES = 12;
    faces.forEach((f, i) => {
      const tilt = Math.atan2(f.lm[1][1] - f.lm[0][1], f.lm[1][0] - f.lm[0][0]) * 180 / Math.PI;
      log('Face ' + (i + 1) + ': ' + Math.round(f.box[2] - f.box[0]) + ' x ' + Math.round(f.box[3] - f.box[1]) + ' px, confidence ' + (f.score * 100).toFixed(2) + '%, eyes ' + f.eyeDist.toFixed(1) + ' px apart, tilt ' + tilt.toFixed(1) + '°');
      if (i >= MAX_FACES) f.skip = true;
    });
    if (faces.length > MAX_FACES) log('Only the ' + MAX_FACES + ' largest faces will be rebuilt', 'warn');
    const nParse = Math.min(faces.length, 6);
    for (let i = 0; i < nParse; i++) {
      t0 = performance.now();
      const a = await F.analyzeFace(src, faces[i], { cpu: cpu });
      faces[i].labels = a.labels; faces[i].A = a.A; faces[i].regions = a.regions;
      const parts = Object.keys(a.regions).map((r) => r + ' ' + Math.round(a.regions[r] * 100) + '%');
      log('Face ' + (i + 1) + ' parsed (BiSeNet, 19 classes): ' + parts.join(', ') + ' (' + ((performance.now() - t0) / 1000).toFixed(1) + ' s)');
    }
    if (F.executor().clearPool) F.executor().clearPool();
    if (faces.length) drawFaceMap(faces); else delete state.mapImgs.faces;
    return faces;
  }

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
        faces: scanFaces,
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

  // Ultra network (RRDB x4plus) speed relative to the compact network, measured on the same GPU
  const ULTRA_RATIO = 1 / 20;
  function ultraSpeed() { const s = state.scan; return s && s.speed ? s.speed * ULTRA_RATIO : null; }
  /** Whether this upgrade uses the Ultra network (Auto: on the GPU when the network part stays under ~8 minutes). */
  function useUltra(opt) {
    const sel = $('modelSel').value, s = state.scan;
    if (sel === 'standard' || !s || !window.UnblurifyUltra) return false;
    if (sel === 'ultra') return true;
    const engine = getEngine();
    if (engine.kind !== 'gpu' || engine.kind !== s.engineKind) return false;
    const f = rescueFactor(opt), px = s.w * s.h * f * f;
    return px <= 1.2e6 && px * 1.3 / ultraSpeed() <= 480;
  }
  function activeFaces() { return $('faceSel').value === 'off' || !state.scan ? [] : (state.scan.faces || []).filter((f) => !f.skip); }
  function deblurIterations() { return Math.round(20 * +$('dbRange').value / 100); }
  /** Time plan of an upgrade, in seconds per phase. */
  function planSeconds(opt) {
    const s = state.scan;
    if (!s || !s.speed) return null;
    const engine = getEngine();
    const f = rescueFactor(opt), pw = Math.round(s.w * f), ph = Math.round(s.h * f);
    const tiles = window.UnblurifyGL.planTiles(pw, ph, engine.coreFor(opt.w / pw), window.UnblurifyGL.MARGIN, opt.w / pw, opt.h / ph, { w: opt.w, h: opt.h });
    const work = tiles.reduce((a, t) => a + t.tw * t.th, 0);
    let speed = engine.kind === s.engineKind ? s.speed : s.speed / (engine.kind === 'cpu' ? 20 : 0.05);
    const nnSpeed = engine.kind === 'cpu' ? speed * Math.min(engine.threads || 1, tiles.length) * 0.85 : speed; // CPU tiles run in parallel workers
    const N = opt.w * opt.h;
    const ultra = useUltra(opt);
    const nnT = ultra ? (pw * ph * 1.3) / (engine.kind === 'gpu' ? ultraSpeed() : nnSpeed * ULTRA_RATIO) + 4 + N * 1e-7 : work / nnSpeed;
    const faces = activeFaces();
    let face = 0;
    for (const fc of faces) {
      // GFPGAN + BiSeNet ~ 210k network-pixel equivalents on the GPU (or ~6 min on the CPU), plus super-resolving the face crop
      const mag = (opt.w / s.w) / (window.UnblurifyFaces ? window.UnblurifyFaces.alignment(fc).scale : 1.4);
      face += (engine.kind === 'gpu' ? 210000 / speed : 380) + (mag > 1.05 ? 262144 / nnSpeed : 0);
    }
    if (faces.length) face += 5; // loading 83 MB of face networks
    const it = deblurIterations();
    return { pre: 0.5 + s.w * s.h * 4e-7, nn: nnT, ultra: ultra, face: face, deblur: it ? N * (it * 1.7e-7 + 4e-7) : 0, post: N * 1.6e-6 + state.boxes.length * 2 + 1 };
  }
  function estimateSeconds(opt) {
    const p = planSeconds(opt);
    return p ? p.pre + p.nn + p.face + p.deblur + p.post : null;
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
      metric('Sharpness', s.blurLevel, s.blurSigma != null ? 'blur radius ' + s.blurSigma.toFixed(2) + ' px' : '') +
      metric('Noise', s.noise.toFixed(1), s.noise < 1.5 ? 'clean' : s.noise < 3.5 ? 'light' : s.noise < 7 ? 'noticeable' : 'heavy') +
      metric('Compression', s.jpeg && s.jpeg.quality ? 'JPEG Q' + s.jpeg.quality : (state.img.fileType.split('/')[1] || '').toUpperCase(), s.blockiness > 1.15 ? 'blocky' : '') +
      metric('Colour', s.color.cast) +
      metric('Text', s.text.likely ? 'likely' : 'not obvious', state.boxes.length ? state.boxes.length + ' box(es)' : '') +
      metric('Faces', String((s.faces || []).length), (s.faces || []).length ? 'will be rebuilt' : 'none found');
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
        updateUpgradeBtn();
      };
      box.appendChild(el);
      if (state.option && state.option.id === o.id) el.click();
    }
    if (!state.option || !s.options.some(o => o.id === state.option.id)) { $('upgradeBtn').disabled = true; $('upgradeBtn').textContent = 'Choose a resolution'; }
  }
  $('backReadyBtn').onclick = () => show('phaseReady');
  /** Upgrade button + the Unblur switch on the choose screen (Unblur then runs automatically after the upgrade). */
  function updateUpgradeBtn() {
    const o = state.option, pre = $('unblurPre').checked;
    if (!o) return;
    $('upgradeBtn').disabled = false;
    $('upgradeBtn').textContent = 'UPGRADE TO ' + o.title.toUpperCase() + (pre ? ' + UNBLUR' : '');
    const ue = unblurSeconds({ option: o, w: o.w, h: o.h });
    $('unblurPreInfo').textContent = (pre ? 'On: after the upgrade, every pixel is rebuilt a second time' : 'Rebuilds every pixel a second time after the upgrade for a much cleaner, crisper picture') +
      (ue ? ' (about ' + fmtTime(ue) + ' more' + (o.scale < 2.5 ? '; biggest difference at 1440p and above' : '') + ')' : '');
  }
  $('unblurPre').addEventListener('change', updateUpgradeBtn);

  function updateSliders() {
    $('dnVal').textContent = $('dnRange').value + '%';
    $('shVal').textContent = $('shRange').value + '%';
    $('flVal').textContent = $('flRange').value + '%';
    $('fsVal').textContent = $('fsRange').value + '%';
    $('dbVal').textContent = $('dbRange').value + '%';
    $('txVal').textContent = $('txRange').value + '%';
  }
  for (const id of ['dnRange', 'shRange', 'flRange', 'fsRange', 'dbRange', 'txRange']) $(id).addEventListener('input', updateSliders);
  for (const id of ['dbRange', 'faceSel', 'modelSel']) $(id).addEventListener('change', () => { if (state.scan) showChoose(); });
  $('engineSel').addEventListener('change', () => { if (state.scan) showChoose(); });
  $('rescueSel').addEventListener('change', () => { if (state.scan) showChoose(); });

  // ---------------- upgrade ----------------
  const UP_STAGES = [
    ['Pixel mapping', 'Maps every pixel into brightness + colour planes'],
    ['Deep pixel inspection', 'Classifies each pixel as flat, texture or edge'],
    ['Noise profile & AI tuning', 'Blends two neural networks to match this photo\'s noise and blur'],
    ['Neural pixel reconstruction', '34-layer network creates 16 new pixels for every original pixel'],
    ['Resolution mapping', 'Fits the reconstruction to the exact target size'],
    ['Face restoration', 'Aligns every face, rebuilds it with a 17-layer face network, locks the identity, blends it back'],
    ['Deep deblur', 'Deconvolves the measured blur out of every edge (Richardson-Lucy, halo-clamped)'],
    ['Fidelity lock', 'Guided back-projection: restores real detail and colour from the original, filters out its grain'],
    ['Edge refinement', 'Optional extra halo-free sharpening'],
    ['Text reconstruction', 'Rebuilds your typed text in the matched font'],
    ['Natural texture', 'Adds fine real-photo grain so fabric, walls and skin look like a real high-resolution photo, not a painting'],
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

    // progress + ETA from the phase time plan; once the network has run, later GPU phases are rescaled by its real speed
    const plan = planSeconds(o) || { pre: 1, nn: 30, face: 0, deblur: 5, post: 3 };
    const order = ['pre', 'nn', 'face', 'deblur', 'post'];
    let cur = 'pre', curStart = performance.now(), curFrac = 0, prog = 0;
    const total = () => order.reduce((a, k) => a + plan[k], 0) || 1;
    const progNow = () => { let a = 0; for (const k of order) { if (k === cur) return (a + plan[k] * curFrac) / total(); a += plan[k]; } return 1; };
    const setProg = (f) => { prog = Math.max(prog, Math.min(1, f)); $('upBar').style.width = (prog * 100).toFixed(1) + '%'; $('upPct').textContent = Math.floor(prog * 100) + '%'; };
    const phase = (k) => {
      if (cur === 'nn' && k !== 'nn') { // calibrate the rest of the plan with the measured network speed
        const r = Math.max(0.25, Math.min(6, (performance.now() - curStart) / 1000 / Math.max(0.5, plan.nn)));
        plan.face *= r;
      }
      plan[cur] = (performance.now() - curStart) / 1000;
      cur = k; curStart = performance.now(); curFrac = 0; setProg(progNow());
    };
    const phaseProg = (f) => { curFrac = Math.max(curFrac, Math.min(1, f)); setProg(progNow()); };
    const timer = setInterval(() => {
      const el = (performance.now() - t0) / 1000;
      $('upElapsed').textContent = fmtTime(el) + ' elapsed';
      const inPhase = (performance.now() - curStart) / 1000;
      let remain = curFrac > 0.04 ? inPhase / curFrac * (1 - curFrac) : Math.max(plan[cur] - inPhase, plan[cur] * 0.15);
      let after = false;
      for (const k of order) { if (after) remain += plan[k]; if (k === cur) after = true; }
      $('upEta').textContent = '~' + fmtTime(Math.max(1, remain)) + ' left';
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
      let engine = getEngine();
      const N = o.w * o.h;
      log('Target ' + o.w + ' × ' + o.h + ' (' + o.scale.toFixed(3) + '×, ' + N.toLocaleString() + ' pixels) on ' + engine.renderer, 'hi');
      log('Time plan: network ' + fmtTime(plan.nn) + (plan.face ? ', faces ' + fmtTime(plan.face) : '') + (plan.deblur ? ', deblur ' + fmtTime(plan.deblur) : '') + ', finishing ' + fmtTime(plan.post));
      // 1. pixel mapping
      st.set(0, 'run');
      const n = img.w * img.h;
      log('Mapping ' + n.toLocaleString() + ' pixels into Y/Cb/Cr planes');
      await window.UnblurifyGL.yieldNow();
      let ycc = RF.toYCC(img.rgb, n);
      let lumMean = 0; for (let i = 0; i < n; i++) lumMean += ycc[0][i];
      log('Average brightness ' + Math.round(lumMean / n * 255) + '/255');
      st.set(0, 'done'); phaseProg(0.2); check();

      // 2. deep pixel inspection
      st.set(1, 'run');
      log('Inspecting every pixel: local contrast, gradient strength and direction');
      const insp = await RF.inspectPixels(img.rgb, img.w, img.h, (f) => { st.prog(1, f); phaseProg(0.2 + f * 0.7); });
      const dirs = ['—', '⟋', '/', '⟋', '|', '⟍', '\\', '⟍'];
      let dmax = 0; for (let i = 1; i < 8; i++) if (insp.dirHist[i] > insp.dirHist[dmax]) dmax = i;
      log('Pixel classes: ' + (insp.stats.flat * 100).toFixed(1) + '% flat, ' + (insp.stats.texture * 100).toFixed(1) + '% texture, ' + (insp.stats.edge * 100).toFixed(1) + '% edge');
      log('Dominant edge direction: ' + dirs[dmax] + ' (' + Math.round(dmax * 22.5) + '°)');
      st.set(1, 'done'); check();
      ycc = null;

      // 3. AI tuning
      st.set(2, 'run');
      const dn = +$('dnRange').value / 100;
      const ultra = useUltra(o);
      if (ultra) log('AI model: Ultra · Real-ESRGAN x4plus (16.7 million weights, 23 residual-in-residual dense blocks) for the sharpest, cleanest reconstruction', 'hi');
      log('Noise cleanup strength ' + Math.round(dn * 100) + '% → blending strong/weak denoise networks' + (s.blurSigma != null ? ' (measured blur radius ' + s.blurSigma.toFixed(2) + ' px)' : ''));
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
      st.set(2, 'done'); check();

      // 4+5. neural reconstruction + resolution mapping
      st.set(3, 'run'); st.set(4, 'run');
      phase('nn');
      const nnStart = performance.now();
      let lastTile = -1;
      const runNN = (eng) => (ultra && !eng.noUltra ? window.UnblurifyUltra : eng).upscale(src, { w: o.w, h: o.h }, {
        forceCPU: eng.kind === 'cpu',
        onLoad: (f, mb, tot) => st.note(3, 'Loading the Ultra network: ' + mb.toFixed(1) + ' / ' + tot.toFixed(1) + ' MB'),
        signal: abort,
        onProgress: (f, info) => {
          st.prog(3, f); st.prog(4, f); phaseProg(f);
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
        if (ultra) { log('Ultra network failed on the GPU (' + e.message + ') → using the standard network', 'warn'); engine.noUltra = true; }
        else { log('GPU failed (' + e.message + ') → switching to CPU engine', 'warn'); state.gpu = null; engine = getEngine(); }
        setModel(engine, dn);
        actx.clearRect(0, 0, o.w, o.h);
        try { up = await runNN(engine); } finally { engine.noUltra = false; }
      }
      st.note(3, (ultra ? 'Ultra network (23 RRDB blocks)' : '34-layer network') + ' created ' + (16 * src.w * src.h).toLocaleString() + ' new pixels from ' + (src.w * src.h).toLocaleString());
      st.set(3, 'done'); st.set(4, 'done');
      log('Neural reconstruction finished in ' + ((performance.now() - nnStart) / 1000).toFixed(1) + ' s', 'ok');
      const c0 = RF.consistency(up, o.w, o.h, img.rgb, img.w, img.h).psnr;
      log('Consistency vs original: ' + c0.toFixed(2) + ' dB');
      check();

      // 6. face restoration
      const faces = activeFaces();
      let faceMask = null, faceSkin = null, facesDone = 0;
      if (faces.length) {
        st.set(5, 'run'); phase('face');
        const F = window.UnblurifyFaces;
        const fstr = +$('fsRange').value / 100;
        log('Rebuilding ' + faces.length + ' face' + (faces.length > 1 ? 's' : '') + ' (AI detail ' + Math.round(fstr * 100) + '%, the rest locked to your real face)', 'hi');
        try {
          const r = await F.restore({
            src: { data: img.rgb, w: img.w, h: img.h }, out: up, tw: o.w, th: o.h, faces: faces, strength: fstr,
            log: log, signal: abort, cpu: $('engineSel').value === 'cpu',
            onLoad: (name, f, mb, tot) => st.note(5, 'Loading ' + name + ': ' + mb.toFixed(1) + ' / ' + tot.toFixed(1) + ' MB'),
            onProgress: (f) => { st.prog(5, f); phaseProg(f); },
            srFace: async (rgb512, size) => {
              setModel(engine, 0.3);
              st.note(5, 'Super-resolving the rebuilt face to ' + size + ' × ' + size + ' px');
              return engine.upscale({ data: rgb512, w: 512, h: 512 }, { w: size, h: size }, { signal: abort });
            }
          });
          faceMask = r.mask; faceSkin = r.skin; facesDone = r.restored;
          const ex = F.executor();
          if (ex.clearPool) ex.clearPool();
          actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
          st.note(5, facesDone + ' face' + (facesDone === 1 ? '' : 's') + ' rebuilt and blended');
          log('Face restoration finished: ' + facesDone + ' face' + (facesDone === 1 ? '' : 's') + ' rebuilt', 'ok');
          st.set(5, 'done');
        } catch (e) {
          if (e.message === 'Cancelled') throw e;
          console.error(e);
          log('Face restoration failed (' + e.message + ') → continuing without it', 'warn');
          st.set(5, 'skip');
        }
      } else {
        st.set(5, 'skip');
        log($('faceSel').value === 'off' ? 'Face restoration turned off' : 'No faces to rebuild');
      }
      check();

      // 7. deep deblur
      const iters = deblurIterations();
      const scaleEff = o.w / img.w;
      // measure the blur that is actually left after the network (edge-spread analysis of the new picture) and
      // deconvolve only the part above what a sharp photo shows - so sharp results are never over-sharpened
      let sig = 0;
      if (iters > 0) {
        const AZ = window.UnblurifyAnalyze, yUp = AZ.luminance(up, N);
        await window.UnblurifyGL.yieldNow();
        const left = AZ.psfSigma(yUp, o.w, o.h, AZ.sobel(yUp, o.w, o.h)).sigma;
        const TARGET = ultra ? 0.62 : 0.75; // what a crisp photo measures at its own resolution (natural softness is not blur); Ultra output is clean enough to go a bit further
        if (left != null) {
          sig = Math.min(6, Math.sqrt(Math.max(0, left * left - TARGET * TARGET)));
          log('Blur left after the network: edge radius ' + left.toFixed(2) + ' px (sharp target ' + TARGET + ' px)' + (sig >= 0.3 ? ' → deconvolving the remaining ' + sig.toFixed(2) + ' px' : ' → already sharp, no deconvolution needed'));
        }
      }
      if (iters > 0 && sig >= 0.3) {
        st.set(6, 'run'); phase('deblur');
        const clampR = Math.max(1, Math.round(Math.max(1, sig)));
        log('Deep deblur: Richardson-Lucy deconvolution, Gaussian point-spread function sigma ' + sig.toFixed(2) + ' px, ' + iters + ' iterations, halo clamp ' + clampR + ' px');
        const td = performance.now();
        up = await RF.deblurRL(up, o.w, o.h, sig, iters, clampR, faceMask, (f) => {
          st.prog(6, f); phaseProg(f * 0.9);
          if (Math.round(f * iters) % 4 === 0) st.note(6, 'Iteration ' + Math.round(f * iters) + '/' + iters);
        });
        log('Deconvolved ' + Math.round(RF.deblurRL.lastCoverage * 100) + '% of the picture (edges + texture; flat areas and rebuilt faces left clean) in ' + ((performance.now() - td) / 1000).toFixed(1) + ' s', 'ok');
        actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
        st.set(6, 'done');
      } else { st.set(6, 'skip'); if (!iters) log('Deep deblur off'); }
      check();

      // 8. fidelity lock
      phase('post');
      st.set(7, 'run');
      // the Ultra network already keeps colours faithful: a lighter lock avoids feeding the original's JPEG colour smudges back in
      const fl = +$('flRange').value / 100 * (ultra ? 0.35 : 1);
      if (fl > 0) {
        let wmap = null;
        if (faceMask) { wmap = new Float32Array(N); for (let i = 0; i < N; i++) wmap[i] = 1 - 0.75 * faceMask[i]; }
        up = await RF.fidelityLockGuided(up, o.w, o.h, img.rgb, img.w, img.h, fl, 3, wmap, (it) => { st.prog(7, (it + 1) / 3); log('Guided back-projection pass ' + (it + 1) + '/3: real detail and colour fed back, grain filtered out'); });
        const c1 = RF.consistency(up, o.w, o.h, img.rgb, img.w, img.h).psnr;
        log('Consistency with the original: ' + c1.toFixed(2) + ' dB (structure-guided, so noise and grain are not copied back)', 'ok');
        actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
        st.set(7, 'done');
      } else { st.set(7, 'skip'); log('Fidelity lock off'); }
      phaseProg(0.35); check();

      // 9. edge refinement
      st.set(8, 'run');
      const sh = +$('shRange').value / 100;
      if (sh > 0) {
        log('Sharpening edges (strength ' + Math.round(sh * 100) + '%, halo clamp on)');
        up = await RF.sharpen(up, o.w, o.h, sh * 0.8, Math.max(0.8, o.scale * 0.45));
        actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
        st.set(8, 'done');
      } else { log('Extra edge refinement off (deep deblur already restored the edges)'); st.set(8, 'skip'); }
      phaseProg(0.5); check();

      // 10. text
      const boxes = state.boxes.filter(b => b.text && b.text.trim());
      if (boxes.length) {
        st.set(9, 'run');
        await TX.loadFonts();
        for (let i = 0; i < boxes.length; i++) {
          const b = boxes[i];
          log('Text box ' + (i + 1) + ': "' + b.text.replace(/\n/g, ' / ') + '"');
          let m = b.match;
          if (!m || !m.ok) m = b.match = await TX.match(img, b, (x) => st.note(9, 'Box ' + (i + 1) + ': ' + x));
          if (!m.ok) { log('  skipped: ' + m.reason, 'warn'); continue; }
          log('  font ' + m.family + ' ' + m.weight + (m.italic ? ' italic' : '') + ', ' + m.sizePx.toFixed(1) + ' px, angle ' + m.angle.toFixed(1) + '°, colour ' + TX.rgbToHex(m.fg) + ', fit ' + Math.round(m.score * 100) + '%');
          TX.apply(up, o.w, o.h, o.w / img.w, m);
          st.prog(9, (i + 1) / boxes.length);
          await window.UnblurifyGL.yieldNow();
        }
        actx.putImageData(toImageData(up, o.w, o.h, null), 0, 0);
        st.set(9, 'done');
      } else { st.set(9, 'skip'); log('No text boxes to rebuild'); }
      phaseProg(0.6); check();

      // 11. verification (measured on the clean picture, before the grain)
      st.set(11, 'run');
      let bad = 0;
      for (let i = 0; i < up.length; i++) if (!(up[i] >= 0 && up[i] <= 1)) { bad++; up[i] = up[i] > 0.5 ? 1 : 0; }
      if (bad) log('Fixed ' + bad + ' out-of-range samples', 'warn');
      const cons = RF.consistency(up, o.w, o.h, img.rgb, img.w, img.h).psnr;
      const plain = RS.resampleRGB(img.rgb, img.w, img.h, o.w, o.h, 'lanczos3');
      const gain = RF.sharpness(up, o.w, o.h) / Math.max(1e-6, RF.sharpness(plain, o.w, o.h));
      log('Matches original (shrunk back down): ' + cons.toFixed(2) + ' dB PSNR');
      // measured edge blur (point-spread radius) of the result vs a normal Lanczos resize to the same size
      const blurOf = (rgb) => { const y = window.UnblurifyAnalyze.luminance(rgb, N); return window.UnblurifyAnalyze.psfSigma(y, o.w, o.h, window.UnblurifyAnalyze.sobel(y, o.w, o.h)).sigma; };
      await window.UnblurifyGL.yieldNow();
      const bPlain = blurOf(plain), bUp = blurOf(up);
      let edgeX = null;
      if (bPlain && bUp) {
        edgeX = bPlain / bUp;
        log('Edge blur radius: ' + bUp.toFixed(2) + ' px (a normal resize to this size: ' + bPlain.toFixed(2) + ' px) → edges ' + edgeX.toFixed(2) + '× sharper', 'ok');
      }
      log('Edge detail vs a normal resize: ' + gain.toFixed(2) + '×');
      let alphaUp = null;
      if (img.alpha) { alphaUp = RS.resamplePlane(img.alpha, img.w, img.h, o.w, o.h, 'lanczos3'); log('Transparency channel upscaled'); }
      actx.putImageData(toImageData(up, o.w, o.h, alphaUp), 0, 0);
      const clean = up;
      const tx = +$('txRange').value / 100;
      if (tx > 0) {
        st.set(10, 'run');
        up = await RF.naturalTexture(clean, o.w, o.h, tx, faceMask);
        log('Natural texture: fine real-photo grain (' + (tx * 5).toFixed(1) + '/255 in mid-tones' + (faceMask ? ', half strength on faces' : '') + ') so surfaces look like a real ' + o.title + ' photo, not a painting', 'ok');
        actx.putImageData(toImageData(up, o.w, o.h, alphaUp), 0, 0);
        st.set(10, 'done');
      } else { st.set(10, 'skip'); log('Natural texture off'); }
      st.set(11, 'done'); setProg(1);
      const secs = (performance.now() - t0) / 1000;
      log('Done in ' + fmtTime(secs), 'ok');
      state.result = { rgb: up, clean: clean, ultra: ultra, w: o.w, h: o.h, option: o, secs: secs, consistency: cons, gain: gain, edgeX: edgeX, blurUp: bUp, blurPlain: bPlain, alpha: alphaUp, faceMask: faceMask, faceSkin: faceSkin, view: 'base', faces: facesDone, texts: boxes.filter(b => b.match && b.match.ok).length, engine: engine.renderer };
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
  $('upgradeBtn').onclick = async () => {
    await runUpgrade();
    if ($('unblurPre').checked && state.result && !state.busy && $('phaseDone').classList.contains('active')) runUnblur();
  };
  $('cancelBtn').onclick = () => { if (state.abort) state.abort.aborted = true; };

  function showDone(keepView) {
    const r = state.result;
    show('phaseDone');
    $('unblurChk').checked = r.view === 'unblur';
    $('unblurBox').classList.remove('busy');
    const ue = r.variants && r.variants.unblur ? null : unblurSeconds(r);
    $('unblurInfo').textContent = r.variants && r.variants.unblur
      ? (r.view === 'unblur' ? 'On: every pixel rebuilt a second time (' + fmtTime(r.variants.unblur.secs) + '). Switch off to compare.' : 'Ready: switch on to show the unblurred picture.')
      : 'Takes every pixel through the network a second time for a much cleaner, crisper picture' + (ue ? ' (about ' + fmtTime(ue) + ' more)' : '');
    $('doneRes').textContent = r.option.title;
    $('doneDims').textContent = r.w + ' × ' + r.h + ' pixels (' + (r.w * r.h / 1e6).toFixed(2) + ' MP)';
    const q = r.consistency >= 35 ? 'excellent' : r.consistency >= 30 ? 'very good' : r.consistency >= 26 ? 'good' : 'fair';
    $('doneMetrics').innerHTML =
      metric('Time', fmtTime(r.secs + (r.view === 'unblur' ? r.variants.unblur.secs : 0)), r.view === 'unblur' ? 'incl. unblur' : '') +
      metric('Engine', r.engine.length > 24 ? r.engine.slice(0, 22) + '…' : r.engine) +
      metric('Faithful to original', r.consistency.toFixed(1) + ' dB', q) +
      (r.edgeX ? metric('Edge sharpness', r.edgeX.toFixed(2) + '×', 'vs normal resize (blur ' + r.blurPlain.toFixed(2) + ' → ' + r.blurUp.toFixed(2) + ' px)')
        : metric('Edge detail', r.gain.toFixed(2) + '×', 'vs normal resize')) +
      metric('Faces rebuilt', String(r.faces || 0)) +
      metric('Text rebuilt', String(r.texts), r.texts ? 'box(es)' : '') +
      metric('Pixels', (r.w * r.h).toLocaleString(), 'was ' + (state.img.w * state.img.h).toLocaleString());
    $('honestNote').textContent = 'Drag the white line on the picture to compare before/after; scroll to zoom. AI upscaling rebuilds detail from patterns it has learned — it makes images far sharper, but it cannot read information the camera never captured (like tiny unreadable text). For that, use the text helper.' +
      (r.faces ? ' Faces were rebuilt by a face network and locked to the real face\'s geometry, colours and shading; the finest detail (eyelashes, skin texture) is AI-generated. Lower "Face AI detail" in Advanced settings for an even closer likeness.' : '');
    $('viewChips').hidden = false;
    if (keepView) return;
    for (const d of document.querySelectorAll('#viewChips .chip')) d.classList.toggle('active', d.dataset.view === 'compare');
    viewer.split = 0.5;
    viewer.setMode('compare');
    viewer.fitView();
  }

  // ---------------- unblur (second full pass) ----------------
  const UNBLUR_STAGES = [
    ['True-detail mapping', 'Shrinks the finished picture to the size where every pixel is crisp'],
    ['Neural re-reconstruction', 'The network rebuilds every pixel again from that clean version'],
    ['Fidelity lock', 'Guided back-projection against your original keeps colours and shapes true'],
    ['Natural texture', 'Fine real-photo grain so it looks like a real photo, not a painting'],
    ['Final verification', 'Measures edge sharpness and encodes the image']
  ];
  /** The finished picture is shrunk by f (to where it is pixel-sharp) and rebuilt by the network back to full size. */
  //  Ultra: a gentle shrink (about scale x 0.4, kept within ~12 minutes of GPU time) rebuilt by the Ultra network;
  //  Standard: a stronger shrink rebuilt by the compact network at full noise cleanup.
  function unblurPlan(r) {
    const sel = $('modelSel').value, engine = getEngine();
    const ultra = window.UnblurifyUltra && sel !== 'standard' && (r.ultra != null ? r.ultra : useUltra(r.option));
    if (ultra) {
      let f = Math.max(1.6, Math.min(2.5, r.option.scale * 0.4));
      const sp = engine.kind === 'gpu' ? ultraSpeed() : null;
      if (sp && sel !== 'ultra') { const maxPx = 720 * sp / 1.3; if (r.w * r.h / (f * f) > maxPx) f = Math.sqrt(r.w * r.h / maxPx); }
      if (f <= 3.2) return { mode: 'ultra', f: f, pw: Math.max(16, Math.round(r.w / f)), ph: Math.max(16, Math.round(r.h / f)) };
    }
    const f = Math.max(1.6, Math.min(3, r.option.scale * 0.67));
    return { mode: 'standard', f: f, pw: Math.max(16, Math.round(r.w / f)), ph: Math.max(16, Math.round(r.h / f)) };
  }
  function unblurSeconds(r) {
    const s = state.scan;
    if (!s || !s.speed) return null;
    const p = unblurPlan(r), engine = getEngine();
    let sp = engine.kind === s.engineKind ? s.speed : s.speed / (engine.kind === 'cpu' ? 20 : 0.05);
    if (engine.kind === 'cpu') sp *= (engine.threads || 1) * 0.85;
    if (p.mode === 'ultra') sp *= ULTRA_RATIO;
    return p.pw * p.ph * 1.3 / sp + r.w * r.h * 2e-6 + (p.mode === 'ultra' ? 4 : 1);
  }
  function setResultView(view) {
    const r = state.result, v = r.variants[view];
    r.view = view;
    r.rgb = v.rgb; r.consistency = v.consistency; r.gain = v.gain; r.edgeX = v.edgeX; r.blurUp = v.blurUp; r.blurPlain = v.blurPlain;
    $('cvAfter').getContext('2d').putImageData(toImageData(r.rgb, r.w, r.h, r.alpha), 0, 0);
    showDone(true);
  }
  async function runUnblur() {
    const r = state.result;
    if (!r || state.busy) return;
    if (!r.variants) r.variants = { base: { rgb: r.rgb, clean: r.clean || r.rgb, consistency: r.consistency, gain: r.gain, edgeX: r.edgeX, blurUp: r.blurUp, blurPlain: r.blurPlain } };
    if (r.variants.unblur) { setResultView('unblur'); return; }
    state.busy = true;
    const abort = { aborted: false };
    state.abort = abort;
    const img = state.img, N = r.w * r.h, p = unblurPlan(r);
    show('phaseUpgrade');
    $('upTarget').textContent = 'Unblur · ' + r.option.title + ' (' + r.w + '×' + r.h + ')';
    const st = makeStages($('upStages'), UNBLUR_STAGES);
    const log = makeLogger($('upConsole'));
    const t0 = performance.now(), est = unblurSeconds(r) || 30;
    let prog = 0, nnFrac = 0, nnStart = 0;
    const setProg = (f) => { prog = Math.max(prog, Math.min(1, f)); $('upBar').style.width = (prog * 100).toFixed(1) + '%'; $('upPct').textContent = Math.floor(prog * 100) + '%'; };
    setProg(0);
    const timer = setInterval(() => {
      const el = (performance.now() - t0) / 1000;
      $('upElapsed').textContent = fmtTime(el) + ' elapsed';
      const remain = nnStart && nnFrac > 0.04 ? (performance.now() - nnStart) / 1000 / nnFrac * (1 - nnFrac) + N * 1.5e-6 : est - el;
      $('upEta').textContent = '~' + fmtTime(Math.max(1, remain)) + ' left';
    }, 500);
    const actx = $('cvAfter').getContext('2d');
    viewer.setMode('after');
    $('viewChips').hidden = true;
    try {
      let engine = getEngine();
      log('Unblur: second full pass over all ' + N.toLocaleString() + ' pixels of the ' + r.option.title + ' result on ' + engine.renderer, 'hi');
      st.set(0, 'run');
      const baseClean = r.variants.base.clean;
      let small = RS.resampleRGB(baseClean, r.w, r.h, p.pw, p.ph, 'box');
      for (let i = 0; i < small.length; i++) small[i] = small[i] < 0 ? 0 : small[i] > 1 ? 1 : small[i];
      log('True-detail map: ' + r.w + '×' + r.h + ' averaged down ' + p.f.toFixed(2) + '× to ' + p.pw + '×' + p.ph + ', where the reconstructed detail is pixel-sharp and grain averages out');
      st.set(0, 'done'); setProg(0.02);

      st.set(1, 'run');
      let ultra = p.mode === 'ultra';
      setModel(engine, 1.0);
      log((ultra ? 'Ultra network (Real-ESRGAN x4plus)' : 'Compact network at full noise cleanup') + ': rebuilding ' + (16 * p.pw * p.ph).toLocaleString() + ' pixels from ' + (p.pw * p.ph).toLocaleString());
      st.note(1, ultra ? 'Ultra network · 23 RRDB blocks' : 'Compact network · full noise cleanup');
      nnStart = performance.now();
      let tiles = 0;
      const runNN = (eng) => (ultra ? window.UnblurifyUltra : eng).upscale({ data: small, w: p.pw, h: p.ph }, { w: r.w, h: r.h }, {
        signal: abort, forceCPU: eng.kind === 'cpu',
        onProgress: (f, info) => { nnFrac = f; st.prog(1, f); setProg(0.02 + f * 0.9); if (info.layer % 8 === 0 || info.layer === 1) st.note(1, 'Tile ' + Math.min(info.tiles, info.tile + 1) + '/' + info.tiles + ' · layer ' + info.layer + '/' + info.layers); },
        onTile: (x, y, w, h, rgbT) => { tiles++; actx.putImageData(toImageData(rgbT, w, h, null), x, y); log('Tile ' + tiles + ' rebuilt → ' + w + '×' + h + ' px at (' + x + ', ' + y + ')'); }
      });
      let out;
      try { out = await runNN(engine); }
      catch (e) {
        if (e.message === 'Cancelled' || (engine.kind === 'cpu' && !ultra)) throw e;
        if (ultra) { log('Ultra network failed (' + e.message + ') → using the compact network', 'warn'); ultra = false; }
        else { log('GPU failed (' + e.message + ') → switching to CPU engine', 'warn'); state.gpu = null; engine = getEngine(); }
        setModel(engine, 1.0);
        nnStart = performance.now();
        out = await runNN(engine);
      }
      small = null;
      if (r.faceSkin && r.faces) { // the face was already rebuilt by the face network: keep its natural skin texture, take the cleanup on hair and edges
        const base = baseClean, sk = r.faceSkin;
        for (let i = 0; i < N; i++) { const a = 0.7 * sk[i]; if (a > 0.002) for (let c = 0; c < 3; c++) out[i * 3 + c] = out[i * 3 + c] * (1 - a) + base[i * 3 + c] * a; }
        log('Face skin, eyes and lips kept 70% from the face network so they stay natural; hair and everything else fully rebuilt');
      }
      log('Re-reconstruction finished in ' + ((performance.now() - nnStart) / 1000).toFixed(1) + ' s', 'ok');
      st.set(1, 'done');
      if (abort.aborted) throw new Error('Cancelled');

      st.set(2, 'run');
      const fl = +$('flRange').value / 100;
      if (fl > 0) {
        let wm = null;
        if (r.faceMask) { wm = new Float32Array(N); for (let i = 0; i < N; i++) wm[i] = 1 - 0.75 * r.faceMask[i]; }
        out = await RF.fidelityLockGuided(out, r.w, r.h, img.rgb, img.w, img.h, fl * (ultra ? 0.3 : 0.6), 2, wm, (it) => { st.prog(2, (it + 1) / 2); log('Guided back-projection pass ' + (it + 1) + '/2'); });
        st.set(2, 'done');
      } else st.set(2, 'skip');
      setProg(0.96);

      st.set(4, 'run');
      for (let i = 0; i < out.length; i++) if (!(out[i] >= 0 && out[i] <= 1)) out[i] = out[i] > 0.5 ? 1 : 0;
      const cons = RF.consistency(out, r.w, r.h, img.rgb, img.w, img.h).psnr;
      const plain = RS.resampleRGB(img.rgb, img.w, img.h, r.w, r.h, 'lanczos3');
      const AZ = window.UnblurifyAnalyze;
      const blurOf = (rgb) => { const y = AZ.luminance(rgb, N); return AZ.psfSigma(y, r.w, r.h, AZ.sobel(y, r.w, r.h)).sigma; };
      const bUp = blurOf(out), bPlain = r.variants.base.blurPlain || blurOf(plain);
      const gain = RF.sharpness(out, r.w, r.h) / Math.max(1e-6, RF.sharpness(plain, r.w, r.h));
      const edgeX = bUp && bPlain ? bPlain / bUp : null;
      if (edgeX) log('Edge blur radius: ' + bUp.toFixed(2) + ' px (before unblur ' + (r.variants.base.blurUp || 0).toFixed(2) + ' px, normal resize ' + bPlain.toFixed(2) + ' px) → edges ' + edgeX.toFixed(2) + '× sharper than a normal resize', 'ok');
      log('Matches original (shrunk back down): ' + cons.toFixed(2) + ' dB PSNR');
      const tx = +$('txRange').value / 100;
      let shown = out;
      if (tx > 0) {
        st.set(3, 'run');
        shown = await RF.naturalTexture(out, r.w, r.h, tx, r.faceMask);
        log('Natural texture: fine real-photo grain added', 'ok');
        st.set(3, 'done');
      } else st.set(3, 'skip');
      st.set(4, 'done'); setProg(1);
      const secs = (performance.now() - t0) / 1000;
      log('Unblur done in ' + fmtTime(secs), 'ok');
      r.variants.unblur = { rgb: shown, clean: out, consistency: cons, gain: gain, edgeX: edgeX, blurUp: bUp, blurPlain: bPlain, secs: secs };
      clearInterval(timer);
      await sleep(300);
      setResultView('unblur');
      viewer.split = 0.5; viewer.setMode('compare');
      for (const d of document.querySelectorAll('#viewChips .chip')) d.classList.toggle('active', d.dataset.view === 'compare');
    } catch (e) {
      clearInterval(timer);
      console.error(e);
      if (e.message !== 'Cancelled') await modal('Unblur failed', e.message, [{ label: 'OK', value: 1 }]);
      setResultView('base');
      viewer.setMode('compare');
    } finally {
      state.busy = false;
      state.abort = null;
    }
  }
  $('unblurChk').addEventListener('change', (e) => {
    const r = state.result;
    if (!r) return;
    if (e.target.checked) runUnblur();
    else if (r.variants) setResultView('base');
  });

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
