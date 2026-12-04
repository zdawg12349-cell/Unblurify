/* Unblurify - zoomable / pannable image viewer with before/after compare slider and box drawing. */
(function () {
  'use strict';

  function Viewer(opts) {
    this.el = opts.viewer;
    this.stage = opts.stage;
    this.before = opts.before;
    this.after = opts.after;
    this.overlay = opts.overlay;
    this.divider = opts.divider;
    this.zoomLabel = opts.zoomLabel;
    this.info = opts.info;
    this.w = 1; this.h = 1;          // logical (display) size
    this.zoom = 1; this.fit = true;
    this.tx = 0; this.ty = 0;
    this.mode = 'single';            // single | compare | before | after
    this.split = 0.5;
    this.drawHandler = null;         // when set: function(type, x, y) in overlay coordinates
    this.overlayScale = 1;           // overlay pixels per logical pixel
    this._bind();
    new ResizeObserver(() => { if (this.fit) this.fitView(); else this._apply(); }).observe(this.el);
  }

  Viewer.prototype.setSize = function (w, h) {
    this.w = w; this.h = h;
    this.stage.style.width = w + 'px';
    this.stage.style.height = h + 'px';
    this.fitView();
  };

  Viewer.prototype.fitView = function () {
    const r = this.el.getBoundingClientRect();
    const z = Math.min((r.width - 24) / this.w, (r.height - 24) / this.h);
    this.zoom = Math.max(0.02, z);
    this.tx = (r.width - this.w * this.zoom) / 2;
    this.ty = (r.height - this.h * this.zoom) / 2;
    this.fit = true;
    this._apply();
  };

  Viewer.prototype.setZoom = function (z, cx, cy) {
    const r = this.el.getBoundingClientRect();
    if (cx === undefined) { cx = r.width / 2; cy = r.height / 2; }
    z = Math.max(0.02, Math.min(32, z));
    const px = (cx - this.tx) / this.zoom, py = (cy - this.ty) / this.zoom;
    this.zoom = z;
    this.tx = cx - px * z; this.ty = cy - py * z;
    this.fit = false;
    this._apply();
  };

  Viewer.prototype._apply = function () {
    this.stage.style.transform = 'translate(' + this.tx + 'px,' + this.ty + 'px) scale(' + this.zoom + ')';
    this.stage.style.setProperty('--inv', String(1 / this.zoom));
    // pixelated rendering when zoomed in past 1:1 of the "after" canvas
    const pxPer = this.zoom * (this.w / Math.max(1, this.after.width || this.w));
    this.stage.classList.toggle('pixelated', pxPer >= 3);
    if (this.zoomLabel) this.zoomLabel.textContent = this.fit ? 'Fit' : Math.round(this.zoom * 100) + '%';
    this._applySplit();
  };

  Viewer.prototype.setMode = function (m) {
    this.mode = m;
    this.before.style.display = (m === 'after') ? 'none' : '';
    this.after.style.display = (m === 'before' || m === 'single') ? 'none' : '';
    this.divider.hidden = m !== 'compare';
    this._applySplit();
  };

  Viewer.prototype._applySplit = function () {
    if (this.mode === 'compare') {
      const pct = this.split * 100;
      this.before.style.clipPath = 'inset(0 ' + (100 - pct) + '% 0 0)';
      this.after.style.clipPath = 'inset(0 0 0 ' + pct + '%)';
      this.divider.style.left = pct + '%';
      this.before.style.zIndex = 2;
    } else {
      this.before.style.clipPath = ''; this.after.style.clipPath = ''; this.before.style.zIndex = '';
    }
  };

  /** Convert client coords to logical image coords. */
  Viewer.prototype.toImage = function (clientX, clientY) {
    const r = this.el.getBoundingClientRect();
    return { x: (clientX - r.left - this.tx) / this.zoom, y: (clientY - r.top - this.ty) / this.zoom };
  };

  Viewer.prototype._bind = function () {
    const el = this.el;
    let drag = null;
    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      this.setZoom(this.zoom * Math.pow(1.0018, -e.deltaY), e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      el.setPointerCapture(e.pointerId);
      const p = this.toImage(e.clientX, e.clientY);
      if (this.drawHandler) {
        const used = this.drawHandler('down', p.x * this.overlayScale, p.y * this.overlayScale, e);
        if (used) { drag = { type: 'draw' }; return; }
      }
      if (this.mode === 'compare') {
        const sx = this.split * this.w;
        if (Math.abs(p.x - sx) * this.zoom < 24) { drag = { type: 'split' }; return; }
      }
      drag = { type: 'pan', x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty };
      el.classList.add('panning');
    });
    el.addEventListener('pointermove', (e) => {
      const p = this.toImage(e.clientX, e.clientY);
      if (this.info && p.x >= 0 && p.y >= 0 && p.x < this.w && p.y < this.h) {
        const s = this.infoScale || 1;
        this.info.textContent = 'x ' + Math.floor(p.x * s) + '  y ' + Math.floor(p.y * s);
      }
      if (!drag) {
        if (this.drawHandler) this.drawHandler('hover', p.x * this.overlayScale, p.y * this.overlayScale, e);
        return;
      }
      if (drag.type === 'draw') this.drawHandler('move', p.x * this.overlayScale, p.y * this.overlayScale, e);
      else if (drag.type === 'split') { this.split = Math.max(0, Math.min(1, p.x / this.w)); this._applySplit(); }
      else { this.tx = drag.tx + e.clientX - drag.x; this.ty = drag.ty + e.clientY - drag.y; this.fit = false; this._apply(); }
    });
    const end = (e) => {
      if (drag && drag.type === 'draw') { const p = this.toImage(e.clientX, e.clientY); this.drawHandler('up', p.x * this.overlayScale, p.y * this.overlayScale, e); }
      drag = null; el.classList.remove('panning');
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
  };

  window.UnblurifyViewer = Viewer;
})();
