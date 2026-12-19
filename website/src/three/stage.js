// Shared three.js stage: renderer, camera, controls, optional bloom, labels,
// resize + visibility handling and an on-demand render loop.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';

export { webglAvailable } from '../shared/webgl.js';

export class Stage {
  constructor(el, { background = null, bloom = false, bloomStrength = 0.9, bloomRadius = 0.55, bloomThreshold = 0.12, fov = 35, controls = true, labels = true, minDpr = 1.5, maxDpr = 2, alpha = true, exposure = 1.0 } = {}) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha, powerPreference: 'high-performance', preserveDrawingBuffer: false });
    // at least 1.5 pixels per CSS pixel: thin edges (walls, chair legs) stop crawling while the view turns
    this.renderer.setPixelRatio(Math.min(Math.max(window.devicePixelRatio || 1, minDpr), maxDpr));
    // while the view moves on a slow GPU the frame is drawn with fewer pixels; a still view is sharp again
    this.dpr0 = this.renderer.getPixelRatio(); this.dprNow = this.dpr0;
    this.pace = { last: 0, ema: 0, streak: 0, drew: false };
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = exposure;
    this.renderer.domElement.className = 'fl-stage-canvas';
    this.renderer.domElement.style.cssText = 'display:block;width:100%;height:100%;';
    el.appendChild(this.renderer.domElement);
    this.renderer.domElement.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; });
    this.renderer.domElement.addEventListener('webglcontextrestored', () => { this.lost = false; this.invalidate(); });
    this.scene = new THREE.Scene();
    if (background) this.scene.background = new THREE.Color(background);
    this.camera = new THREE.PerspectiveCamera(fov, 1, 0.25, 150);   // near and far close in: no depth fighting on the floor layers
    this.camera.position.set(8, 14, 18);
    if (labels) {
      this.labels = new CSS2DRenderer();
      this.labels.domElement.className = 'fl-stage-labels';
      this.labels.domElement.style.cssText = 'position:absolute;inset:0;pointer-events:none;';
      el.appendChild(this.labels.domElement);
    }
    if (controls) {
      this.controls = new OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true; this.controls.dampingFactor = 0.08;
      this.controls.maxPolarAngle = Math.PI * 0.49;
      this.controls.minDistance = 3; this.controls.maxDistance = 60;
      this.controls.addEventListener('change', () => this.invalidate());
    }
    this.bloom = bloom;
    if (bloom) {
      this.composer = new EffectComposer(this.renderer);
      this.composer.addPass(new RenderPass(this.scene, this.camera));
      this.bloomPass = new UnrealBloomPass(new THREE.Vector2(256, 256), bloomStrength, bloomRadius, bloomThreshold);
      this.composer.addPass(this.bloomPass);
      this.composer.addPass(new OutputPass());
    }
    this.timer = new THREE.Timer();
    this.updaters = new Set();
    this.afterLabels = new Set();   // run after the labels are placed on a drawn frame (e.g. to move overlapping labels apart)
    this.dirty = true;
    this.running = false;
    this.visible = true;
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(el);
    this.io = new IntersectionObserver((es) => { this.visible = es[0].isIntersecting; if (this.visible) this.start(); }, { rootMargin: '200px' });
    this.io.observe(el);
    this._onVis = () => { if (!document.hidden) this.start(); };
    this._onResume = () => this.start();
    this._onScroll = () => { if (!this.running) this.start(); };
    document.addEventListener('visibilitychange', this._onVis);
    // resume after an external pause (e.g. the screenshot harness) or on any scroll
    addEventListener('flame-resume', this._onResume);
    addEventListener('scroll', this._onScroll, { passive: true });
    this.resize();
  }

  /** Keep a ShaderMaterial's uScale uniform in sync with the viewport. */
  trackScale(material) { (this.scaled ||= new Set()).add(material); if (this.pixelScale) material.uniforms.uScale.value = this.pixelScale; return material; }

  /** Add an object; any point-sprite materials inside get their uScale tracked. */
  add(obj) {
    obj.traverse?.((o) => { const m = o.material; if (m?.uniforms?.uScale) this.trackScale(m); });
    this.scene.add(obj); this.invalidate(); return obj;
  }

  /** Register fn(dt, t) called every frame while running; return true to keep animating. */
  onFrame(fn) { this.updaters.add(fn); this.start(); return () => this.updaters.delete(fn); }
  invalidate() { this.dirty = true; this.start(); }

  resize() {
    const r = this.el.getBoundingClientRect();
    const w = Math.max(10, r.width), h = Math.max(10, r.height);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    // pixels per metre at unit distance (for world-sized point sprites)
    this.pixelScale = (h * this.renderer.getPixelRatio()) / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2));
    for (const m of this.scaled ?? []) m.uniforms.uScale.value = this.pixelScale;
    if (this.composer) { this.composer.setSize(w, h); this.composer.setPixelRatio(this.renderer.getPixelRatio()); }
    if (this.labels) this.labels.setSize(w, h);
    this.invalidate();
  }

  /** Change the drawing resolution in place (no resize event); point sprites keep their size in metres. */
  setDpr(d) {
    this.dprNow = d;
    this.renderer.setPixelRatio(d);
    this.resize();
  }

  /** On screen (with a margin)? Checked every frame as well, because IntersectionObserver
   *  callbacks can arrive late when frames are slow (software WebGL, weak GPUs). */
  onScreen() {
    const r = this.el.getBoundingClientRect();
    return r.bottom > -200 && r.top < innerHeight + 200 && r.width > 0;
  }

  start() {
    if (this.disposed || this.running || !this.visible || document.hidden || !this.onScreen()) return;
    this.running = true;
    const loop = (now) => {
      if (!this.visible || document.hidden || window.__flamePause || !this.onScreen()) { this.running = false; return; }
      this.timer.update(now);
      const dt = Math.min(this.timer.getDelta(), 0.05), t = this.timer.getElapsed();
      let keep = false;
      for (const fn of this.updaters) if (fn(dt, t)) keep = true;
      if (this.controls) { this.controls.update(); }
      const moving = keep || this.dirty || this.controls?.autoRotate;
      const p = this.pace, t0 = performance.now();
      // still for a quarter second after drawing at reduced resolution: draw once more at full resolution
      if (!moving && this.dprNow < this.dpr0 && t0 - p.last > 250) { this.setDpr(this.dpr0); this.dirty = true; }
      if (!(moving || this.dirty) || this.lost) p.drew = false;
      if ((moving || this.dirty) && !this.lost) {
        // frames drawn back to back (the view keeps moving): their spacing is the frame time
        if (p.drew && p.last) { const gap = t0 - p.last; p.ema = p.ema ? p.ema * 0.85 + gap * 0.15 : gap; p.streak++; } else { p.ema = 0; p.streak = 0; }
        p.last = t0; p.drew = true;
        // ten frames in a row slower than about 40 per second: draw the moving view with 25% fewer pixels per side
        if (p.streak > 10 && p.ema > 25 && this.dprNow > 1.01) { this.setDpr(Math.max(1, this.dprNow * 0.75)); p.streak = 0; p.ema = 0; }
        this.dirty = false;
        const f0 = this.debug ? performance.now() : 0;
        if (this.composer) this.composer.render(); else this.renderer.render(this.scene, this.camera);
        if (this.debug && (this._frames = (this._frames ?? 0) + 1) <= 8) console.warn(`[3d] frame ${this._frames}: ${Math.round(performance.now() - f0)} ms, ${this.renderer.info.programs?.length ?? 0} programs`);
        if (this.labels) { this.labels.render(this.scene, this.camera); for (const fn of this.afterLabels) fn(this.camera); }
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  dispose() {
    this.disposed = true; this.visible = false;   // the loop sees this and stops
    this.ro.disconnect(); this.io.disconnect();
    document.removeEventListener('visibilitychange', this._onVis);
    removeEventListener('flame-resume', this._onResume);
    removeEventListener('scroll', this._onScroll);
    this.updaters?.clear?.(); this.afterLabels?.clear?.();
    this.renderer.dispose();
    this.renderer.forceContextLoss?.();
    this.renderer.domElement.remove();
    this.labels?.domElement.remove();
  }
}

export { THREE };
