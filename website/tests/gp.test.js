import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { factorise, predictPoints, logMarginalLikelihood, optimiseHyper, GP_DEFAULTS, GaussianProcess } from '../src/engine/gp.js';

const ref = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url))).gp;

describe('GP = release/flame/flame_sim/gp.py', () => {
  it('posterior mean and variance match for fixed hyper-parameters', () => {
    const [l, sf, sn] = ref.hp;
    const F = factorise(ref.X, ref.y, { lengthScale: l, signalStd: sf, noiseStd: sn });
    const { mean, variance } = predictPoints(F, ref.Q);
    let dm = 0, dv = 0;
    for (let i = 0; i < ref.Q.length; i++) { dm = Math.max(dm, Math.abs(mean[i] - ref.mean[i])); dv = Math.max(dv, Math.abs(variance[i] - ref.var[i])); }
    expect(dm).toBeLessThan(1e-6);
    expect(dv).toBeLessThan(1e-6);
  });
  it('log marginal likelihood matches', () => {
    const [l, sf, sn] = ref.hp;
    expect(Math.abs(logMarginalLikelihood(ref.X, ref.y, l, sf, sn) - ref.lml)).toBeLessThan(1e-6);
  });
  it('Nelder–Mead reaches the L-BFGS-B optimum (within 0.05 nats)', () => {
    const hp = optimiseHyper(ref.X, ref.y, GP_DEFAULTS, { lengthScale: 1, signalStd: 10, noiseStd: 2 });
    const lml = logMarginalLikelihood(ref.X, ref.y, hp.lengthScale, hp.signalStd, hp.noiseStd);
    expect(lml).toBeGreaterThan(ref.opt.lml - 0.05);
  });
  it('thinning and support cap', () => {
    const gp = new GaussianProcess({ maxSupport: 50 });
    gp.optimiseEnabled = false;
    const pts = [], vals = [];
    for (let i = 0; i < 400; i++) { pts.push([i * 0.05, (i % 7) * 0.4]); vals.push(-50 - i * 0.01); }
    gp.add(pts, vals);
    expect(gp.n).toBeLessThanOrEqual(50);
    for (let a = 0; a < gp.n; a++) for (let b = 0; b < a; b++) expect(Math.hypot(gp.X[a][0] - gp.X[b][0], gp.X[a][1] - gp.X[b][1])).toBeGreaterThanOrEqual(0.15 - 1e-9);
  });
});
