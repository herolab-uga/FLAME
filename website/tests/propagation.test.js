import { describe, it, expect } from 'vitest';
import { SimWorld } from '../src/engine/world.js';
import { opts } from './helpers.js';

describe('sim propagation = release/flame/flame_sim/propagation.py', () => {
  const ids = ['sim-simple-5003', 'sim-medium-5107', 'sim-complex-5209'];
  for (const id of ids) {
    it(`${id}: matches the Python dense field`, async () => {
      const w = await SimWorld.load(id, opts);
      const { simField } = await import('../src/engine/propagation.js');
      const F = simField(w.scene, w.grid, null);
      let max = 0;
      for (let k = 0; k < F.length; k++) max = Math.max(max, Math.abs(F[k] - w.fieldStored[k]));
      expect(max).toBeLessThan(0.02);
    });
  }
});
