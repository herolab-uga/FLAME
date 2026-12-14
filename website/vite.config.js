import { defineConfig } from 'vite';
import { resolve } from 'node:path';

const PAGES = {
  site: resolve(__dirname, 'index.html'),
};

// Static site (one page). `base: './'` keeps every URL relative so dist/ can be
// served from any sub-path (GitHub Pages project sites included).
export default defineConfig({
  base: './',
  publicDir: 'public',
  build: {
    outDir: 'dist',
    assetsDir: 'bundle',
    target: 'es2022',
    chunkSizeWarningLimit: 7000,
    rollupOptions: {
      input: Object.fromEntries(Object.entries(PAGES).filter(([k]) => !process.env.FLAME_PAGES || process.env.FLAME_PAGES.split(',').includes(k))),
    },
  },
  worker: { format: 'es' },
  server: { host: true, port: 5173 },
  test: { include: ['tests/**/*.test.js'], testTimeout: 60000 },
});
