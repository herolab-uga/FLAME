// Whether this browser can draw WebGL 2, asked once per page. The test context is given back at once: a page that
// asks on every mount (the playground's editor tab) would otherwise hold one more live context per visit.
let ok = null;
export function webglAvailable() {
  if (ok !== null) return ok;
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    ok = !!gl;
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
  } catch { ok = false; }
  return ok;
}
