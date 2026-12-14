"""Ray-traced ground-truth field with the interface of ``flame_sim.propagation.RadioField``.

The map comes from Sionna RT, traced on the 3-D USD geometry of the same scene
(settings in ``assets/wifi3d/*/meta.json``): line of sight, specular reflection and transmission,
radio materials calibrated per class and band, receiver plane at the robot antenna
height. It is stored as combined RSSI in dBm on a regular grid in the scene frame.

``at`` adds the scene's own measurement noise (``Scene.noise_std_db``) exactly as
``RadioField.at`` does, so the GP sees the same noise model and only the propagation
differs. ``breakdown`` (used by the explanatory question programs) has no ray-traced
counterpart; it reports the ray-traced RSSI and keeps the analytic model's
distance/structure split, and says so in the ``model`` field.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from flame_sim.config import PropagationConfig
from flame_sim.propagation import RadioField, _bilinear
from flame_sim.scene import Scene


class RayTracedField:
    def __init__(self, scene: Scene, maps_npz: str, config: Optional[PropagationConfig] = None,
                 key: str = "rss_combined"):
        self.scene = scene
        self.config = config or PropagationConfig()
        z = np.load(maps_npz, allow_pickle=True)
        self.xs = z["xs"].astype(np.float64)
        self.ys = z["ys"].astype(np.float64)
        grid = z[key].astype(np.float64)
        bad = ~np.isfinite(grid)
        if bad.any():                      # cells no ray reached: nearest reached value
            from scipy import ndimage
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            grid = grid[tuple(idx)]
        self.grid = grid
        self.path = str(maps_npz)
        self.settings = str(z["settings"]) if "settings" in z.files else ""
        self._analytic = RadioField(scene, self.config)
        self.blockers = self._analytic.blockers

    def _sample(self, pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        x = np.clip(pts[:, 0], self.xs[0], self.xs[-1])
        y = np.clip(pts[:, 1], self.ys[0], self.ys[-1])
        j = np.clip(np.searchsorted(self.xs, x) - 1, 0, len(self.xs) - 2)
        i = np.clip(np.searchsorted(self.ys, y) - 1, 0, len(self.ys) - 2)
        tx = (x - self.xs[j]) / (self.xs[j + 1] - self.xs[j])
        ty = (y - self.ys[i]) / (self.ys[i + 1] - self.ys[i])
        g = self.grid
        return ((1 - ty) * ((1 - tx) * g[i, j] + tx * g[i, j + 1])
                + ty * ((1 - tx) * g[i + 1, j] + tx * g[i + 1, j + 1]))

    def at(self, pts: np.ndarray, noise_rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Combined power at arbitrary points, optionally with measurement noise."""
        field = self._sample(pts)
        if noise_rng is not None and self.scene.noise_std_db > 0:
            field = field + noise_rng.normal(0.0, self.scene.noise_std_db, size=field.shape)
        return field

    def dense(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.xs, self.ys, self.grid.copy()

    def raster(self, res: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = res or self.config.eval_raster
        b = self.scene.bounds
        qx = b.x0 + (np.arange(res) + 0.5) * (b.width / res)
        qy = b.y0 + (np.arange(res) + 0.5) * (b.height / res)
        return qx, qy, _bilinear(self.grid, self.xs, self.ys, qx, qy)

    def clipped(self, field: np.ndarray) -> np.ndarray:
        lo, hi = self.config.field_clip_dbm
        return np.clip(field, lo, hi)

    def breakdown(self, x: float, y: float):
        out = self._analytic.breakdown(x, y)
        out["rssi_dbm_analytic"] = out["rssi_dbm"]
        out["rssi_dbm"] = float(self._sample([[x, y]])[0])
        out["model"] = "ray-traced RSSI; distance/structure split from the analytic model"
        return out
