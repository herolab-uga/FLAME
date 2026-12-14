"""Gaussian Process estimation of the spatial field.

The GP turns the sparse measurements D_t = {(x_i, y_i)} into the continuous
belief (mu_t, sigma_t^2) that the data plane carries. The covariance is the
isotropic squared exponential

    k(x, x') = sigma_f^2 exp( -||x - x'||^2 / (2 l^2) ) ,

and the posterior follows the standard conditioning equations with observation
noise sigma_n^2. Hyperparameters are optimised by marginal likelihood after the
first 20 observations and then every 25 further observations, within the bounds
in ``GPConfig``.

Two engineering details matter for an embodied agent and are implemented here
rather than left to the caller: measurements are thinned to a minimum spacing so
that a long straight drive cannot dominate the covariance matrix, and the
support set is capped at 300 points by keeping all recent measurements and
sub-sampling older ones with farthest point sampling.

The posterior variance is the epistemic uncertainty of this model under its own
covariance assumption. It is not a probability that an answer is correct, and
nothing downstream treats it as one.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from flame.data_plane import FieldBelief

from .config import GPConfig
from .geometry import Rect, farthest_point_sampling, grid_axes

try:                                   # optimiser is optional
    from scipy.optimize import minimize as _scipy_minimize
except Exception:                      # pragma: no cover
    _scipy_minimize = None


class GaussianProcessField:
    """Online GP over a planar field."""

    def __init__(self, bounds: Rect, config: Optional[GPConfig] = None):
        self.bounds = bounds
        self.config = config or GPConfig()
        self.X = np.empty((0, 2), dtype=np.float64)
        self.y = np.empty((0,), dtype=np.float64)
        self._order = np.empty((0,), dtype=np.int64)   # arrival index of each retained point
        self._counter = 0
        self.length_scale = self.config.length_scale_m
        self.signal_std = self.config.signal_std_db
        self.noise_std = self.config.noise_std_db
        self._next_optimise = self.config.optimise_after
        self._cache: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
        self.rng = np.random.default_rng(0)

    # ---------------------------------------------------------------- data --
    @property
    def n_observations(self) -> int:
        return len(self.y)

    def add(self, xy: Sequence[Sequence[float]], values: Sequence[float]) -> int:
        """Add measurements, applying spatial thinning. Returns the number kept."""
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        values = np.atleast_1d(np.asarray(values, dtype=np.float64))
        kept = 0
        for point, value in zip(xy, values):
            if self.X.size and np.min(np.linalg.norm(self.X - point, axis=1)) < self.config.thinning_m:
                continue
            self.X = np.vstack([self.X, point[None, :]])
            self.y = np.append(self.y, value)
            self._order = np.append(self._order, self._counter)
            self._counter += 1
            kept += 1
        if kept:
            self._prune()
            self._cache = None
            self._maybe_optimise()
        return kept

    def _prune(self) -> None:
        """Cap the support set, retaining recent measurements in full."""
        limit = self.config.max_support_points
        if len(self.y) <= limit:
            return
        recent = limit // 2
        idx_recent = np.argsort(self._order)[-recent:]
        older = np.setdiff1d(np.arange(len(self.y)), idx_recent)
        keep_old = older[farthest_point_sampling(self.X[older], limit - recent, self.rng)]
        keep = np.sort(np.concatenate([idx_recent, keep_old]))
        self.X, self.y, self._order = self.X[keep], self.y[keep], self._order[keep]

    # ------------------------------------------------------- hyperparameters --
    def _maybe_optimise(self) -> None:
        if self._counter >= self._next_optimise:
            self.optimise()
            self._next_optimise = self._counter + self.config.optimise_every

    def _constant_mean(self) -> float:
        """A constant prior mean removed before fitting and added back after.

        The median is used rather than the sample mean so that a first batch
        collected in a weak-signal region does not bias the whole field.
        """
        return float(np.median(self.y)) if self.y.size else 0.0

    def log_marginal_likelihood(self, length_scale: float, signal_std: float, noise_std: float) -> float:
        K = self._kernel(self.X, self.X, length_scale, signal_std)
        K[np.diag_indices_from(K)] += noise_std ** 2 + self.config.jitter
        centred = self.y - self._constant_mean()
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return -np.inf
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, centred))
        return float(
            -0.5 * centred @ alpha
            - np.sum(np.log(np.diag(L)))
            - 0.5 * len(centred) * np.log(2.0 * np.pi)
        )

    def optimise(self) -> None:
        """Maximise the log marginal likelihood within the configured bounds."""
        if len(self.y) < 3:
            return
        cfg = self.config
        bounds = [
            (np.log(cfg.length_scale_bounds[0]), np.log(cfg.length_scale_bounds[1])),
            (np.log(cfg.signal_std_bounds[0]), np.log(cfg.signal_std_bounds[1])),
            (np.log(cfg.noise_std_bounds[0]), np.log(cfg.noise_std_bounds[1])),
        ]
        x0 = np.log([self.length_scale, self.signal_std, self.noise_std])
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

        def objective(theta: np.ndarray) -> float:
            l, sf, sn = np.exp(theta)
            value = self.log_marginal_likelihood(l, sf, sn)
            return -value if np.isfinite(value) else 1e12

        if _scipy_minimize is not None:
            result = _scipy_minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
            theta = result.x if result.success or np.isfinite(result.fun) else x0
        else:
            theta = _coordinate_search(objective, x0, bounds)

        self.length_scale, self.signal_std, self.noise_std = (float(v) for v in np.exp(theta))
        self._cache = None

    def _kernel(self, a: np.ndarray, b: np.ndarray, length_scale: float, signal_std: float) -> np.ndarray:
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
        return (signal_std ** 2) * np.exp(-0.5 * d2 / (length_scale ** 2))

    # ------------------------------------------------------------ inference --
    def _factorise(self) -> Tuple[np.ndarray, np.ndarray, float]:
        if self._cache is not None:
            return self._cache
        mean = self._constant_mean()
        K = self._kernel(self.X, self.X, self.length_scale, self.signal_std)
        K[np.diag_indices_from(K)] += self.noise_std ** 2 + self.config.jitter
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, self.y - mean))
        self._cache = (L, alpha, mean)
        return self._cache

    def predict(self, query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Posterior mean and variance at arbitrary points."""
        query = np.atleast_2d(np.asarray(query, dtype=np.float64))
        if self.n_observations == 0:
            prior_mean = np.full(len(query), -70.0)
            prior_var = np.full(len(query), self.signal_std ** 2)
            return prior_mean, prior_var

        L, alpha, mean0 = self._factorise()
        Ks = self._kernel(query, self.X, self.length_scale, self.signal_std)
        mean = mean0 + Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        var = self.signal_std ** 2 - np.sum(v ** 2, axis=0)
        return mean, np.maximum(var, 1e-9)

    def raster(self, res: Optional[int] = None, valid: Optional[np.ndarray] = None) -> FieldBelief:
        """Posterior evaluated on a regular grid covering the map."""
        res = res or self.config.eval_raster
        xs, ys = grid_axes(self.bounds, res)
        gx, gy = np.meshgrid(xs, ys)
        query = np.stack([gx.ravel(), gy.ravel()], axis=1)
        # Evaluated in blocks: a 512 x 512 grid against 300 support points would
        # otherwise allocate a 78 M element cross-covariance in one go.
        means, variances = [], []
        block = 8192
        for start in range(0, len(query), block):
            m, v = self.predict(query[start:start + block])
            means.append(m)
            variances.append(v)
        mean = np.concatenate(means).reshape(res, res)
        var = np.concatenate(variances).reshape(res, res)
        return FieldBelief(xs=xs, ys=ys, mean=mean, variance=var, valid=valid)

    # --------------------------------------------------------- source peaks --
    def source_hypotheses(
        self,
        posterior: Optional[FieldBelief] = None,
        min_prominence_db: float = 3.0,
    ) -> List[Tuple[float, float, float]]:
        """Candidate source locations from local maxima of the posterior mean.

        These are hypotheses derived from the measurements available to every
        method; they are not simulator source annotations. Peaks closer than the
        merge radius are combined, and a peak has to stand at least
        ``min_prominence_db`` above the median of the field to be reported.
        """
        post = posterior or self.raster(self.config.encoder_raster)
        mean = post.mean
        step_x = float(post.xs[1] - post.xs[0]) if len(post.xs) > 1 else 1.0
        step_y = float(post.ys[1] - post.ys[0]) if len(post.ys) > 1 else 1.0
        rx = max(1, int(round(self.config.source_peak_radius_m / step_x)))
        ry = max(1, int(round(self.config.source_peak_radius_m / step_y)))

        threshold = float(np.median(mean)) + min_prominence_db
        peaks: List[Tuple[float, float, float]] = []
        rows, cols = mean.shape
        for i in range(rows):
            for j in range(cols):
                value = mean[i, j]
                if value < threshold:
                    continue
                window = mean[max(0, i - ry):i + ry + 1, max(0, j - rx):j + rx + 1]
                if value >= window.max():
                    peaks.append((float(post.xs[j]), float(post.ys[i]), float(value)))

        peaks.sort(key=lambda p: -p[2])
        merged: List[Tuple[float, float, float]] = []
        for x, y, value in peaks:
            if all(np.hypot(x - mx, y - my) > self.config.source_merge_radius_m for mx, my, _ in merged):
                merged.append((x, y, value))
        return merged


def _coordinate_search(objective, x0: np.ndarray, bounds, iterations: int = 6) -> np.ndarray:
    """Fallback optimiser used when SciPy is unavailable."""
    best = np.array(x0, dtype=np.float64)
    best_value = objective(best)
    step = np.array([0.5, 0.5, 0.5])
    for _ in range(iterations):
        improved = False
        for k in range(len(best)):
            for direction in (+1.0, -1.0):
                candidate = best.copy()
                candidate[k] = np.clip(candidate[k] + direction * step[k], *bounds[k])
                value = objective(candidate)
                if value < best_value:
                    best, best_value, improved = candidate, value, True
        if not improved:
            step *= 0.5
    return best
