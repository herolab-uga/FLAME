"""Raster resampling between the evaluation grid and the encoder grid.

The pipeline keeps two resolutions apart deliberately. The posterior is
evaluated on a 512 x 512 grid, which is the reference for every reported field
error and for the deterministic programs. The field encoder consumes a
128 x 128 decimation obtained by area-average pooling, and a decoded field is
bilinearly upsampled back to 512 x 512 before it is compared against anything.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:                       # avoids a cycle at import time
    from .data_plane import FieldBelief


def area_average_pool(values: np.ndarray, res: int) -> np.ndarray:
    """Decimate a 2-D array to ``res`` x ``res`` by averaging over cell blocks.

    Falls back to bilinear sampling when the source is smaller than the target
    or the sizes are not an integer multiple.
    """
    h, w = values.shape
    if h == res and w == res:
        return values.copy()
    if h < res or w < res or h % res or w % res:
        ys = np.linspace(0, h - 1, res)
        xs = np.linspace(0, w - 1, res)
        return _bilinear_sample(values, xs, ys)
    fh, fw = h // res, w // res
    return values.reshape(res, fh, res, fw).mean(axis=(1, 3))


def bilinear_upsample(values: np.ndarray, res: int) -> np.ndarray:
    h, w = values.shape
    if h == res and w == res:
        return values.copy()
    ys = np.linspace(0, h - 1, res)
    xs = np.linspace(0, w - 1, res)
    return _bilinear_sample(values, xs, ys)


def _bilinear_sample(values: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = values.shape
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    tx = (xs - x0)[None, :]
    ty = (ys - y0)[:, None]
    v00 = values[np.ix_(y0, x0)]
    v01 = values[np.ix_(y0, x1)]
    v10 = values[np.ix_(y1, x0)]
    v11 = values[np.ix_(y1, x1)]
    return (1 - ty) * ((1 - tx) * v00 + tx * v01) + ty * ((1 - tx) * v10 + tx * v11)


def resample_field(belief: "FieldBelief", res: int) -> "FieldBelief":
    """Resample a belief onto a square raster of side ``res``.

    The variance is pooled in the log domain, matching the channel the encoder
    reads, so that averaging a very certain and a very uncertain cell does not
    produce a misleadingly low variance.
    """
    from .data_plane import FieldBelief

    down = belief.mean.shape[0] > res
    mean = area_average_pool(belief.mean, res) if down else bilinear_upsample(belief.mean, res)
    log_var = np.log(np.maximum(belief.variance, 1e-12))
    log_var = area_average_pool(log_var, res) if down else bilinear_upsample(log_var, res)
    valid = area_average_pool(belief.valid.astype(np.float64), res) if down \
        else bilinear_upsample(belief.valid.astype(np.float64), res)

    xs = np.linspace(belief.xs[0], belief.xs[-1], res)
    ys = np.linspace(belief.ys[0], belief.ys[-1], res)
    return FieldBelief(
        xs=xs,
        ys=ys,
        mean=mean,
        variance=np.exp(log_var),
        valid=valid > 0.5,
    )
