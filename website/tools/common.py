"""Shared helpers for the website asset exporters.

Every exporter writes a pair of files per dataset:

    <name>.json   metadata + an index of the binary arrays
    <name>.bin    the arrays, each 4-byte aligned, little-endian

The JS loader (src/shared/assets.js) reads the index and wraps each array in a
typed array view, applying the optional ``scale`` (value = stored / scale).
Keeping the format this small means no third-party decoder ships with the site.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]          # the repository root
SITE = Path(__file__).resolve().parents[1]          # website/
ASSETS = SITE / "public" / "assets"

DTYPES = {
    "uint8": np.uint8, "int8": np.int8, "uint16": np.uint16, "int16": np.int16,
    "uint32": np.uint32, "int32": np.int32, "float32": np.float32,
}


class Pack:
    """Accumulates typed arrays into one aligned binary blob."""

    def __init__(self):
        self.chunks: list[bytes] = []
        self.index: dict[str, dict] = {}
        self.offset = 0

    def add(self, name: str, array, dtype: str, scale: float | None = None,
            offset: float | None = None):
        a = np.asarray(array)
        if scale is not None or offset is not None:
            off = 0.0 if offset is None else offset
            sc = 1.0 if scale is None else scale
            a = np.round((a.astype(np.float64) - off) * sc)
            info = np.iinfo(DTYPES[dtype]) if np.issubdtype(DTYPES[dtype], np.integer) else None
            if info is not None:
                a = np.clip(a, info.min, info.max)
        a = np.ascontiguousarray(a.astype(DTYPES[dtype]))
        raw = a.tobytes(order="C")
        pad = (-self.offset) % 4
        if pad:
            self.chunks.append(b"\0" * pad)
            self.offset += pad
        self.index[name] = {
            "dtype": dtype, "shape": list(a.shape), "byteOffset": self.offset,
            "length": int(a.size),
            **({"scale": scale} if scale is not None else {}),
            **({"offset": offset} if offset is not None else {}),
        }
        self.chunks.append(raw)
        self.offset += len(raw)

    def save(self, out_dir: Path, name: str, meta: dict):
        out_dir.mkdir(parents=True, exist_ok=True)
        bin_path = out_dir / f"{name}.bin"
        bin_path.write_bytes(b"".join(self.chunks))
        meta = dict(meta)
        meta["bin"] = f"{name}.bin"
        meta["arrays"] = self.index
        (out_dir / f"{name}.json").write_text(json.dumps(meta, separators=(",", ":"), default=_json_default))
        return bin_path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def r(x, nd=3):
    """Round floats (and nested lists) for compact JSON."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in x]
    return round(float(x), nd)
