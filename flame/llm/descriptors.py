"""Typed descriptors of the memory tokens.

Each projected token is accompanied in the prompt by an ordered descriptor
giving its type, parent, semantic label, centroid, extent and regional posterior
statistics. Without it the model receives a vector it cannot address: it can use
the field information but not say which region the information belongs to, which
is what the descriptor ablation removes.

Three formats are provided. The full descriptor is the default; the compact and
minimal formats trade descriptor text for context length and are the operating
points reported in the cost analysis.

Numbers in text are rounded to two decimals. The projected tokens keep their
full representation - the rounding applies to what is read, not to what is
computed on.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..memory.supports import Support

FORMATS = ("full", "compact", "minimal")


def describe_token(
    index: int,
    support: Support,
    state: str = "factual",
    fmt: str = "full",
) -> str:
    """Render one token descriptor.

    ``state`` distinguishes an observed region from a predicted one; the label
    ``edited`` is what tells the model that a value was produced by the
    counterfactual transition rather than measured.
    """
    if fmt not in FORMATS:
        raise ValueError(f"unknown descriptor format {fmt!r}")

    stats = support.statistics
    cx, cy = support.centroid
    w, h = support.extent
    parent = support.parent if support.parent >= 0 else 0
    label = support.label or support.kind
    suffix = " state=edited" if state == "counterfactual" else ""

    if fmt == "minimal":
        return f"[token={index} type={support.kind}{suffix}]"

    if fmt == "compact":
        return (
            f"[token={index} type={support.kind} parent={parent} label={label} "
            f"center=({cx:.2f},{cy:.2f}) "
            f"mean={stats.get('mean', 0.0):.2f} std={stats.get('std', 0.0):.2f}{suffix}]"
        )

    return (
        f"[token={index} type={support.kind} parent={parent} label={label} "
        f"center=({cx:.2f},{cy:.2f}) extent=({w:.2f},{h:.2f}) "
        f"mean={stats.get('mean', 0.0):.2f} std={stats.get('std', 0.0):.2f} "
        f"min={stats.get('min', 0.0):.2f} max={stats.get('max', 0.0):.2f} "
        f"uncertainty_mean={stats.get('uncertainty_mean', 0.0):.2f} "
        f"uncertainty_max={stats.get('uncertainty_max', 0.0):.2f}{suffix}]"
    )


def describe_memory(
    supports: Sequence[Support],
    state: str = "factual",
    fmt: str = "full",
    offset: int = 0,
) -> List[str]:
    return [
        describe_token(offset + index, support, state, fmt)
        for index, support in enumerate(supports)
    ]


def region_index(supports: Sequence[Support]) -> Dict[str, int]:
    """Token index of each addressable region, so a navigation decision can be
    traced back to the token it was made from."""
    out: Dict[str, int] = {}
    for index, support in enumerate(supports):
        if support.kind == "room" and support.region:
            out[support.region] = index
    return out
