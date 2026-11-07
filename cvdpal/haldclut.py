"""Hald CLUT images, for exchanging colour transforms with other software.

A Hald CLUT of level ``L`` stores a colour cube with ``L * L`` steps per
channel in an ``L**3 x L**3`` image.  At level 16 that is every 8-bit colour,
in a 4096x4096 image.  Pixel ``i`` in reading order holds the transform of
the colour ``r = i % 256``, ``g = (i // 256) % 256``, ``b = i // 65536``
(red runs fastest).

The project itself evaluates transforms directly from their formulas.  These
helpers exist to export them for external tools (ImageMagick ``-hald-clut``,
G'MIC, GIMP, ...) and to check them against third-party CLUTs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image

__all__ = ["identity", "apply_to_identity", "write", "read"]


def identity(level: int = 16) -> np.ndarray:
    """All cube colours in Hald order, shape ``(level**6, 3)``, uint8."""
    n = level * level
    if 256 % n:
        raise ValueError("level * level must divide 256")
    steps = np.round(np.arange(n) * 255 / (n - 1)).astype(np.uint8)
    b, g, r = np.meshgrid(steps, steps, steps, indexing="ij")
    return np.stack([r.ravel(), g.ravel(), b.ravel()], axis=-1)


def apply_to_identity(func: Callable[[np.ndarray], np.ndarray], level: int = 16,
                      chunk: int = 1 << 20) -> np.ndarray:
    """Evaluate ``func`` (RGB uint8 -> RGB uint8, or -> grey uint8) on the cube.

    Works in chunks to keep memory use bounded.
    """
    src = identity(level)
    out = np.empty_like(src)
    for s in range(0, len(src), chunk):
        res = np.asarray(func(src[s : s + chunk]))
        out[s : s + chunk] = res[:, None] if res.ndim == 1 else res
    return out


def write(path, colors: np.ndarray) -> None:
    side = round(len(colors) ** 0.5)
    Image.fromarray(np.asarray(colors, np.uint8).reshape(side, side, 3), "RGB").save(path)


def read(path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
