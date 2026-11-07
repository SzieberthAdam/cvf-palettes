"""Colour to grey conversion ("grayscale vision").

The grey value of an sRGB colour is defined as the 8-bit neutral grey that is
closest to it by CIEDE2000.

That definition has a closed form (see ``docs/gray-conversion.md``):

* For a neutral reference colour the CIEDE2000 hue term vanishes and the
  chroma term does not depend on which grey is chosen.  The difference reduces
  to ``sqrt((dL / S_L)^2 + K)`` where ``K`` is a constant of the colour.
* Hence the closest grey depends only on the lightness L* of the colour,
  which in turn depends only on its relative luminance Y.
* The 8-bit greys partition the L* axis into 256 intervals.  The 255 interval
  boundaries are found once, by bisection, where the two neighbouring greys
  are equally distant.  Converting a colour is then a single ``searchsorted``.

This replaces the 4096x4096 grey Hald CLUT of the old project, which was
built by brute force and then smoothed.
"""

from __future__ import annotations

import functools

import numpy as np

from . import color

__all__ = [
    "GRAY_LIGHTNESS",
    "lightness_thresholds",
    "lightness_to_gray",
    "srgb_to_gray",
    "srgb_to_gray_rounded_luminance",
]

GRAY_LIGHTNESS: np.ndarray = color.srgb_to_lab(
    np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(256, 3)
)[:, 0]
"""CIE L* of the 256 neutral 8-bit greys (index = grey level)."""


def _de_to_gray(lightness, gray_l):
    """dL / S_L part of CIEDE2000 between lightness values and a grey."""
    l50 = (0.5 * (lightness + gray_l) - 50.0) ** 2
    s_l = 1.0 + 0.015 * l50 / np.sqrt(20.0 + l50)
    return np.abs(gray_l - lightness) / s_l


@functools.cache
def lightness_thresholds() -> np.ndarray:
    """L* boundaries between consecutive grey levels (255 values, ascending).

    ``thresholds[k]`` is the L* at which grey ``k`` and grey ``k + 1`` are
    equally distant by CIEDE2000.
    """
    lo = GRAY_LIGHTNESS[:-1].copy()
    hi = GRAY_LIGHTNESS[1:].copy()
    gl0, gl1 = GRAY_LIGHTNESS[:-1], GRAY_LIGHTNESS[1:]
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        closer_to_lower = _de_to_gray(mid, gl0) <= _de_to_gray(mid, gl1)
        lo = np.where(closer_to_lower, mid, lo)
        hi = np.where(closer_to_lower, hi, mid)
    return lo


def lightness_to_gray(lightness):
    """CIE L* -> closest 8-bit grey level by CIEDE2000 (ties go to the darker)."""
    xp = color.xp_of(lightness)
    th = xp.asarray(lightness_thresholds())
    return xp.searchsorted(th, lightness, side="left").astype(xp.uint8)


def srgb_to_gray(rgb):
    """sRGB colours (last axis = RGB) -> closest 8-bit grey level (uint8).

    Only the luminance of the colour is needed, so this is cheap: a table
    lookup per channel, one dot product, one cube root and a binary search.
    """
    y = color.relative_luminance(rgb)
    return lightness_to_gray(color.y_to_lightness(y))


def main(argv=None) -> int:
    """Export the grey conversion as a level-16 Hald CLUT PNG."""
    import argparse  # noqa: PLC0415

    from . import haldclut  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m cvdpal.gray", description=main.__doc__)
    ap.add_argument("out", help="output PNG path, e.g. gray.png")
    args = ap.parse_args(argv)
    haldclut.write(args.out, haldclut.apply_to_identity(srgb_to_gray))
    print(f'"{args.out}" saved.')
    return 0


def srgb_to_gray_rounded_luminance(rgb):
    """Reference method: grey = round(sRGB-encode(Y)).

    Equivalent to ``srgb_to_gray`` except at interval boundaries, where it
    can differ by one level.  Kept for comparison only.
    """
    xp = color.xp_of(rgb)
    y = color.relative_luminance(rgb)
    return xp.rint(color.linear_to_srgb(y) * 255.0).astype(xp.uint8)


if __name__ == "__main__":
    import sys

    sys.exit(main())
