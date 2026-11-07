"""Colour math: sRGB <-> linear RGB <-> CIE XYZ <-> CIELAB, and CIEDE2000.

Everything is vectorised and works on arrays of any shape whose last axis
holds the three components.

The functions are written against the NumPy API only, and they pick the array
module of their input (see ``xp_of``).  Passing CuPy arrays therefore runs the
same code on the GPU without any change.

Conventions (see ``docs/color-model.md``):

* sRGB as defined by IEC 61966-2-1 (piecewise transfer function).
* The RGB -> XYZ matrix is derived from the sRGB primaries and the D65 white
  point xy = (0.3127, 0.3290), so RGB white maps exactly onto the CIELAB
  reference white.  As a consequence every neutral grey has a* = b* = 0
  exactly, which the grey conversion relies on.
* CIEDE2000 with the parametric factors kL = kC = kH = 1.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "xp_of",
    "SRGB_TO_XYZ",
    "WHITE_XYZ",
    "srgb_to_linear",
    "linear_to_srgb",
    "srgb_to_xyz",
    "xyz_to_lab",
    "srgb_to_lab",
    "relative_luminance",
    "y_to_lightness",
    "delta_e_2000",
]


def xp_of(*arrays):
    """Return the array module (numpy or cupy) that owns the given arrays."""
    for a in arrays:
        mod = type(a).__module__
        if mod.startswith("cupy"):
            import cupy  # noqa: PLC0415  (optional dependency)

            return cupy
    return np


def _rgb_to_xyz_matrix() -> np.ndarray:
    """Derive the linear-RGB -> XYZ matrix from primaries and white point."""
    primaries_xy = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
    white_xy = np.array([0.3127, 0.3290])

    def xy_to_xyz(xy):
        x, y = xy
        return np.array([x / y, 1.0, (1.0 - x - y) / y])

    p = np.stack([xy_to_xyz(xy) for xy in primaries_xy], axis=1)  # columns
    s = np.linalg.solve(p, xy_to_xyz(white_xy))
    return p * s


SRGB_TO_XYZ: np.ndarray = _rgb_to_xyz_matrix()
"""Linear sRGB -> CIE XYZ (D65, Y of white = 1)."""

WHITE_XYZ: np.ndarray = SRGB_TO_XYZ.sum(axis=1)
"""XYZ of RGB (1, 1, 1); used as the CIELAB reference white."""

# Decoding table for 8-bit input: 256 entries, exact per IEC 61966-2-1.
_v = np.arange(256) / 255.0
_SRGB8_TO_LINEAR = np.where(_v <= 0.04045, _v / 12.92, ((_v + 0.055) / 1.055) ** 2.4)
del _v


def srgb_to_linear(rgb, dtype=np.float64):
    """Decode sRGB to linear light in [0, 1].

    Integer input is taken as 8-bit (0..255) and decoded through an exact
    256-entry table; float input is taken as already scaled to [0, 1].
    """
    xp = xp_of(rgb)
    rgb = xp.asarray(rgb)
    if rgb.dtype.kind in "ui":
        table = xp.asarray(_SRGB8_TO_LINEAR, dtype=dtype)
        return table[rgb]
    v = rgb.astype(dtype, copy=False)
    return xp.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin):
    """Encode linear light in [0, 1] to sRGB in [0, 1] (float, unrounded)."""
    xp = xp_of(lin)
    lin = xp.asarray(lin)
    lin = xp.clip(lin, 0.0, 1.0)
    return xp.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def srgb_to_xyz(rgb, dtype=np.float64):
    """sRGB (8-bit integers or floats in [0, 1]) -> CIE XYZ."""
    xp = xp_of(rgb)
    lin = srgb_to_linear(rgb, dtype=dtype)
    return lin @ xp.asarray(SRGB_TO_XYZ.T, dtype=dtype)


def _lab_f(t):
    xp = xp_of(t)
    d = 6.0 / 29.0
    return xp.where(t > d**3, xp.cbrt(t), t / (3.0 * d * d) + 4.0 / 29.0)


def y_to_lightness(y):
    """Relative luminance Y (white = 1) -> CIE L*."""
    return 116.0 * _lab_f(y) - 16.0


def xyz_to_lab(xyz):
    """CIE XYZ -> CIELAB relative to ``WHITE_XYZ``."""
    xp = xp_of(xyz)
    f = _lab_f(xyz / xp.asarray(WHITE_XYZ, dtype=xyz.dtype))
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return xp.stack([L, a, b], axis=-1)


def srgb_to_lab(rgb, dtype=np.float64):
    """sRGB (8-bit integers or floats in [0, 1]) -> CIELAB.

    Neutral input (R = G = B) gets a* = b* = 0 exactly.  Floating-point
    rounding would otherwise leave chroma of about 1e-14, which CIEDE2000
    amplifies through a square root (sqrt(C1 * C2) in the hue term) to
    differences of about 1e-6 -- enough to flip near-ties.
    """
    xp = xp_of(rgb)
    rgb = xp.asarray(rgb)
    lab = xyz_to_lab(srgb_to_xyz(rgb, dtype=dtype))
    neutral = (rgb[..., 0] == rgb[..., 1]) & (rgb[..., 1] == rgb[..., 2])
    lab[..., 1:] = xp.where(neutral[..., None], 0.0, lab[..., 1:])
    return lab


def relative_luminance(rgb, dtype=np.float64):
    """sRGB -> relative luminance Y (white = 1)."""
    xp = xp_of(rgb)
    lin = srgb_to_linear(rgb, dtype=dtype)
    return lin @ xp.asarray(SRGB_TO_XYZ[1], dtype=dtype)


def delta_e_2000(lab1, lab2):
    """CIEDE2000 colour difference between two CIELAB arrays (broadcasting).

    Implements Sharma, Wu & Dalal (2005), "The CIEDE2000 Color-Difference
    Formula: Implementation Notes, Supplementary Test Data, and Mathematical
    Observations", including their conventions for zero chroma.
    """
    xp = xp_of(lab1, lab2)
    lab1 = xp.asarray(lab1)
    lab2 = xp.asarray(lab2)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c_bar = 0.5 * (xp.hypot(a1, b1) + xp.hypot(a2, b2))
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - xp.sqrt(c_bar7 / (c_bar7 + 25.0**7)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = xp.hypot(a1p, b1)
    c2p = xp.hypot(a2p, b2)
    c_prod = c1p * c2p
    zero = c_prod == 0

    # hue angles in degrees, [0, 360); 0 for achromatic colours
    h1p = xp.where(c1p == 0, 0.0, xp.degrees(xp.arctan2(b1, a1p)) % 360.0)
    h2p = xp.where(c2p == 0, 0.0, xp.degrees(xp.arctan2(b2, a2p)) % 360.0)

    dLp = L2 - L1
    dCp = c2p - c1p
    dh = h2p - h1p
    dh = xp.where(dh > 180.0, dh - 360.0, xp.where(dh < -180.0, dh + 360.0, dh))
    dh = xp.where(zero, 0.0, dh)
    dHp = 2.0 * xp.sqrt(c_prod) * xp.sin(xp.radians(0.5 * dh))

    L_bar = 0.5 * (L1 + L2)
    c_bar_p = 0.5 * (c1p + c2p)
    h_sum = h1p + h2p
    h_bar = xp.where(
        xp.abs(h1p - h2p) > 180.0,
        xp.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        0.5 * h_sum,
    )
    h_bar = xp.where(zero, h_sum, h_bar)

    t = (
        1.0
        - 0.17 * xp.cos(xp.radians(h_bar - 30.0))
        + 0.24 * xp.cos(xp.radians(2.0 * h_bar))
        + 0.32 * xp.cos(xp.radians(3.0 * h_bar + 6.0))
        - 0.20 * xp.cos(xp.radians(4.0 * h_bar - 63.0))
    )
    d_theta = 30.0 * xp.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * xp.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    L50 = (L_bar - 50.0) ** 2
    s_l = 1.0 + 0.015 * L50 / xp.sqrt(20.0 + L50)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -xp.sin(xp.radians(2.0 * d_theta)) * r_c

    tl = dLp / s_l
    tc = dCp / s_c
    th = dHp / s_h
    return xp.sqrt(tl * tl + tc * tc + th * th + r_t * tc * th)
