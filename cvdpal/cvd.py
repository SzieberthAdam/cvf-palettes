"""Colour vision deficiency simulation.

Two dichromat models are implemented, both as 3x3 matrices on linear sRGB:

* Machado, Oliveira and Fernandes (2009), severity 1.0 matrices, as
  published by the authors and reproduced by colour-science.
* Brettel, Vienot and Mollon (1997), two half-plane projections per
  deficiency.

``DEFAULT_MODEL`` picks the model per deficiency: Machado for protanopia and
deuteranopia, Brettel for tritanopia.  The Machado paper does not model
tritanopia; its tritan matrix is a 20 nm S-cone shift (tritanomaly).

Two forms are provided:

* ``simulate_lab``: the simulated colour straight to CIELAB, without
  rounding to 8 bits and without clipping to the sRGB gamut.  This is what
  the palette search uses: clipping is a display necessity, not part of the
  models, and CIELAB is defined for out-of-gamut colours.
* ``simulate_srgb8``: the simulated colour as displayable 8-bit sRGB,
  clipped and rounded.  It is used to export CLUTs for external tools.  With
  ``model="machado"`` it reproduces the ``*.machado2010.png`` Hald CLUTs of
  the old project bit for bit.

The vision types of the project, with their CIELAB view of a colour, are
collected in ``VISIONS`` and ``vision_lab``.

See docs/cvd-simulation.md for the review behind these choices.
"""

from __future__ import annotations

import numpy as np

from . import color, gray

__all__ = [
    "DEFAULT_MODEL",
    "MACHADO_2009",
    "VISIONS",
    "simulate_linear",
    "simulate_srgb8",
    "simulate_lab",
    "vision_lab",
]

# Machado, Oliveira and Fernandes (2009), Table 1, severity 1.0.
# Output = M @ input, both linear sRGB.
MACHADO_2009 = {
    "protanopia": np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ]),
    "deuteranopia": np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ]),
    "tritanopia": np.array([
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ]),
}
for _m in MACHADO_2009.values():
    _m.flags.writeable = False

VISIONS = ("normal", "protanopia", "deuteranopia", "tritanopia", "achromatopsia")

DEFAULT_MODEL = {
    "protanopia": "machado",
    "deuteranopia": "machado",
    "tritanopia": "brettel",
}

# --- Brettel, Viénot and Mollon (1997) ------------------------------------
# Smith and Pokorny (1975) cone fundamentals from Judd-Vos XYZ.  The row
# scales do not matter: the projection is invariant under per-cone scaling.
SMITH_POKORNY_XYZ_TO_LMS = np.array([
    [0.15514, 0.54312, -0.03286],
    [-0.15514, 0.45684, 0.03286],
    [0.0, 0.0, 0.00801],
])
# Judd-Vos modified CIE 1931 2-degree colour matching functions at the
# anchor wavelengths (CVRL, ciexyzjv.csv).
_JUDD_VOS_XYZ = {
    475: (1.328700e-01, 1.128400e-01, 9.422000e-01),
    485: (5.698500e-02, 1.698700e-01, 5.864000e-01),
    575: (8.439400e-01, 9.155800e-01, 1.970600e-03),
    660: (1.616100e-01, 6.100000e-02, 1.190600e-05),
}
# Missing cone index and the two anchor wavelengths seen alike by both eyes
# of unilateral dichromats.
_BRETTEL_SETUP = {
    "protanopia": (0, (475, 575)),
    "deuteranopia": (1, (475, 575)),
    "tritanopia": (2, (485, 660)),
}


def _brettel_params(kind: str):
    """Two RGB->RGB projection matrices and the RGB normal choosing between them.

    Colours with ``rgb_lin @ normal >= 0`` use ``matrices[0]``.
    """
    missing, anchors = _BRETTEL_SETUP[kind]
    T = SMITH_POKORNY_XYZ_TO_LMS @ color.SRGB_TO_XYZ  # linear sRGB -> LMS
    Tinv = np.linalg.inv(T)
    white = T @ np.ones(3)  # neutral axis: sRGB white (D65), so greys stay grey
    mats = []
    for wl in anchors:
        n = np.cross(white, SMITH_POKORNY_XYZ_TO_LMS @ np.array(_JUDD_VOS_XYZ[wl]))
        P = np.eye(3)
        P[missing] = -n / n[missing]
        P[missing, missing] = 0.0
        mats.append(Tinv @ P @ T)
    # Separation plane: spanned by the neutral axis and the missing cone axis.
    axis = np.zeros(3)
    axis[missing] = 1.0
    sep = np.cross(white, axis)
    a0 = SMITH_POKORNY_XYZ_TO_LMS @ np.array(_JUDD_VOS_XYZ[anchors[0]])
    if sep @ a0 < 0:
        sep = -sep
    return np.stack(mats), T.T @ sep


def _neutral(rgb, xp):
    return (rgb[..., 0] == rgb[..., 1]) & (rgb[..., 1] == rgb[..., 2])


def simulate_linear(rgb, kind: str, clip: bool = False, dtype=np.float64,
                    model: str | None = None):
    """sRGB (8-bit or float in [0, 1]) -> simulated linear RGB.

    ``model`` is ``"machado"`` (Machado et al. 2009), ``"brettel"``
    (Brettel et al. 1997) or ``None`` for ``DEFAULT_MODEL[kind]``.
    ``clip=True`` clips the result to the sRGB gamut.

    Neutral input is returned unchanged.  Both models map the grey axis onto
    itself; the published six-digit Machado matrices miss that by up to 1e-6
    per row, which would leave a spurious chroma on greys (see ``color``).
    """
    xp = color.xp_of(rgb)
    rgb = xp.asarray(rgb)
    lin = color.srgb_to_linear(rgb, dtype=dtype)
    model = model or DEFAULT_MODEL[kind]
    if model == "machado":
        out = lin @ xp.asarray(MACHADO_2009[kind].T, dtype=dtype)
    elif model == "brettel":
        mats, sep = _brettel_params(kind)
        side = (lin @ xp.asarray(sep, dtype=dtype)) >= 0
        out = xp.where(side[..., None],
                       lin @ xp.asarray(mats[0].T, dtype=dtype),
                       lin @ xp.asarray(mats[1].T, dtype=dtype))
    else:
        raise ValueError(f"unknown model {model!r}")
    if clip:
        out = xp.clip(out, 0.0, 1.0)
    return xp.where(_neutral(rgb, xp)[..., None], lin, out)


def simulate_srgb8(rgb, kind: str, model: str | None = None):
    """sRGB -> simulated 8-bit sRGB (clipped, encoded, rounded)."""
    xp = color.xp_of(rgb)
    lin = simulate_linear(rgb, kind, clip=True, model=model)
    return xp.rint(color.linear_to_srgb(lin) * 255.0).astype(xp.uint8)


def simulate_lab(rgb, kind: str, clip: bool = False, dtype=np.float64,
                 model: str | None = None):
    """sRGB -> CIELAB of the simulated colour, without 8-bit rounding."""
    xp = color.xp_of(rgb)
    rgb = xp.asarray(rgb)
    lin = simulate_linear(rgb, kind, clip=clip, dtype=dtype, model=model)
    lab = color.xyz_to_lab(lin @ xp.asarray(color.SRGB_TO_XYZ.T, dtype=dtype))
    lab[..., 1:] = xp.where(_neutral(rgb, xp)[..., None], 0.0, lab[..., 1:])
    return lab


def vision_lab(rgb, vision: str, clip: bool = False, dtype=np.float64):
    """CIELAB of a colour as seen with ``vision`` (one of ``VISIONS``).

    ``achromatopsia`` is the CIELAB of the 8-bit grey from ``gray``.
    """
    if vision == "normal":
        return color.srgb_to_lab(rgb, dtype=dtype)
    if vision == "achromatopsia":
        xp = color.xp_of(rgb)
        g = gray.srgb_to_gray(rgb)
        lab = xp.zeros(g.shape + (3,), dtype=dtype)
        lab[..., 0] = xp.asarray(gray.GRAY_LIGHTNESS, dtype=dtype)[g]
        return lab
    return simulate_lab(rgb, vision, clip=clip, dtype=dtype)


def vision_srgb8(rgb, vision: str):
    """8-bit sRGB of a colour as seen with ``vision``, for display.

    CVD simulations are clipped to the gamut; ``achromatopsia`` is the grey
    from ``gray``.
    """
    rgb = np.asarray(rgb, dtype=np.uint8)
    if vision == "normal":
        return rgb.copy()
    if vision == "achromatopsia":
        g = np.asarray(gray.srgb_to_gray(rgb), dtype=np.uint8)
        return np.repeat(g[..., None], 3, axis=-1)
    return simulate_srgb8(rgb, vision)


def main(argv=None) -> int:
    """Export the simulations as level-16 Hald CLUT PNGs."""
    import argparse  # noqa: PLC0415
    import pathlib  # noqa: PLC0415

    from . import haldclut  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m cvdpal.cvd", description=main.__doc__)
    ap.add_argument("outdir", help="output directory")
    ap.add_argument("--kinds", nargs="+", default=list(DEFAULT_MODEL), choices=list(DEFAULT_MODEL))
    ap.add_argument("--model", choices=["machado", "brettel"],
                    help="model for all kinds (default: DEFAULT_MODEL per kind)")
    args = ap.parse_args(argv)
    out = pathlib.Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = {"machado": "machado2009", "brettel": "brettel1997"}
    for kind in args.kinds:
        model = args.model or DEFAULT_MODEL[kind]
        path = out / f"{kind}.{suffix[model]}.png"
        haldclut.write(path, haldclut.apply_to_identity(lambda c: simulate_srgb8(c, kind, model)))
        print(f'"{path}" saved.')
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
