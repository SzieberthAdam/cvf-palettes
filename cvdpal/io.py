"""Palette file formats.

* JASC-PAL (``.pal``): the text palette format read by most pixel-art and
  image editors.
* HEX (``.hex``): one ``RRGGBB`` per line, as used by Lospec and others.
* PNG strip (``.png``): one palette per pixel row, one colour per pixel,
  recompressed by OptiPNG at its strongest setting when it is installed
  (on the PATH or in ``C:/bin``).

Palettes are handled as ``uint8`` arrays of shape ``(n_colors, 3)``; PNG
strips as arrays of shape ``(n_palettes, n_colors, 3)``.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

__all__ = [
    "read_pal",
    "write_pal",
    "read_hex",
    "write_hex",
    "read_png",
    "write_png",
    "hexstr",
]


def _as_palette(colors) -> np.ndarray:
    arr = np.asarray(colors)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"expected an (n, 3) colour array, got shape {arr.shape}")
    if arr.min() < 0 or 255 < arr.max():
        raise ValueError("colour components must be within 0..255")
    return arr.astype(np.uint8)


def hexstr(rgb, prefix="#") -> str:
    """``(r, g, b)`` -> ``'#rrggbb'``."""
    r, g, b = (int(v) for v in rgb)
    return f"{prefix}{r:02x}{g:02x}{b:02x}"


def read_pal(path) -> np.ndarray:
    lines = pathlib.Path(path).read_text(encoding="ascii").splitlines()
    if lines[:2] != ["JASC-PAL", "0100"]:
        raise ValueError(f"{path}: not a JASC-PAL file")
    n = int(lines[2])
    return _as_palette([[int(v) for v in line.split()] for line in lines[3 : 3 + n]])


def write_pal(path, colors) -> None:
    pal = _as_palette(colors)
    lines = ["JASC-PAL", "0100", str(len(pal))] + [f"{r} {g} {b}" for r, g, b in pal]
    pathlib.Path(path).write_text("\r\n".join(lines) + "\r\n", encoding="ascii", newline="")


def read_hex(path) -> np.ndarray:
    words = pathlib.Path(path).read_text(encoding="ascii").split()
    return _as_palette([[int(w.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)] for w in words])


def write_hex(path, colors) -> None:
    pal = _as_palette(colors)
    text = "\n".join(hexstr(c, prefix="").upper() for c in pal) + "\n"
    pathlib.Path(path).write_text(text, encoding="ascii", newline="\n")


def read_png(path) -> np.ndarray:
    """PNG strip -> ``(n_palettes, n_colors, 3)`` uint8 array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


#: OptiPNG at its strongest: every preset trial and every zlib level, no metadata.
OPTIPNG_ARGS = ("-o7", "-zm1-9", "-strip", "all", "-quiet")
_optipng: str | None | bool = False  # False: not looked up yet


def optipng_path() -> str | None:
    """OptiPNG on the PATH, else ``C:/bin/optipng.exe``; None if neither."""
    global _optipng
    if _optipng is False:
        _optipng = shutil.which("optipng") or next(
            (str(p) for p in (pathlib.Path("C:/bin/optipng.exe"),) if p.is_file()), None)
        if _optipng is None:
            print("warning: no optipng, the PNG files are not recompressed", file=sys.stderr)
    return _optipng


def write_png(path, palettes) -> None:
    """Write palettes as a PNG strip (an ``(n, 3)`` array is a single row),
    one pixel per colour, then recompress it with OptiPNG."""
    arr = np.asarray(palettes, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[None]
    Image.fromarray(arr, "RGB").save(path, optimize=True)
    if exe := optipng_path():
        subprocess.run([exe, *OPTIPNG_ARGS, str(path)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
