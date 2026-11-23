"""The CVF Palette Collection page, like ``colors/cvf-palette-coll.html``.

``write(out)`` reads the palettes in ``OUT/cvfNN/`` and writes
``OUT/cvf-palette-coll.html``: a summary table of every size, the text of the
original page, and one table per size in the layout of the old
``cvf/genblogtables.py``.
"""

from __future__ import annotations

import html
import pathlib
import re

import numpy as np

from . import bruteforce as bf
from . import io as pio

SIZES = range(2, 17)
WIDTH = 64

STYLE = """a {
color: #b548c9;
position: relative;
text-decoration: none;
}
a:hover {
border-bottom: 2px solid #b548c9;
}
body {
  background-color: #151E3D;
  color: #ffffff;
}
pre {
display: inherit;
font-family: monospace;
font-size: large;
}"""

ABOUT = """My goal was to provide the  best possible color combinations  to
differentiate things for the entire humanity.

Being a deuteranop myself, I felt the soft discrimination during
all my life.  When someone with  normal color vision figures out
some color coding,  he or she rarely thinks on making it differ-
entiable for the minority who has  some kind of color blindness.
Lights, signs, panels, wires, maps, charts, tools, games... many
items are  hard to differentiate  for someone with  color vision
defficiency.

Please start thinking on making things properly visible for them
as well!

Hence these palettes.

The  CVF palettes have the highest possible perceived difference
property in the  sRGB color space  for the number of colors they
represent, considering all types of color visions:

  • Normal vision
  • Deuteranopia
  • Protanopia
  • Tritanopia
  • Achromatopsia

The first order of optimization was done by achromatopsia.  That
resulted the  {gray_link} which is the basis of
all CVF palettes. For the second order of optimization all color
visions were weighted equally.

This is  a new approach for making color blind frienly palettes.
Former authors optimized only for the most common defficiencies,
deuteranopia and protanopia.

The palettes  contain increasing number of colors  from black to
white inclusive.  The intermediate colors are evaluated using an
industry standard method to maximize the perceived difference of
the palettes.

For each number of colors  there is an assortment of palettes to
choose from with the top one being the best but none being below
90% from the best in terms of color differentiation quality."""

TECHNICAL = """Each color of a CVF palette  keeps the gray level of the GRAYSCALE
palette of the same size.  Within its gray level  (30,000-120,000
sRGB colors each)  every color is chosen to maximize the smallest
CIEDE2000 difference of all color pairs  in normal vision, prota-
nopia, deuteranopia and tritanopia.  Black and white are pure.

Protanopia  and  deuteranopia  are  simulated  by  Machado et al.
(2009), tritanopia by Brettel et al. (1997).  The simulations are
not clipped to the sRGB gamut when the differences are measured.

The search is a  local search  restarted many times  on the GPU:
one or two colors are replaced at a time by the best ones of their
gray levels,  as long as  the palette improves.  Ties are broken by
the second smallest  difference,  then the third, and so on.  The
assortment lists at most 20 palettes within 90% of the best, each
differing  from every palette  above it by  at least 10 dE2000 in
two colors.

The reports  (click the dE2000 value)  list every pair in every
vision.  The SIM links show how a palette looks in protanopia,
deuteranopia, tritanopia and achromatopsia."""


def _span(hexes):
    return "".join(f'<span style="color:#{h.upper()}">█</span>' for h in hexes)


def _a(href, text):
    return f'<a href="{html.escape(href)}">{text}</a>'


def _levels(out):
    """``{n: [(file, hexes, minimum), ...]}`` for every written size."""
    res = {}
    for n in SIZES:
        d = pathlib.Path(out) / f"cvf{n:02d}"
        files = sorted(d.glob(f"cvf{n:02d}-[0-9][0-9][0-9][0-9].hex"))
        if not files:
            continue
        rows = []
        for f in files:
            pal = pio.read_hex(f)
            labs = bf.vision_labs(pal, ("normal", "protanopia", "deuteranopia", "tritanopia"))
            rows.append((f.stem, [pio.hexstr(c, prefix="") for c in pal], float(bf.palette_key(labs[None])[0, 0])))
        res[n] = rows
    return res


def _summary(levels):
    w = 16
    lines = ["══════╤" + "═" * (w + 2) + "╤════════╤══════════════",
             "Name  │ " + f"{'Visual':<{w}}" + " │ dE2000 │ Download     ",
             "──────┼" + "─" * (w + 2) + "┼────────┼──────────────"]
    for n in SIZES:
        name = f"CVF{n:02d}"
        if n not in levels:
            lines.append(f"{name} │ {'soon':<{w}} │        │              ")
            continue
        _, hexes, m = levels[n][0]
        d = f"cvf{n:02d}/cvf{n:02d}"
        val = f"{m:.2f}"
        png = "PNG-" + "-".join(_a(f"{d}.{s:02d}x.png", f"{s}x") for s in (1, 8, 32))
        lines.append(f"{name} │ {_span(hexes)}{' ' * (w - n)} │ {' ' * (6 - len(val))}{_a(d + '.txt', val)} │ {png}")
    lines.append("══════╧" + "═" * (w + 2) + "╧════════╧══════════════")
    return "\n".join(lines)


def _table(n, rows):
    base = f"CVF{n:02d}"
    nl = max(len(base) + 1 + len(str(len(rows))), 4)
    vis = "Visual" if n >= 6 else "Vis."[:n]
    lines = [f"{f'{base} – {n} Colors':^{WIDTH}}", "",
             "════" + "═" * (nl - 4) + "═╤═" + "═" * n + "═╤════════╤" + "═" * 38,
             "Name" + " " * (nl - 4) + " │ " + f"{vis:<{n}}" + " │ dE2000 │ Download",
             "────" + "─" * (nl - 4) + "─┼─" + "─" * n + "─┼────────┼" + "─" * 38]
    d = f"cvf{n:02d}/"
    for r, (stem, hexes, m) in enumerate(rows, 1):
        name = f"{base}-{r}"
        val = f"{m:.3f}"
        dl = (_a(d + stem + ".hex", "HEX") + " " + _a(d + stem + ".pal", "PAL") + " PNG-"
              + "-".join(_a(f"{d}{stem}.{s:02d}x.png", f"{s}x") for s in (1, 8, 32))
              + " SIM-" + "-".join(_a(f"{d}{v}/{stem}.08x.png", v[0].upper())
                                   for v in ("protanopia", "deuteranopia", "tritanopia"))
              # every palette of a size has the same greys: one achromatopsia image
              + "-" + _a(f"{d}achromatopsia/cvf{n:02d}.08x.png", "A"))
        lines.append(f"{name:<{nl}} │ {_span(hexes)} │ {' ' * (6 - len(val))}{_a(d + stem + '.txt', val)} │ {dl}")
    lines.append("════" + "═" * (nl - 4) + "═╧═" + "═" * n + "═╧════════╧" + "═" * 38)
    return "\n".join(lines)


def _pad(text):
    return "\n".join(f"{line:<{WIDTH}}" if not re.search("<", line) else line for line in text.split("\n"))


def render(out) -> str:
    levels = _levels(out)
    gray = _a("grayscale-palette-coll.html", "GRAYSCALE Palette Collection")
    parts = [
        "[ " + _a("../index.html", "Back to main") + " ]",
        "[ " + _a("../colors.html", "Back to <i>colors</i> page") + " ]",
        "", "",
        f"{'<u>Color Vision Friendly Palette Collection</u>':<{WIDTH + 7}}",
        "", "",
        _summary(levels),
        "",
        f"See {gray} for the  achromatopsia  Delta-E",
        "values.",
        "", "",
        '<a name="about"></a>',
        "<i>About</i>",
        "",
        _pad(ABOUT).replace("{gray_link}", gray),
        "", "",
        '<a name="all-levels"></a>',
        "<i>All Levels</i>",
        "",
    ]
    for n, rows in levels.items():
        if n < 3:
            continue
        parts += [f'<a name="table-cvf{n:02d}"></a>', _table(n, rows), ""]
    parts += ["", '<a name="technical"></a>', "<i>Technical</i>", "", _pad(TECHNICAL), "", ""]
    body = "\n".join(parts)
    return ('<!DOCTYPE html>\n<html>\n<head>\n<meta charset="UTF-8">\n<title>CVF Palette Collection</title>\n'
            f"<style>\n{STYLE}\n</style>\n</head>\n<body>\n<center><nobr><pre>{body}\n</pre></nobr></center>\n"
            "</body>\n</html>\n")


def write(out) -> pathlib.Path:
    path = pathlib.Path(out) / "cvf-palette-coll.html"
    path.write_text(render(out), encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    import sys

    print(write(sys.argv[1] if len(sys.argv) > 1 else "data/cvf"))
