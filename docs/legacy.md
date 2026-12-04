# The old repository

The 2021–2023 work lives in a separate repository ([SzieberthAdam/cvd-palette](https://github.com/SzieberthAdam/cvd-palette), archived; `cvd-palette-old` locally).
It holds about 1.2 GB in 7,720 files, collected without order.
This page records what each part was, and what became of it here.

## Carried over

| Old location | What it was | Here |
|---|---|---|
| `de2000.py` | Lab conversion and dE2000 via `colour-science` | [cvdpal/color.py](../cvdpal/color.py), own implementation, no `colour-science` |
| `pal.py`, `pal2hex.py`, `pal2png.py`, `png2pal.py` | palette file formats | [cvdpal/io.py](../cvdpal/io.py) |
| `clut.py` | third-party Hald CLUT reader (oiao/clut) | [cvdpal/haldclut.py](../cvdpal/haldclut.py), minimal own version |
| `haldclut/identity/` | identity Hald CLUT | generated on demand by `haldclut.identity()` |
| `haldclut/gray/gray.szieberth.png` | grey conversion as a 4096×4096 CLUT | [cvdpal/gray.py](../cvdpal/gray.py), closed form; see [gray-conversion.md](gray-conversion.md) |
| `haldclut/cvd/cvd_machado2010.py`, `*.machado2010.png` | Machado CVD simulation as Hald CLUTs | [cvdpal/cvd.py](../cvdpal/cvd.py), formula; see [cvd-simulation.md](cvd-simulation.md) |
| `grayscale-palette/` | GRAYSCALE palettes 2–16 and generator | [cvdpal/grayscale.py](../cvdpal/grayscale.py), exact; [data/grayscale/](../data/grayscale/) |

## Not carried over

| Old location | What it was | Why not |
|---|---|---|
| `haldclut/gray/gray.*.png` (except `szieberth`) | grey conversions of about 37 programs and libraries | research survey; its conclusion is recorded in [gray-conversion.md](gray-conversion.md) |
| `haldclut/gray/work/` | brute-force CLUT generation and hole fixing | replaced by the closed form |
| `haldclut/cvd/` (except Machado) | CVD simulations of about a dozen other tools | research survey; the project used Machado |
| `deltaedata/` | precomputed dE tables | not needed; tables are cheap to compute when needed |

## Still to be examined

| Old location | What it was |
|---|---|
| `isoluminant/` | all RGB colours of each of the 256 grey levels |
| `isoluminant-depyramid/` | reduced candidate sets ("pyramids") per grey level |
| `cvd-palette-v2/` | the final CVF search: `generate1.py`, `generatemany.py`, `sortall.py`, optimisers |
| `cvf/` | published CVF03–CVF08 palettes and website table generator |
| `palvalue.py` | evaluation of a finished palette |

## Abandoned in the old repository

| Old location | What it was |
|---|---|
| `cvd-palette/`, `cvd-bruteforce/`, `rgbpyramid.py` | first CVF attempts on an RGB lattice pyramid |
| `isoluminant-fun/`, `img2palette/`, `chrome_sim.html`, `testimages/` | side experiments |
| `script/`, `opng.bat` | small utilities |
