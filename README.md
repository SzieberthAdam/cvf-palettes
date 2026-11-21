# cvd-palette

> “Considering the enormous variations in color vision deficiencies, it is difficult to come up with a color scheme that accommodates all types of deficiencies.”
> — Thomas G. Wolfmaier

This project makes palettes of a fixed number of colours whose colours stay as different from each other as possible for every kind of colour vision.

The kinds of colour vision considered are normal vision, deuteranopia, protanopia, tritanopia and grayscale vision (achromatopsia).
Colour difference is measured with CIEDE2000 (dE2000).

Published results: <https://adam.szieberth.hu/colors.html>.

This repository is a clean restart of the 2021–2023 work.
Only material that the method needs is carried over, and every step is re-derived, verified and documented.
See [docs/legacy.md](docs/legacy.md) for how the old repository maps onto this one.
The state of the work and the next steps are in [HANDOFF.md](HANDOFF.md).

## Pipeline

1. **Colour model**: sRGB, CIELAB and CIEDE2000.
   See [docs/color-model.md](docs/color-model.md).
2. **Grey conversion**: the grey level of any colour, used for grayscale vision.
   See [docs/gray-conversion.md](docs/gray-conversion.md).
3. **GRAYSCALE palettes**: the best N grey levels, the first-order optimisation of every CVF palette.
   See [docs/grayscale-palettes.md](docs/grayscale-palettes.md).
4. **Colour vision deficiency simulation**: Machado, Oliveira and Fernandes (2009) for protanopia and deuteranopia, Brettel, Viénot and Mollon (1997) for tritanopia.
   See [docs/cvd-simulation.md](docs/cvd-simulation.md).
5. **CVF palettes**: the GRAYSCALE grey levels, each coloured for every colour vision by a local search on the GPU.
   See [docs/cvf.md](docs/cvf.md) and the collection page [data/cvf/cvf-palette-coll.html](data/cvf/cvf-palette-coll.html).

## Status

| Step | State |
|---|---|
| Colour model | Done, tested against the Sharma et al. reference data |
| Grey conversion | Done, closed form; replaces the 4096×4096 grey Hald CLUT |
| GRAYSCALE palettes 2–16 | Done, exact; output identical to the 2021 release |
| CVD simulation | Done; Machado matches the old CLUTs bit for bit; Brettel for tritanopia, no clipping |
| Exhaustive palette search | Done, general tool: subset and per-list modes, any set of visions |
| CIEDE2000 on the GPU | Done, OpenCL through ctypes, about 1000 times NumPy on one core |
| CVF palettes 2–9 | Done, local search on the GPU; collection page like the website's |

## Layout

```text
cvdpal/            Python package
  color.py         sRGB <-> linear RGB <-> XYZ <-> CIELAB, CIEDE2000
  gray.py          closed-form colour to grey conversion
  grayscale.py     exact GRAYSCALE palette generator (CLI)
  cvd.py           CVD simulation (Machado, Brettel), vision types
  bruteforce.py    exhaustive max-min palette search (CLI)
  opencl.py        CIEDE2000 on the GPU through OpenCL (ctypes)
  cvf.py           CVF palette search (CLI)
  cvfpage.py       CVF Palette Collection page
  io.py            JASC-PAL, HEX and PNG palette files
  haldclut.py      Hald CLUT export/import for external tools
data/grayscale/    GRAYSCALE palettes 2–16 (generated)
data/cvf/          CVF palettes 2–9 and their collection page (generated)
docs/              method documentation
tests/             unit tests
```

## Usage

The only dependencies are NumPy and Pillow.

```bash
python -m unittest
```

```bash
python -m cvdpal.grayscale 2-16 --out data/grayscale
```

```bash
python -m cvdpal.gray gray.png
```

```bash
python -m cvdpal.cvd clut
```

The last two commands export the grey conversion and the CVD simulations as Hald CLUT images, for use with ImageMagick (`magick in.png gray.png -hald-clut out.png`), G'MIC or GIMP.

```bash
python -m cvdpal.cvf 2-9 --minutes 30
```

## Exhaustive palette search

The search tool is useful on its own, for any palette and any set of visions.
See [docs/bruteforce.md](docs/bruteforce.md).

```bash
python -m cvdpal.bruteforce s palette.hex 6 -ex a -r 0.98
```

```bash
python -m cvdpal.bruteforce p black.hex reds.hex greens.hex blues.hex white.hex -vi npd -r 0.95
```

## Performance

The project is designed to make the best use of a personal computer, the GPU included.
CIEDE2000 runs on the GPU through OpenCL, which the graphics driver provides, so nothing has to be installed; see [docs/opencl.md](docs/opencl.md).
The principles are collected in [docs/performance.md](docs/performance.md).
