# cvf-palettes

> “Considering the enormous variations in color vision deficiencies, it is difficult to come up with a color scheme that accommodates all types of deficiencies.”
> — Thomas G. Wolfmaier, 1999 [1]

CVF (colour vision friendly) palettes: 2 to 16 colours, from black to white, that stay as different from each other as possible for every kind of colour vision at once.

The kinds of colour vision are weighted in two orders.
First grayscale vision (achromatopsia): the grey levels of the colours are the best possible N greys (the GRAYSCALE palettes).
Then, within each grey level, the colours are chosen so that the smallest difference over all pairs is as large as possible in normal vision, deuteranopia, protanopia and tritanopia, equally.
Earlier colour-blind-friendly palettes mostly cared only for deuteranopia and protanopia.

Colour difference is measured with CIEDE2000 (dE2000) [2–4], between colours of 8-bit sRGB [5].

The palettes are in [data/cvf/](data/cvf/) (`.hex`, JASC `.pal`, `.png` and a report per palette) and the grey levels in [data/grayscale/](data/grayscale/).
The search runs on the GPU through OpenCL; CVF03 to CVF05 are proven optimal by an exhaustive search.

Published results: <https://adam.szieberth.hu/colors.html>.

This repository is a clean restart of the 2021–2023 work in [SzieberthAdam/cvd-palette](https://github.com/SzieberthAdam/cvd-palette) (archived).
Only material that the method needs is carried over, and every step is re-derived, verified and documented.
See [docs/legacy.md](docs/legacy.md) for how the old repository maps onto this one.
The state of the work and the next steps are in [HANDOFF.md](HANDOFF.md).
For the method without formulas, read [docs/plain-words.md](docs/plain-words.md).

## Pipeline

1. **Colour model**: sRGB, CIELAB and CIEDE2000.
   See [docs/color-model.md](docs/color-model.md).
2. **Grey conversion**: the grey level of any colour, used for grayscale vision.
   See [docs/gray-conversion.md](docs/gray-conversion.md).
3. **GRAYSCALE palettes**: the best N grey levels, the first-order optimisation of every CVF palette.
   See [docs/grayscale-palettes.md](docs/grayscale-palettes.md).
4. **Colour vision deficiency simulation**: Machado, Oliveira and Fernandes (2009) [6] for protanopia and deuteranopia, Brettel, Viénot and Mollon (1997) [7] for tritanopia.
   See [docs/cvd-simulation.md](docs/cvd-simulation.md).
5. **CVF palettes**: the GRAYSCALE grey levels, each coloured for every colour vision by a local search on the GPU.
   See [docs/cvf.md](docs/cvf.md); the palettes are in [data/cvf/](data/cvf/), named CVFNN.01 to CVFNN.12.

## Status

| Step | State |
|---|---|
| Colour model | Done, tested against the Sharma et al. reference data |
| Grey conversion | Done, closed form; replaces the 4096×4096 grey Hald CLUT |
| GRAYSCALE palettes 2–16 | Done, exact; output identical to the 2021 release |
| CVD simulation | Done; Machado matches the old CLUTs bit for bit; Brettel for tritanopia, no clipping |
| Exhaustive palette search | Done, general tool: subset and per-list modes, any set of visions |
| CIEDE2000 on the GPU | Done, OpenCL through ctypes, about 1000 times NumPy on one core |
| CVF palettes 2–16 | Done, local search on the GPU; at most 12 palettes a size, the most different ones |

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
  io.py            JASC-PAL, HEX and PNG palette files
  haldclut.py      Hald CLUT export/import for external tools
data/grayscale/    GRAYSCALE palettes 2–16 (generated)
data/cvf/          CVF palettes 2–16 and their optima (generated)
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

## CVF search

One command both starts and continues the search of a size, for example CVF11 for an hour:

```bash
python -m cvdpal.cvf 11 --minutes 60
```

On Windows, [do.bat](do.bat) does the same from any folder: `do.bat search 11 60` (or the old form, `do.bat 11 60`).
It passes further options on, for example `do.bat search 4-11 30 -w 4`; `do.bat` alone prints its help.

Every optimum found is saved in `data/cvf/cvf11.optima.npz` (binary), so the same command run again continues where the last run stopped.
The optima files are the local working state of the search and are not in git.
Every log line also goes to `work/logs/`, one file a day.
Several shorter runs add up much like one long run; each start costs about a minute before the first results.
The run starts from the best saved palettes, and those that have not yet had the pair moves or the fine check get them first.

The search writes `data/cvf/cvf11/` by itself whenever its best value rises.
Ctrl+C stops it safely: the optima are saved and the files written.

Several sizes run one after the other, each for the given time:

```bash
python -m cvdpal.cvf 4-11 --minutes 30
```

The exhaustive search checks every palette of a size and proves the best one; it continues where it stopped, and `--minutes 0` sets no time limit:

```bash
python -m cvdpal.cvf 4-5 -bf --minutes 0
```

It starts from the best saved palette, so it needs a local search first.
By default it checks down to 90 % of the best; `-fl` gives the threshold in dE2000 instead: `python -m cvdpal.cvf 5 -bf --minutes 0 -fl 27.416076`.
On a terminal it shows the share done and the time left.
With `do.bat`, for one size: `do.bat prove 5` runs until it is done, `do.bat prove 6 120` for two hours, and the same command again continues it.

### A working time for the whole collection

To work for a set time and let the time go where it helps most:

```bash
python -m cvdpal.plan auto 5h
```

`do.bat auto 5h` does the same, and `do.bat auto 07:00` works until seven in the morning.
It runs the local search of every size that has nothing better than a local search (CVF07–CVF16 today) in slices of 20 minutes.
Each slice goes to the size that needs it most: the larger the size, the more time it gets, and a size whose best value has just risen gets more, one that stays put a little less.
Ctrl+C stops it, and nothing found is lost.
How it shares the time is in [docs/cvf.md](docs/cvf.md#working-time).

`python -m cvdpal.plan status` (`do.bat status`) shows every size: exact, proven, the share of a proof under way or local search only, the best value, the local searches run and the number of all palettes of the size.

### Writing the files

To rewrite the files from the saved optima without searching, for example after changing the assortment options (`-r`, `-l`, `-al`):

```bash
python -m cvdpal.cvf 2-16 -ws
```

The search runs 6 worker processes that feed the GPU (`-w`), fewer if the free memory is short.
Run one search at a time: two at once can run the machine out of memory.
All options are in [docs/cvf.md](docs/cvf.md#output).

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

## References

The documents in [docs/](docs/) cite these where they use them; [8] is the farthest-point clustering of the assortment ([docs/cvf.md](docs/cvf.md#assortment)).

1. Wolfmaier, T. G. (1999). Designing for the color-challenged: A challenge.
   *internetworking*, 2(1). Internet Technical Group.
2. CIE (2001). *Improvement to industrial colour-difference evaluation* (CIE 142-2001).
   Vienna: Commission Internationale de l’Éclairage.
3. Luo, M. R., Cui, G., & Rigg, B. (2001). The development of the CIE 2000 colour-difference formula: CIEDE2000.
   *Color Research & Application*, 26(5), 340–350.
   <https://doi.org/10.1002/col.1049>
4. Sharma, G., Wu, W., & Dalal, E. N. (2005). The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical observations.
   *Color Research & Application*, 30(1), 21–30.
   <https://doi.org/10.1002/col.20070>
5. IEC 61966-2-1:1999. *Multimedia systems and equipment – Colour measurement and management – Part 2-1: Colour management – Default RGB colour space – sRGB*.
   Geneva: International Electrotechnical Commission.
6. Machado, G. M., Oliveira, M. M., & Fernandes, L. A. F. (2009). A physiologically-based model for simulation of color vision deficiency.
   *IEEE Transactions on Visualization and Computer Graphics*, 15(6), 1291–1298.
   <https://doi.org/10.1109/TVCG.2009.113>
7. Brettel, H., Viénot, F., & Mollon, J. D. (1997). Computerized simulation of color appearance for dichromats.
   *Journal of the Optical Society of America A*, 14(10), 2647–2655.
   <https://doi.org/10.1364/JOSAA.14.002647>
8. Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance.
   *Theoretical Computer Science*, 38, 293–306.
   <https://doi.org/10.1016/0304-3975(85)90224-5>

## Licence

The code is under the [MIT licence](LICENSE).

The palettes in `data/` are in the public domain under [CC0 1.0](data/LICENSE): use them for anything, with no permission and no credit needed.
A mention of the project is welcome all the same.
