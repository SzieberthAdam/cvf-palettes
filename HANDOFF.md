# Handoff

This page is for whoever continues the work, a person or an AI assistant.
It records where the project stands, what was decided and why, and what comes next.
The method itself is documented in [README.md](README.md) and in [docs/](docs/).

Last updated: 2026-12-05.

## Where things stand

The project is `cvf-palettes` (<https://github.com/SzieberthAdam/cvf-palettes>), a clean restart of the 2021–2023 work in [SzieberthAdam/cvd-palette](https://github.com/SzieberthAdam/cvd-palette) (archived), checked out locally in `../cvd-palette-old`.
The local folder of this repository may still be called `cvd-palette`.
The old repository is read-only source material; [docs/legacy.md](docs/legacy.md) maps it onto this one.

Done and committed on `main`:

| Step | Module | Documentation |
|---|---|---|
| Colour model: sRGB, CIELAB, CIEDE2000 | [cvdpal/color.py](cvdpal/color.py) | [docs/color-model.md](docs/color-model.md) |
| Grey conversion, closed form | [cvdpal/gray.py](cvdpal/gray.py) | [docs/gray-conversion.md](docs/gray-conversion.md) |
| GRAYSCALE palettes 2–16, exact | [cvdpal/grayscale.py](cvdpal/grayscale.py) | [docs/grayscale-palettes.md](docs/grayscale-palettes.md) |
| CVD simulation | [cvdpal/cvd.py](cvdpal/cvd.py) | [docs/cvd-simulation.md](docs/cvd-simulation.md) |
| Exhaustive palette search | [cvdpal/bruteforce.py](cvdpal/bruteforce.py) | [docs/bruteforce.md](docs/bruteforce.md) |
| CIEDE2000 on the GPU (OpenCL) | [cvdpal/opencl.py](cvdpal/opencl.py) | [docs/opencl.md](docs/opencl.md) |
| CVF palettes 2–16 | [cvdpal/cvf.py](cvdpal/cvf.py) | [docs/cvf.md](docs/cvf.md) |

Not started:

1. CVF09 and larger.
2. Evaluation tables for other palettes (old `palvalue.py`).

The old isoluminant pyramids are not needed: the CVF search works on the full grey levels on the GPU.

All tests pass: `python -m unittest` (the OpenCL tests are skipped without a GPU).

## Decisions

### CVD simulation

- Protanopia and deuteranopia use Machado, Oliveira and Fernandes (2009), severity 1.0, on linear sRGB.
  The output reproduces the old Hald CLUTs bit for bit.
- Tritanopia uses Brettel, Viénot and Mollon (1997).
  Machado's tritan matrix models a 20 nm S-cone shift, not tritanopia: the paper says so, and the matrix has full rank.
- CVD simulations are not clipped to the sRGB gamut when differences are measured.
  Clipping moves colours by a median of 2–5 dE2000, up to 20, and it is a display step, not part of the vision.
  Clipping is used only for images and hex codes.
- Achromatopsia is the 8-bit grey of the grey conversion.
- Neutral colours keep a* = b* = 0 exactly, because CIEDE2000 amplifies tiny chroma near the grey axis.

The reasoning and the measurements are in [docs/cvd-simulation.md](docs/cvd-simulation.md).

### Exhaustive search

- The objective is max-min: the smallest dE2000 over all pairs and all chosen visions.
- Ties are broken by the ranking of the old `sortall.py`: per-vision minima, then per-pair minima, then all differences, each ascending.
- The search is exact, never heuristic, so it cannot stop in a local optimum.
  The user asked for this explicitly: brute force as far as it goes, even if one level takes days or a week.
- Local search only provides the starting threshold, which makes pruning strong from the first branch.
- The branches are about 4000 pieces of equal combinatorial size, run in random order.
  The random order makes the finished share a fair sample, so the time estimate is honest.
  Branches in natural order were extremely uneven: the first one took 35–40 % of the time.
- The search starts in one process and starts the worker pool only after one second.
  Starting 16 processes on Windows costs about 7 seconds.
- Memory is guarded up front and during the search.
  An earlier version took the machine down with a `MemoryError`; see the Memory section of [docs/bruteforce.md](docs/bruteforce.md).
- Palette files are read as their distinct colours.
  An enlarged PNG was once read pixel by pixel, which turned a 2880-combination problem into a 5½-hour estimate.

### Command line

The options were chosen by the user:

- one-letter vision codes `n p d t a`, combinable (`-vi pda`);
- short aliases `s`, `p`, `-vi`, `-ex`, `-r`, `-fl`, `-w`, `-cp`, `-mr`, `-c`, `-o`, `-pd`, `-t`, `-sh`;
- `-t` (default 10) limits the output, not the search;
- `-sh` (default `n`) adds visions to the reports and images only;
- `-pd DIR` writes `NNNN.pal/.hex/.png`, a report `NNNN.txt` in the layout of the old `cvf/cvf07/cvf07-0001.txt`, and `DIR/VISION/NNNN.png` per shown deficiency.

## The CVF palettes

Built as agreed with the user; see [docs/cvf.md](docs/cvf.md) for the method and the results.

- Pure black and pure white are mandatory (the user's decision).
- Optimised for normal vision, protanopia, deuteranopia and tritanopia, equally; achromatopsia is fixed by the grey levels.
- The user wants the GPU fully loaded, and checks it with Process Explorer.
  The search therefore runs 6 worker processes, each feeding the GPU with batches of 256 palettes.
- The output is the files of `data/cvf/cvfNN/`, with no subfolders: no simulated images per vision (the user's decision of 2026-12-05).
  The collection page (`cvf-palette-coll.html`) was dropped on 2026-12-05 (the user's decision).
- A size shows at most 12 palettes, named CVFNN.01 to CVFNN.12 (the user's decision of 2026-12-05; before, CVFNN-0001).
  All within 90 % of the best if there are no more than 12, otherwise the winner and the 11 most different ones (docs/cvf.md, Assortment).
- Every PNG is written at 1× only and recompressed by OptiPNG `-o7 -zm1-9 -strip all` (`C:/bin/optipng.exe`); no enlarged copies (the user's decision of 2026-12-05).
- The main process takes the workers' batches between any two of its own steps, and a step of the fine check stops after 60 s.
  Before this (2026-11-23), CVF10 and CVF11 runs spent their whole time on the first batch, and the best palettes of every size may have missed the pair moves or the fine check.
  The optima files now mark `polished` and `refined`; a new run of a size gives the unmarked best 20 both, once.
- `-bf` is the exhaustive search of a size (docs/cvf.md, Exhaustive search); it marks its palettes `bruteforce` and keeps its progress in `cvfNN.bruteforce.json`.
  CVF04 (35.449383) and CVF05 (31.108307) are proven, down to their weakest palette shown; CVF03 is exact anyway.

The original plan:

1. **Grey first.**
   Grayscale vision is always the bottleneck, so the grey levels of a CVF palette are the GRAYSCALE palette of the same size.
   Each grey level still leaves 80,000–120,000 colours (median 82,688, maximum 123,736).
2. **Then the colour vision deficiencies.**
   Within the grey levels, optimise for protanopia, deuteranopia and tritanopia.
   Deficient viewers still see colour differences, which make up for a worse luminance optimum, and they see fewer distinct colours than normal viewers.
3. **Normal vision last.**
   It is hardly possible for normal vision to end up worse than the deficient ones.
4. **Reduce the candidates exactly.**
   Joint uniqueness of the simulated views barely reduces the colour count, so the reduction has to come from dominance or the old pyramids.
   Product mode needs the full difference table in memory: lists of thousands of colours per level are the practical limit on 8 GB.

In product mode the quality is often decided by a single pair, so many palettes tie even at `ratio=1` (135,316 in one test).
A search-time "best K by the full ranking key" option would help here.

## Environment

- Windows 10, Ryzen 7 4800H (8 cores, 16 threads), 8 GB RAM, GTX 1660 Ti (6 GB).
  Free memory is often only 2–3 GB.
- Python 3.15 is the only Python installed (`py -0`).
  Numba and CuPy do not support it yet, and there is no C compiler (MSYS2 was offered, but set aside for now).
- The GPU is used through OpenCL from the driver, called with `ctypes`: [docs/opencl.md](docs/opencl.md).
  It runs CIEDE2000 at 5.5–6 billion vision-pairs per second, about 1000 times NumPy on one core.
- Dependencies: NumPy and Pillow only.
  `pytest` is not installed; the tests use `unittest`.
- Importing NumPy takes about 2 seconds, mostly opening files, probably the virus scanner.
- Text files are written with LF line endings (`newline="\n"`); Python's text mode would write CRLF on Windows.

## Working with the user

- The user is Ádám, deuteranope, author of the CVF palettes; refer to the user as they/them.
- Answer in Hungarian; the repository is in English.
- Markdown follows the protocol in the user's global instructions: blank lines around headings and lists, paragraphs separated by one blank line, each sentence on a line of its own.
- Commit only when asked.
  Commit messages end with a `Co-Authored-By` line for the assistant.
