# Exhaustive palette search

Implementation: [cvdpal/bruteforce.py](../cvdpal/bruteforce.py).
Tests: [tests/test_bruteforce.py](../tests/test_bruteforce.py).

## What it does

The tool finds the palettes whose colours are the most distinguishable for a chosen set of colour visions.
It is a general tool: it works on any colours, and it is meant for other projects as well as for the CVF palettes.

Two problems are supported:

1. **Subset**: given one palette, choose N of its colours.
2. **Product**: given N palettes, choose the first colour from the first palette, the second from the second, and so on.

Any subset of the five visions (normal, protanopia, deuteranopia, tritanopia, achromatopsia) can be used.
A vision that is left out plays no part in the search.

## Objective

The quality of a palette is its smallest CIEDE2000 difference over all colour pairs and all chosen visions.
The search maximises the quality.

`ratio` sets which results are returned: every palette whose quality is at least `ratio` times the best one.
`ratio=1` returns the optimum and its ties; `ratio=0.98` returns everything within 2 % of it.
`floor` adds an absolute lower limit.

The results are ranked by a key whose parts are compared in order:

1. the per-vision minima, ascending, so the weakest vision decides first, then the next weakest, and so on;
2. the per-pair minima over the visions, ascending;
3. all pairwise differences, ascending.

The first entry of the key is the quality.
This is the ranking of the old project (`sortall.py`).

## Method

The search is exhaustive, so it cannot get stuck in a local optimum.
It only skips branches that provably cannot reach the threshold.

1. **Compute once.**
   The CIELAB view of every colour is computed once per vision.
   The difference of every pair is computed once and reduced to its minimum over the visions.
   The search itself only reads this table.
2. **Forward checking.**
   The search picks colours one at a time.
   After each pick, every remaining candidate list is filtered to the colours that keep all differences at or above the threshold.
   A branch ends as soon as a list runs empty, or in subset mode, holds fewer colours than are still needed.
3. **Rising threshold.**
   The threshold is `ratio` times the best quality found so far, so it rises during the search and prunes more and more.
4. **Good starting value.**
   Before the search, 64 greedy palettes from random first colours are improved by local search: one colour at a time is replaced by the best colour for its place, as long as the minimum rises.
   On the test problems this finds the optimum in a fraction of a second, so the search prunes hard from the first branch on.
   The local search only sets the threshold; the result still comes from the exhaustive search.
5. **Dynamic order** (product mode).
   The search always continues with the list that has the fewest candidates left.
6. **Parallel processes.**
   The search space is split into about 4000 branches of about equal size, which run on all processor cores in random order.
   In subset mode a branch fixes the first few colours; a choice whose subtree is too large is split one level deeper.
   In product mode a branch fixes one colour of the largest list and a range of the second largest.
   The processes share the difference table through shared memory and the best value through a shared variable.
   The search starts in one process, and the others are started only if it is not over within a second.
   Starting them takes several seconds on Windows, so small searches finish sooner this way.
7. **Exact final ranking.**
   The table is stored in float32 and the search keeps a margin of 1e-4.
   The results are then re-evaluated in float64, and the final threshold and ranking use those values.

### Progress

The command line always reports progress on stderr:

```text
2026-11-21 14:05:31   37.2%  1563/4206 branches  best 10.4290  kept 12  elapsed 0:19:22  left ~0:32:41
```

Every line starts with the local date and time.

- The percentage is the finished share of the search space, by size, not by the number of branches.
- `kept` is the number of palettes at or above the current threshold.
- `left` is the elapsed time divided by the finished share, times the share still to do.
  Because the branches run in random order, the finished share is a fair sample of the whole, so the estimate is unbiased.
  On 8 of the 216 web-safe colours it was within 3 s of the true time all the way through a 52 s run.
- On a terminal the line is refreshed every 2 seconds; when stderr goes to a file, a new line is written every minute.

From Python, `progress=True` prints the same, and a callable receives a `Progress` object (`done`, `total`, `fraction`, `elapsed`, `remaining`, `best`, `kept`) every 2 seconds.

### Long runs

With `checkpoint`, the progress is saved after each minute and at the end, one finished branch at a time.
A run that is stopped resumes from the file, as long as the inputs are the same.

With `deadline` (a `time.time()` value, from Python only), the search stops at that time, also in the middle of a branch, and returns the palettes found so far.
They are valid palettes, but a better one may be in the part not searched; the log says how much of the search was done.
Branches are searched in random order, so the part done is a fair sample.
A branch cut off is not marked as done in the checkpoint, so the next run searches it again.

### Memory

The search never takes the machine down:

- The difference table is computed straight into its final, shared buffer, so it is held only once.
- Before it is allocated, its size is compared with the free physical memory.
  If the table, the working memory of its computation and a 64 MB reserve need more than 70 % of it, the search stops at once with an error that names both sizes.
- The table is computed in chunks of about 500,000 differences, which take about 140 MB of working memory.
- The palettes kept during the search are limited to `max_results` (default 100,000), in each process and in the main process.
  When more qualify, the lowest are dropped and the threshold is raised above them.
  If the final threshold does not clear the dropped ones, the search ends with an error instead of an incomplete answer.

## Usage

### Visions

Visions are given by full name or by one-letter codes, which can be combined into one word:

| Code | Vision |
|---|---|
| `n` | normal |
| `p` | protanopia |
| `d` | deuteranopia |
| `t` | tritanopia |
| `a` | achromatopsia |

For example `pda` means protanopia, deuteranopia and achromatopsia.
The default is all five (`npdta`).

### From Python

```python
from cvdpal import bruteforce

res = bruteforce.search_subset(colors, 6, visions="npd", ratio=0.98, progress=True)
res = bruteforce.search_product([blacks, reds, greens, blues, whites], ratio=0.95)
best = res[0]
best.colors, best.minimum, best.vision_minima
```

### From the command line

```bash
python -m cvdpal.bruteforce s palette.hex 6 -ex a -r 0.98 -o results.txt
```

```bash
python -m cvdpal.bruteforce p a.hex b.hex c.hex -vi nd -pd results/
```

| Short | Long | Meaning |
|---|---|---|
| `s` | `subset` | choose N colours from one palette |
| `p` | `product` | choose one colour from each palette, in order |
| `-vi` | `--visions` | visions to optimise for (default: all) |
| `-ex` | `--exclude` | visions to leave out |
| `-r` | `--ratio` | keep palettes at least this fraction of the best (default 1.0) |
| `-fl` | `--floor` | keep palettes at least this good |
| `-w` | `--workers` | number of processes (default: all CPUs) |
| `-cp` | `--checkpoint` | file to save progress to and resume from |
| `-mr` | `--max-results` | stop with an error above this many results (default 100,000) |
| `-t` | `--top` | output only the best this many palettes, 0 for all (default 10) |
| `-sh` | `--show` | visions to show in the reports and images besides the optimised ones (default: `n`) |
| `-c` | `--clip` | clip CVD simulations to the sRGB gamut |
| `-o` | `--out` | write the result table to this file instead of the screen |
| `-pd` | `--palettes` | also write each result as `DIR/NNNN.pal`, `.hex`, `.png`, a report `.txt`, and `DIR/VISION/NNNN.png` per shown deficiency |

Palettes are read from `.pal`, `.hex` or `.png` files.
Each file is reduced to its distinct colours, in the order they first appear (row by row in a PNG).
So an enlarged PNG palette, such as one from the old website, counts as its few colours, not as its pixels.
The PNG files written here have one pixel per colour.

### Palette files and reports

The search always finds and ranks every palette above the threshold, but only the best `-t` (default 10) are printed and written.
The total is reported on stderr.

With `-pd DIR`, each of them is written as:

- `NNNN.pal`, `NNNN.hex` and `NNNN.png`: the palette;
- `protanopia/NNNN.png`, `deuteranopia/NNNN.png`, `tritanopia/NNNN.png`, `achromatopsia/NNNN.png`: the palette as seen in each shown colour vision deficiency, one subdirectory per vision;
- `NNNN.txt`: a report in the layout of the old project (`sortall.py`).

The shown visions are the optimised ones and those given with `-sh`, in the same format as `-vi` and `-ex`.
The default `-sh n` adds normal vision only; `-sh npdta` shows all five, including the ones left out of the search.

The per-vision PNGs show the simulations clipped to the sRGB gamut and rounded to 8 bits, so they can be displayed.

The report has two tables:

1. The colours `C1`, `C2`, … as seen in each vision, as hex codes.
2. Every colour pair, weakest first, with its CIEDE2000 difference in each vision.
   The column left of `|` is the pair's minimum over the optimised visions; the `lowest` row holds each vision's minimum.

The columns go from the weakest vision to the strongest, the optimised ones first.
The shown visions that were not optimised are in parentheses, and they take no part in the pair minima.
The original colours are in the `* normal *` column.

Markers before a value:

| Marker | Meaning |
|---|---|
| `*` | the pair's minimum over the optimised visions |
| `§` | the vision's minimum over all pairs |
| `#` | both |

`bruteforce.report(colors, visions, rank, show="n")` returns the same text from Python.

## Verification

The tests compare both modes with a full enumeration of all combinations, for several values of `ratio` and several sets of visions, with one and with two processes.
The returned palettes and their order must be identical.

## Performance

Measured on the reference machine (Ryzen 7 4800H, 8 cores, 16 threads):

| Problem | Visions | Time |
|---|---|---|
| Subset: 6 of the 216 web-safe colours | all five | 9.2 s on 1 process, 2.5 s on 16 |
| Subset: 8 of the 216 web-safe colours | all five | 52 s on 16 processes |
| Product: GRAYSCALE06 grey levels, 100 random colours per level | CVD and normal | 6.5 s on 16 processes |
| Product: GRAYSCALE06 grey levels, 200 random colours per level | CVD and normal | 39 s on 16 processes |

The good starting value and the equal-sized branches made these runs 30–40 % faster than the first version.

The cost grows quickly with N and with the number of candidates: doubling the colours per level in the product example made the search 6 times slower.
The search keeps the full difference table in memory: n² × 4 bytes in subset mode, 4 bytes times the sum of the products of the list sizes in product mode.
In product mode the quality is often decided by a single pair of colours, and the other colours can vary without changing it.
Then even `ratio=1` returns many tied palettes: 135,316 in the 200-per-level example above, which needs `-mr` to be raised.

The difference table is computed on the GPU through OpenCL when there is one; see [opencl.md](opencl.md).
The search itself still runs in Python on the processor; a compiled inner loop would be the next speed-up.
