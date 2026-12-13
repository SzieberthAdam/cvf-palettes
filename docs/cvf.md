# CVF palettes

Implementation: [cvdpal/cvf.py](../cvdpal/cvf.py).
Tests: [tests/test_cvf.py](../tests/test_cvf.py).
Results: [data/cvf/](../data/cvf/).

## What a CVF palette is

A CVF (colour vision friendly) palette of N colours is optimised in two orders:

1. **Grayscale vision.**
   The grey levels of the colours are those of the GRAYSCALE palette of N levels ([grayscale-palettes.md](grayscale-palettes.md)).
   So achromatopsia sees the best possible palette of N greys, and its differences are fixed before the colours are chosen.
2. **Every other vision.**
   Within its grey level, each colour is chosen so that the smallest CIEDE2000 difference over all pairs in normal vision, protanopia, deuteranopia and tritanopia is as large as possible.
   The four visions are weighted equally.

The first colour is pure black (000000) and the last is pure white (FFFFFF).
Grey levels 0 and 255 contain a few other colours too (13 and 15), but those are not allowed.

Ties are broken by the ranking key of the exhaustive search ([bruteforce.md](bruteforce.md)): the per-vision minima, then the per-pair minima, then all differences, each ascending.

## Search

One grey level holds 30,000–120,000 colours, so even N = 5 has 6·10¹⁴ combinations, and an exhaustive search is out of reach from N = 5.
N = 3 has a single free level, and all of its colours are evaluated.

From N = 4 the search is a local search on the GPU, restarted many times: half of the starts are random palettes, half are perturbations of the 20 best optima found (one or two colours replaced at random).

- **Single move.**
  For each free level, every colour of the level is compared with the other chosen colours, and the best few by their smallest difference are ranked by the full key.
  The best that raises the palette's key replaces the level's colour.
  256 palettes descend together: one GPU call (`opencl.group_best`) finds the best colours of a level for all of them.
- **Pair move.**
  When no single move helps a palette within 97 % of the best quality, two levels are changed at once, exactly.
  For level k, each candidate's limit is its smallest difference to the colours that stay; the same for level l.
  `opencl.row_best` finds, for every candidate of k, the candidate of l that maximises `min(D(i, j), limit_l(j))`.
  Candidates whose own limit is below the current quality are skipped first, which makes it fast.
  The pair moves find what single moves cannot: from a random start, single moves reached 27.4 and 26.6 on CVF05, the pair moves then 31.1.
- **Variants.**
  For each polished local optimum, the best colours of each level that differ by at least 10 dE2000 (normal vision) from the chosen one and from each other give one-colour variants, if their quality is at least 85 % of the best.
  For each ordered pair of levels, every colour of the first level that can reach 85 % gets its best partner in the second (`row_best`), and the best of these, 10 dE2000 apart in the first colour, give two-colour variants.
  The variants feed the assortment.

- **Fine check.**
  The 20 best optima get an exhaustive check of their neighbourhood, in which all colours move at once.
  The colours of one level all have the same grey, so they are clustered by their dE2000 in normal vision.
  Farthest-point clustering picks the representatives: the palette's own colour first, then each next one the colour farthest from those already picked.
  For each step, the colours of every level within a distance of the palette's colour are clustered to a radius, and every combination of the representatives of all levels is evaluated (`bruteforce.search_product`, with the palette's quality as the floor):

  | Within | Cluster radius | Most representatives per level |
  |---|---|---|
  | 2 | every colour | 400 |
  | 5 | 0.5 | 400 |
  | 10 | 1 | 400 |
  | 15 | 1 | 600 |
  | 20 | 2 | 400 |
  | 30 | 3 | 400 |

  If a combination is better, it gets single and pair moves, and the check starts again from the first step.
  A combination counts as better if its quality is higher by more than 2·10⁻⁴; the exhaustive search keeps a margin of 10⁻⁴, and without this the ties at the same quality would flood it.
  A better tie-breaker at the same quality is left to the single and pair moves.
  Although 10¹⁴–10¹⁷ combinations are covered, one weak pair excludes most of them early, and on CVF09 a step takes 2–14 s.
  With more levels the pruning is not enough: on CVF11 one step ran for many minutes without an end in sight, on a single processor core, and blocked the whole search.
  So a step stops after 60 s (`FINE_SECONDS`) and keeps what it found; the branches of the exhaustive search run in random order, so the part done is a fair sample of the combinations.
  The log says when a step is cut off.
  `-nr` turns the check off; the search without it is tagged `local-search-v1` in git.

Every local optimum and variant is saved in `data/cvf/cvfNN.optima.npz`, so a later run continues where the last one stopped.
The file is binary (NumPy `.npz`): the colours of every palette as bytes, its quality, its marks (pair moves, fine check, exhaustive search) as bits, and the counts as a short JSON string.
It is a quarter to a fifth of the JSON used before 2026-12-13 (113 MB of optima became 25.6 MB); an old `cvfNN.optima.json` is still read when there is no `.npz`, and the next save writes the `.npz`.
The optima files and the progress files of the exhaustive search (`cvfNN.bruteforce.json`) are kept locally, not in git (`.gitignore`): they are the working state of the search, and the palettes published from them are in `data/cvf/cvfNN/`.
The optima file also sums the work done on the size over every run: local searches, pair-move descents, fine checks and minutes of local search.
A saved palette that has had pair moves is marked `"polished": true`, one that has had the whole fine check `"refined": true`.
The file also sums up the work of every run: `runs` (local searches, one per start), `polished` (pair-move descents) and `fine_checks`.
They are counted from 2026-12-05 on; the files of earlier runs have none, and the first run after that starts them from zero.
A run starts from the 20 best saved palettes: those not marked get pair moves and the fine check first.
Files from before these marks get them all again once, which matters because the first versions often ran out of time before the best palette had pair moves.

The search is not exhaustive: it cannot prove that a better palette does not exist.
On CVF05 every random start ended at the same optimum, 31.108.

### The GPU

The colours of each level are uploaded to the GPU once (`opencl.Resident`) and stay there.

A single move of one palette is small work: 100,000 colours against 4–6 others in 4 visions take 0.3 ms on the GPU.
Done one palette at a time, the Python around each call took far longer, and the GPU was busy 1–2 % of the time.
The first version also uploaded the colours for every call and sent the smallest tables to NumPy: 20 s per local search.

So the palettes descend in batches of 256.
For one level, `opencl.group_best` compares every colour of the level with the colours of all 256 palettes, and reduces on the GPU to the best colour of every block of 64 colours per palette.
Only the four best blocks per palette come back.
That is 600 million vision-pairs per call, at about 3·10⁹ per second.

| Version | Local searches from random CVF06 palettes |
|---|---|
| one at a time, colours uploaded every call, small tables on NumPy | about 20 s each |
| one at a time, colours resident on the GPU | about 1 s each |
| 256 at a time with `group_best` | 256 in 5.7 s, 0.02 s each |

Between two GPU calls a process still ranks the candidates on the processor, and the GPU waits meanwhile.
So several worker processes descend batches at the same time, each with its own GPU context, while the main process polishes the good optima with pair moves.
The main process takes the finished batches between any two steps of its own (one polished palette, one step of the fine check), and queues new ones, six per worker.
Its own work goes in this order: the fine check of the best palette as soon as it has had pair moves, then the pair moves of the waiting palettes, best first, then the fine check of the other elite palettes.
The first version polished every good palette of a batch and ran the fine check before it took the next batch: on CVF11 the whole hour went on the first batch, the log said "256 runs" all along, and the workers stood idle with their queues full.
On CVF11 the new order did 6144 local searches, 35 pair-move descents and the fine check of the best palette in 10 minutes with 3 workers.
Measured on CVF06 in 75 s runs (GPU load by `nvidia-smi`):

| Worker processes | GPU load | Local searches |
|---|---|---|
| 1 | 62 % | 4,864 |
| 3 | 82 % | 4,608 |
| 6 | 92 % | 6,400 |

With 6 workers the GPU is the bottleneck, so 6 is the default (`-w`).

### Memory

Each process holds the CIELAB of every colour of the palette's grey levels.
On CVF09 (565,000 colours) a worker took 255 MB and the main process 300–370 MB, so 6 workers need about 2 GB.
Two searches at once took the reference machine (8 GB, 2.3 GB free) out of memory, and one of them stopped with a `MemoryError`.

So before the workers start, the free memory is read, and only as many workers start as fit in 70 % of it, with one process's share left for the main process.
The estimate is 150 MB plus 200 bytes per colour, and the log says when fewer workers start than asked for.

### Time limit and progress

The search stops at the time limit (`-m`), also in the middle of a step of the fine check, and the batches still queued for the workers are dropped.
A pair-move descent is not interrupted; on CVF11 that made the run end up to 40 s late.
A fine check cut off by the time limit is not marked as done.
A line is logged every minute, also while the main process polishes, and every line starts with the local date and time.
Every line also goes to `work/logs/YYYY-MM-DD.log`.
The program turns off the QuickEdit mode of the Windows console while it runs, and restores it at exit.
With QuickEdit on, a click into the console window starts a selection, and the program stops at its next line of output until a key is pressed: on 2026-12-12 a CVF16 slice of 20 minutes stood still that way from 15:46 to 23:35, while its workers finished their queue and waited.
It gives the local searches (runs), the pair-move descents (polished) and the fine checks started so far.
The best value in the log is the best palette saved, variants included.
A new best is logged with the moves that found it: `single moves` from a worker's batch, `polished` from the pair moves or the fine check of the main process.

Process Explorer and the Task Manager show the same load as GPU engine utilisation; the Task Manager's default graph shows the 3D engine, and the OpenCL work appears under Compute.

## Exhaustive search

`-bf` checks every palette of a size instead of the local search, and so proves the best quality.
It needs the saved optima of a local search, whose best gives the starting threshold.

The two largest levels are solved together on the GPU: `opencl.row_best` finds, for every colour of one, its best partner in the other.
The other levels are enumerated, the smallest first.
Each colour chosen removes from the remaining levels the colours closer to it than the threshold, 90 % of the best quality (`-r`), and black and white do the same at the start.
A palette of quality q survives every step below q, so nothing better than the threshold is missed.
The threshold rises with the best palette found.
`-fl` sets a fixed threshold instead, in dE2000.
The default, 90 %, already covers every candidate of the assortment; a lower `-fl` matters only when fewer than 4 palettes reach 90 %.

From every combination of the enumerated colours the best palette is kept, if it reaches the threshold; with two free levels (CVF04) the best palette of every colour of the larger level.
Within one combination the rows are taken from the largest limit down, and the search stops when no row left can beat the best one found.
Every palette found is added to the optima and marked `"bruteforce": true`; ties at the same quality are broken by `row_best`, not by the full key.

The colours of the first enumerated level (the larger level for CVF04) are split into tasks of 16, run by the worker processes in random order.
Each task covers the same number of palettes, so the share done is a fair sample and the estimate of the time left is honest.
On a terminal the progress line is refreshed every 2 s; a log line is written every minute.
The tasks done are saved every minute and at the end in `data/cvf/cvfNN.bruteforce.json`, with `"complete": true` once all are done.
The file also records the threshold; a run with another threshold starts the tasks again.
The time limit (`-m`, 0 for none) and Ctrl+C stop the search; the same command continues it.

| Size | Palettes | Time | Result |
|---|---|---|---|
| CVF03 | 116,137 | seconds | exact anyway, every palette evaluated |
| CVF04 | 8.5·10⁹ | 69 s down to 29.786009 | 35.449383 is the optimum; the assortment stays the same |
| CVF05 | 6.1·10¹⁴ | 46 minutes down to 27.416076 | 31.108307 is the optimum; two new palettes of 27.594876 enter the assortment |

Both were run on 2026-11-23 with 6 workers, down to the weakest palette shown (`-fl`).

The search grows with every level: each enumerated level multiplies the leaves by the colours that survive the pruning.

## Working time

`python -m cvdpal.plan auto TIME [SIZES]` (`do.bat auto`) runs the local search for a set time, `5h`, `90m` or `1h30m`, or until a time of day, `07:00`.
Without sizes it takes every size whose best palette comes from local search only: not the exact ones (CVF02, CVF03), not the proven ones and not one whose exhaustive search is under way.

The time is cut into slices of 20 minutes (`-s`), and each slice goes to one size.
Every size has a weight, at first the number of digits of its palette count (`log10`): about 24 for CVF07 and 67 for CVF16, so the large sizes, whose space is the least explored, get the most time.
The next slice goes to the size whose time so far is smallest beside its weight; of equal ones, the larger size.
A slice that raises the best palette of its size makes the weight of that size half as large again; a slice that does not lowers it by a tenth, but never below a quarter of where it started.
So the time follows the sizes that still improve, while none of them is left out for long.
The time so far is the minutes of local search saved with the optima of each size, summed over every run, so a new run continues the spread of the last ones; the weights themselves live only as long as the run.

Each slice is an ordinary run of the local search, so it saves its optima and writes the files of its size whenever the best rises.
A slice costs about a minute of start-up before its first results, so slices much shorter than 20 minutes waste time.
Ctrl+C stops the slice running and the whole plan; at the end the plan logs the minutes and the best value before and after, for every size it worked on.

`python -m cvdpal.plan status [SIZES]` lists every size: how it was searched, its best value, the local searches and pair-move descents counted so far, the optima saved and the number of all palettes of the size.

## Assortment

For each N the published assortment is:

1. the candidates are the palettes that reach at least 90 % of the best quality (`-r`);
2. if there are fewer than 4, the next best ones fill up to 4 (`-al`); they come from the saved optima, which are kept from about 85 % of the best;
3. if there are no more than 12 (`-l`), all of them are shown;
4. otherwise the candidates are clustered by farthest-point (k-center) clustering [1]: the best palette comes first, with every palette whose whole key equals it, then each next one is the candidate farthest from all palettes chosen so far, until 12; of equally far ones the better.

The distance of two palettes is the mean dE2000 of their colours in normal vision.
Every palette of a size has the same grey levels, so the colours of a level correspond.
The 12 chosen are the centres of 12 clusters; the radius of this clustering is at most twice the smallest possible.

The palettes are shown best first and named CVFNN.01 to CVFNN.12 (files `cvfNN.01.hex` and so on).

On 2026-12-05 every size from CVF04 to CVF16 had hundreds or thousands of candidates (639 for CVF10, 45,403 for CVF05), so each shows 12.
Many of them tie with the best on the smallest difference alone (20 for CVF09, 2,803 for CVF06), but only one on the whole key, so the winner is a single palette.

Until 2026-12-05 the rule was different: the next best palettes within 90 % that differ from every palette above them by at least 10 dE2000 in two colours, at most 20, named CVFNN-0001 and so on.

## Output

```bash
python -m cvdpal.cvf 2-8 --minutes 30
```

| Short | Long | Meaning |
|---|---|---|
| `-o` | `--out` | output directory (default `data/cvf`) |
| `-m` | `--minutes` | search time per size (default 5) |
| `-r` | `--ratio` | assortment: least fraction of the best (default 0.9) |
| `-l` | `--limit` | assortment: most palettes per size (default 12) |
| `-al` | `--at-least` | assortment: fewest palettes per size, below the ratio if need be (default 4) |
| `-w` | `--workers` | processes that feed the GPU, 0 for none (default 6) |
| `-ws` | `--write-only` | write the saved optima without searching |
| `-nr` | `--no-refine` | no fine check of the best optima |
| `-bf` | `--bruteforce` | exhaustive search instead of the local search |
| `-fl` | `--floor` | exhaustive search: fixed threshold in dE2000 (default: the ratio of the best) |

For each size, `data/cvf/cvfNN/` holds files only, no subfolders:

- `cvfNN.01.hex`, `.pal`, `.png`: each palette, CVFNN.01 to CVFNN.12;
- `cvfNN.01.txt`: its report ([bruteforce.md](bruteforce.md#palette-files-and-reports)), with the colours as seen in each vision, achromatopsia in parentheses;
- `cvfNN.txt`, `cvfNN.png`: all palettes of the size.

The old folders also held the palettes as seen in each vision (`protanopia/`, `deuteranopia/`, `tritanopia/`, `achromatopsia/`); these images are no longer written, and writing a size removes them.

Every PNG has one pixel per colour, one palette per row; enlarged copies (the old `.08x.png`, `.32x.png`) are no longer written.
Each is recompressed by OptiPNG at its strongest setting (`-o7 -zm1-9 -strip all`), found on the PATH or in `C:/bin`; without it a warning is printed and the files stay as Pillow wrote them.

A search writes its size whenever its best quality has risen: at most once a minute during the search, and at the end.
A search that found nothing better leaves them as they are, unless the folder is missing.
Ctrl+C stops a search as the time limit does, so the optima are saved and the files written.
`-ws` writes the saved optima without searching, for example after a change of the assortment options.

## Results

Run on 2026-11-21 with `python -m cvdpal.cvf 2-5 -m 3`, `python -m cvdpal.cvf 6-7 -m 20`, `python -m cvdpal.cvf 8 -m 30` and `python -m cvdpal.cvf 9 -m 60` (CVF09 run by hand, local searches not recorded), the GPU at 100 %:

| Size | Best | Old website | Local searches | Palettes in the assortment |
|---|---|---|---|---|
| CVF02 | 100.000 | 100.00 | | 1 |
| CVF03 | 43.176 | 43.33 | exact, all 116,137 | 11 |
| CVF04 | 35.449 | 35.64 | 101,888 | 4 |
| CVF05 | 31.108 | 30.74 | 36,608 | 4 |
| CVF06 | 28.442 | 27.23 | 77,824 | 7 |
| CVF07 | 26.078 | 24.56 | 43,264 | 20 |
| CVF08 | 24.392 | 23.13 | 45,568 | 20 |
| CVF09 | 22.240 | | | 20 |

The old values were measured with the old models, so the two columns are not directly comparable.
The assortments in the last column are those of the rule of 2026-11-23 (two colours differ, at least 4, at most 20); with one colour they were 6, 7, 35, 44, 163 and 381 palettes for CVF04–CVF09.
Since 2026-12-05 every size from CVF03 shows 12.
CVF03 and CVF04 are exact: CVF03 by evaluating every colour, CVF04 because a pair move over its two free levels is the joint optimum.
An exhaustive check of CVF04 on the GPU (`opencl.row_best` over all 8,535,361,626 pairs of the two free levels, in 3 s) gave the same best palette, 35.4494; 981 palettes are within 0.001 of it, and the full key ranks the same one first.
CVF04 to CVF08 kept their best value from the first minutes; the rest of the time found tie-breaking improvements and alternatives for the assortment.

On CVF09 the fine check of the best palette, 22.2397, found nothing better at any step.

A coarse-to-fine search over clusters was tried on CVF09 and dropped.
It combined 48–256 wide clusters of every whole level, then narrower clusters around the best combinations, keeping up to 20 combinations at least 10 dE2000 apart.
From 40 starts and from every beam it ended at 22.1051 or lower, never at 22.2397.
The coarse grid ranks the basins wrongly: the nearest grid point of the 22.2397 palette is 18.50 with 48 clusters per level, that of the 22.1051 palette 20.38.
The smallest difference is too sensitive to a representative a few dE2000 away from the best colour of its cluster.

The best CVF07: 000000 0001AC AF0500 7C7579 7196FF FFBB00 FFFFFF.
The best CVF08: 000000 0F0098 743E00 5C6A86 958270 76A6FF FFC52E FFFFFF.

## References

1. Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance.
   *Theoretical Computer Science*, 38, 293–306.
   <https://doi.org/10.1016/0304-3975(85)90224-5>
