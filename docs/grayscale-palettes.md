# GRAYSCALE palettes

Implementation: [cvdpal/grayscale.py](../cvdpal/grayscale.py).
Tests: [tests/test_grayscale.py](../tests/test_grayscale.py).
Output: [data/grayscale/](../data/grayscale/).

## Role in the project

Grayscale vision is the hardest case: every colour collapses onto one axis.
For four or more colours its smallest difference is far below that of any other vision type, so it is the bottleneck.

The GRAYSCALE palettes are the best possible grey levels for a given number of colours.
Every CVF palette is built on them: its colours are chosen from the isoluminant sets of these grey levels.

## Problem

Choose N 8-bit grey levels, black (0) and white (255) included, such that the smallest CIEDE2000 difference over all pairs is as large as possible.

Ties are broken by the ascending list of all pairwise differences, compared lexicographically: the larger list wins.

## Method

The method is exact, and it runs in well under a second for all sizes from 2 to 16.

1. **Only neighbours matter.**
   Between greys, CIEDE2000 grows strictly with the gap between levels.
   This is checked for all 256 × 256 pairs.
   So for sorted levels the smallest pair is always a pair of neighbours.
2. **Best minimum by dynamic programming.**
   The task becomes a bottleneck path from level 0 to level 255 in N − 1 steps.
   `best[k][j]` is the best smallest step of a chain from 0 to j in k steps, and it follows from `best[k-1]` by one max-min pass over the 256 × 256 difference matrix.
3. **Tie-break by enumeration.**
   All palettes reaching that best minimum are listed.
   A reachability table makes sure that only chains that can still reach white with every step large enough are followed.
   The tie-break is applied to this list.

The test suite also compares the dynamic program with an exhaustive search for N = 3, 4 and 5.

## Results

| N | Levels (hex) | Smallest dE2000 | Palettes reaching it |
|---|---|---|---|
| 2 | 00 FF | 100.00000 | 1 |
| 3 | 00 77 FF | 36.48713 | 1 |
| 4 | 00 58 98 FF | 25.33519 | 1 |
| 5 | 00 43 77 AF FF | 18.53783 | 1 |
| 6 | 00 38 64 8A BC FF | 14.98420 | 1 |
| 7 | 00 30 56 77 9A C7 FF | 12.36279 | 1 |
| 8 | 00 2B 4C 6A 85 A6 CE FF | 10.64529 | 1 |
| 9 | 00 26 43 5E 77 90 AF D3 FF | 9.25036 | 1 |
| 10 | 00 23 3D 56 6D 82 9A B7 D8 FF | 8.21928 | 1 |
| 11 | 00 20 38 4F 64 77 8B A2 BD DC FF | 7.38768 | 1 |
| 12 | 00 1E 34 49 5D 6F 80 93 A9 C2 DF FF | 6.72131 | 1 |
| 13 | 00 1C 30 43 55 66 76 86 99 AE C6 E1 FF | 6.14757 | 1 |
| 14 | 00 1B 2D 3F 50 60 6F 7E 8E A0 B4 CA E3 FF | 5.67373 | 1 |
| 15 | 00 19 2A 3B 4B 5A 69 77 85 95 A6 B9 CE E5 FF | 5.20923 | 1 |
| 16 | 00 18 28 38 47 56 64 71 7E 8C 9B AB BD D1 E7 FF | 4.81540 | 5 |

These are identical to the palettes published in 2021: the `.pal` and `.hex` files match in content, and the 1× PNG files match pixel for pixel (the 8× and 32× copies were dropped on 2026-12-05).
The 2021 generator was a heuristic local search that could not guarantee the optimum.
The exact method confirms that it found it in every case.

## A consequence for the CVF palettes

Up to N = 15 only one grey palette reaches the best minimum, and the other greys have less than one 8-bit step of slack.
Fixing the greys exactly to the GRAYSCALE palette therefore costs nothing for grayscale vision, but it leaves no freedom at all on the grey axis for the other vision types.

Allowing the grey minimum to drop slightly (for example to 98 % of the optimum) would open up many grey palettes.
That may buy larger differences for the coloured vision types.
This trade-off is to be examined when the CVF search is carried over.

## Files

For each N, `data/grayscale/` holds:

- `grayscaleNN.pal`: JASC-PAL palette.
- `grayscaleNN.hex`: one `RRGGBB` per line.
- `grayscaleNN.png`: palette strip, one pixel per colour, recompressed by OptiPNG (`-o7 -zm1-9 -strip all`).
- `grayscaleNN.txt`: all pairs with their dE2000, ascending.
