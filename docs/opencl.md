# CIEDE2000 on the GPU

Implementation: [cvdpal/opencl.py](../cvdpal/opencl.py).
Tests: [tests/test_opencl.py](../tests/test_opencl.py).

## Why

Every search in this project spends nearly all of its time on CIEDE2000.
NumPy computes about 1.5 million colour pairs per second on one core, because every step of the formula writes a whole temporary array to memory and reads it back.
A grey level holds about 100,000 colours, so comparing two levels in four visions takes 4·10¹⁰ evaluations: more than 7 hours on one core.

The graphics card does the same in a few seconds.

## How

The graphics driver includes OpenCL (`OpenCL.dll` on Windows), and OpenCL compiles the GPU code while the program runs.
The module calls it directly through `ctypes`, so nothing has to be installed: no compiler, no CUDA toolkit, no Python package.
This matters because the only Python on the reference machine is 3.15, which CuPy and Numba do not support yet.

If there is no GPU, or `CVDPAL_OPENCL=0` is set, everything falls back to NumPy.

## What it computes

The input is the CIELAB of colours as seen in several visions, an array of shape `(V, n, 3)` from `bruteforce.vision_labs`.

- `min_delta_e(labs_a, labs_b)` returns the table of the smallest dE2000 over the visions for every pair, like `bruteforce.min_delta_e`.
  `bruteforce.min_delta_e` uses it by itself for tables of at least a million vision-pairs.
- `row_stats(labs_a, labs_b, thr)` returns, for each colour of `labs_a`, the largest of those values over `labs_b`, and how many of them reach `thr`.
  It never builds the table: each GPU thread runs through 256 columns and writes two numbers.
  This is what candidate pruning needs: a colour whose largest value is below the threshold cannot be combined with any colour of the other set.
- `row_best(labs_a, labs_b, cap_b)` returns, for each colour of `labs_a`, the largest `min(D(i, j), cap_b[j])` over the colours `j` of `labs_b`, and that `j`.
  With the limits that the other colours of a palette set as `cap_b`, this is the exact best pair of colours for two places of the palette ([cvf.md](cvf.md)).
- `group_best(labs_a, labs_o, group)` takes many palettes of `group` colours at once and returns, for each palette, the colours of `labs_a` with the largest smallest-difference to the palette's colours.
  The reduction runs on the GPU, so only a few numbers per palette come back.
  This batches the local search of [cvf.md](cvf.md), whose steps are too small for the GPU one at a time.

Instead of an array, any of these accepts an `opencl.Resident`: colours uploaded once that stay on the GPU.

## Precision

The kernel follows [cvdpal/color.py](../cvdpal/color.py) step by step, including its conventions for zero chroma.
It computes in float32, and the error is below 3·10⁻⁵ dE.
The exhaustive search already works in float32 with a margin of 10⁻⁴, and ranks its results in float64.

Float32 alone fails at one place.
When the hue angles of the two colours differ by exactly 180°, CIEDE2000 jumps: the mean hue flips to the other side of the hue circle.
A rounding error can pick the wrong side.
In a test of 4000 such pairs, 4.5 % were wrong, by up to 13.8 dE.

The kernel therefore flags every pair whose hue angles differ by 180° within 0.01°, and computes it again in float64 from float64 input.
Such pairs are rare, so this costs almost nothing, and the error stays below 3·10⁻⁵ dE everywhere.
The GTX 1660 Ti supports float64 (`cl_khr_fp64`); on a GPU without it, those pairs would keep their float32 value.

## Speed

Measured on the reference machine (GTX 1660 Ti, four visions):

| Task | Time | Vision-pairs per second |
|---|---|---|
| NumPy, one core, 3000 × 3000 | 24 s | 1.5 million |
| `row_stats`, 20,000 × 20,000 | 0.44 s | 3.7 billion |
| `row_stats`, 100,000 × 100,000 | 7.3 s | 5.5 billion |
| `min_delta_e`, 20,000 × 20,000 (1.6 GB table) | 0.9 s | 1.75 billion |

From about 40,000 × 40,000 the GPU is saturated at 5.5–6 billion vision-pairs per second; larger blocks are not faster.
Building the whole table is slower because the table itself has to be written and copied back.

`-cl-fast-relaxed-math` made the kernel about 50 % faster, but it is not used: its worst-case error has not been checked.

## Limits

- Windows resets the graphics driver if a kernel runs longer than about 2 seconds.
  The work is therefore split into launches of about 1.5 billion vision-pairs (a quarter of a second).
- The table is computed in slices of at most 16 million cells (64 MB on the GPU) and copied straight into the output array.
