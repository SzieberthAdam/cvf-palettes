# Performance principles

The 2021–2023 project stalled because the CVF search became too slow.
This repository is built from the start to use a personal computer as fully and as efficiently as possible.

The reference machine is a laptop with an AMD Ryzen 7 4800H (8 cores, 16 threads), 8 GB RAM and an NVIDIA GeForce GTX 1660 Ti (6 GB).

## Principles

1. **Exact mathematics before brute force.**
   A closed form or an exact algorithm beats any amount of hardware.
   The grey conversion went from hours to 2 seconds, and the GRAYSCALE search from a heuristic to an exact method that runs in under a second, without a GPU.
2. **Compute once, look up afterwards.**
   The old code converted the same colours to CIELAB again in the innermost loop, for every palette, pair and vision type.
   Colour conversions and pairwise differences are now computed once per colour or pair and reused.
3. **Prune the search space.**
   For a max-min objective a partial palette can be dropped as soon as one of its pairs falls below the best minimum found so far.
   Branch and bound with this rule removes most of the combinations that the old exhaustive search evaluated.
4. **Vectorise, then move to the GPU.**
   All colour math runs on whole arrays through the NumPy API.
   Large batches of CIEDE2000 evaluations, such as difference tables between candidate sets, go to the GPU through OpenCL, about 1000 times faster than NumPy on one core.
   See [opencl.md](opencl.md).
5. **Float32 to search, float64 to decide.**
   Consumer GPUs run float64 at 1/32 of the float32 speed.
   Candidates are found in float32 and re-evaluated in float64 before ranking.
6. **Stay within memory.**
   With 8 GB RAM and 6 GB VRAM, large jobs work in chunks of a bounded size.
7. **Resumable long jobs.**
   Anything that runs longer than a few minutes saves its state, so it can stop and continue.
