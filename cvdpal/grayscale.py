"""GRAYSCALE palettes: N neutral greys with the largest possible difference.

Problem: choose ``N`` 8-bit grey levels, black (0) and white (255) included,
so that the smallest CIEDE2000 difference over all pairs is as large as
possible.  Ties are broken by comparing the ascending list of all pairwise
differences lexicographically (larger wins).

Method (exact; see ``docs/grayscale-palettes.md``):

1. Between greys, CIEDE2000 grows strictly with the gap between levels, so
   the smallest pair is always a pair of neighbours.
2. The best achievable minimum is then a bottleneck path problem over the
   256 levels, solved exactly by dynamic programming in O(N * 256^2).
3. All palettes reaching that minimum are enumerated (a feasibility table
   prunes the search) and the tie-break picks the winner.

Run ``python -m cvdpal.grayscale 2-16 --out data/grayscale`` to regenerate.
"""

from __future__ import annotations

import argparse
import functools
import pathlib
import sys

import numpy as np

from . import color, io

__all__ = ["gray_delta_e_matrix", "palette_key", "best_minimum", "optimal_palettes",
           "optimal_palette", "report"]

_EPS = 1e-9


@functools.cache
def gray_delta_e_matrix() -> np.ndarray:
    """256x256 CIEDE2000 differences between all 8-bit greys."""
    lab = color.srgb_to_lab(np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(256, 3))
    d = color.delta_e_2000(lab[:, None, :], lab[None, :, :])
    d.setflags(write=False)
    return d


def palette_key(levels) -> tuple[float, ...]:
    """Ascending tuple of all pairwise differences; larger is better."""
    d = gray_delta_e_matrix()
    lv = np.asarray(levels)
    i, j = np.triu_indices(len(lv), 1)
    return tuple(np.sort(d[lv[i], lv[j]]).tolist())


def best_minimum(n: int) -> float:
    """Largest achievable smallest difference for ``n`` greys (0 and 255 fixed)."""
    if n < 2:
        raise ValueError("n must be at least 2")
    d = gray_delta_e_matrix()
    forward = np.triu(np.ones((256, 256), bool), 1)
    edge = np.where(forward, d, -np.inf)
    best = np.full(256, -np.inf)
    best[0] = np.inf
    for _ in range(n - 1):
        best = np.max(np.minimum(best[:, None], edge), axis=0)
    return float(best[255])


def optimal_palettes(n: int, limit: int = 1_000_000) -> list[tuple[int, ...]]:
    """Every palette of ``n`` greys that reaches ``best_minimum(n)``.

    Sorted best first by ``palette_key``.
    """
    t = best_minimum(n)
    d = gray_delta_e_matrix()
    ok = np.triu(d >= t - _EPS, 1)
    # reach[k, j]: from level j, white can be reached in exactly k more steps
    reach = np.zeros((n, 256), bool)
    reach[0, 255] = True
    for k in range(1, n):
        reach[k] = np.any(ok & reach[k - 1][None, :], axis=1)

    found: list[tuple[int, ...]] = []

    def extend(path: list[int]) -> None:
        left = n - len(path)
        if left == 0:
            found.append(tuple(path))
            return
        for nxt in np.flatnonzero(ok[path[-1]] & reach[left - 1]):
            if len(found) >= limit:
                raise RuntimeError(f"more than {limit} optimal palettes")
            extend(path + [int(nxt)])

    extend([0])
    found.sort(key=palette_key, reverse=True)
    return found


def optimal_palette(n: int) -> tuple[int, ...]:
    """The GRAYSCALE palette of ``n`` levels."""
    return optimal_palettes(n)[0]


def report(levels) -> str:
    """Text listing of all pairs, ascending by difference."""
    d = gray_delta_e_matrix()
    lv = list(levels)
    pairs = sorted((d[a, b], a, b) for k, a in enumerate(lv) for b in lv[k + 1 :])
    lines = [f"#{a:02X}{a:02X}{a:02X} #{b:02X}{b:02X}{b:02X} -> {de:.6f}" for de, a, b in pairs]
    return "\n".join(lines) + "\n"


def _parse_sizes(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(spec)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cvdpal.grayscale", description=__doc__.split("\n")[0])
    ap.add_argument("sizes", help="palette size or range, e.g. 8 or 2-16")
    ap.add_argument("--out", type=pathlib.Path, help="output directory (omit to only print)")
    ap.add_argument("--scales", type=int, nargs="*", default=[8, 32],
                    help="extra enlarged PNGs to write (default: 8 32)")
    args = ap.parse_args(argv)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for n in _parse_sizes(args.sizes):
        sols = optimal_palettes(n)
        levels = sols[0]
        key = palette_key(levels)
        print(f"GRAYSCALE {n:2}: min dE2000 {key[0]:9.5f}  "
              f"({len(sols)} palette(s) reach it)  {' '.join(f'{v:02X}' for v in levels)}")
        if not args.out:
            continue
        rgb = np.repeat(np.array(levels, np.uint8), 3).reshape(n, 3)
        stem = args.out / f"grayscale{n:02}"
        io.write_pal(stem.with_suffix(".pal"), rgb)
        io.write_hex(stem.with_suffix(".hex"), rgb)
        io.write_png(stem.with_suffix(".png"), rgb)
        for s in args.scales:
            io.write_png(args.out / f"grayscale{n:02}.{s:02}x.png", rgb, scale=s)
        (stem.with_suffix(".txt")).write_text(report(levels), encoding="ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main())
