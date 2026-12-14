"""CVF palettes: the GRAYSCALE grey levels, coloured for every colour vision.

A CVF palette of ``n`` colours has the grey levels of the GRAYSCALE palette
of ``n`` levels, so grayscale vision (achromatopsia) sees the best possible
palette.  Within each grey level, the colour is chosen so that the smallest
dE2000 over all pairs in normal vision, protanopia, deuteranopia and
tritanopia is as large as possible.  The first and the last colour are pure
black and pure white.

Each grey level holds 30,000–120,000 colours, so the search is a local
search on the GPU (see ``cvdpal.opencl``), restarted many times:

* a *single move* replaces the colour of one level by the best colour of
  that level, with every other colour fixed;
* a *pair move* replaces the colours of two levels by the best pair, which
  is exact: ``opencl.row_best`` finds for every colour of one level its best
  partner in the other;
* moves are accepted when they raise the ranking key of
  ``bruteforce.palette_key`` (the quality first, then the tie-breakers).

Every local optimum found is kept.  The published assortment holds every
palette within ``ratio`` (0.9) of the best, or, if there are more than 12,
the best one and the 11 most different from it and from each other (see
``assortment``).  They are named CVFNN.01, CVFNN.02, ... best first.

Command line::

    python -m cvdpal.cvf 3-7 --out data/cvf --minutes 10
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import multiprocessing as mp
import pathlib
import shutil
import signal
import sys
import time

import numpy as np

from . import bruteforce as bf
from . import color, gray, grayscale, opencl
from . import io as pio

#: The visions the colours are optimised for.  Achromatopsia is fixed by
#: the grey levels, so it is shown but not optimised.
VISIONS = ("normal", "protanopia", "deuteranopia", "tritanopia")
SHOW = "npdta"

_TOL = 1e-9
#: Optima below this fraction of the best are not kept.
_KEEP = 0.85
#: Local optima of single moves within this fraction of the best get pair moves too.
_POLISH = 0.97
#: The best optima, which seed the perturbed restarts and get the fine check.
_ELITE = 20
#: The most palettes of one size in the assortment.
ASSORTMENT = 12
#: The fewest palettes of one size in the assortment, below the ratio if need be.
ASSORTMENT_MIN = 4
#: The fine check of ``Problem.refine``: (within, cluster radius, most
#: representatives per level), dE2000 in normal vision.
FINE_STEPS = ((2.0, 0.0, 400), (5.0, 0.5, 400), (10.0, 1.0, 400),
              (15.0, 1.0, 600), (20.0, 2.0, 400), (30.0, 3.0, 400))
#: At most this many seconds for one step of the fine check.  With many
#: levels a step can take hours; cut off, it has checked a random share of
#: the combinations.
FINE_SECONDS = 60.0


# --------------------------------------------------------------------------
# Grey levels


_GRAY = None


def all_grays() -> np.ndarray:
    """Grey level of every 24-bit colour, indexed by ``r << 16 | g << 8 | b``."""
    global _GRAY
    if _GRAY is None:
        out = np.empty(1 << 24, np.uint8)
        step = 1 << 20
        for s in range(0, 1 << 24, step):
            idx = np.arange(s, s + step, dtype=np.uint32)
            rgb = np.stack([(idx >> 16) & 255, (idx >> 8) & 255, idx & 255], axis=-1).astype(np.uint8)
            out[s : s + step] = gray.srgb_to_gray(rgb)
        _GRAY = out
    return _GRAY


def level_colors(level: int) -> np.ndarray:
    """Every colour whose grey is ``level``, ``(m, 3)`` uint8.

    Levels 0 and 255 are pure black and pure white only.
    """
    if level == 0:
        return np.zeros((1, 3), np.uint8)
    if level == 255:
        return np.full((1, 3), 255, np.uint8)
    idx = np.flatnonzero(all_grays() == level).astype(np.uint32)
    return np.stack([(idx >> 16) & 255, (idx >> 8) & 255, idx & 255], axis=-1).astype(np.uint8)


# --------------------------------------------------------------------------
# Search


class Problem:
    """The candidate colours of every level and their CIELAB in each vision."""

    def __init__(self, n: int, visions=VISIONS):
        self.n = n
        self.visions = tuple(visions)
        self.levels = grayscale.optimal_palette(n)
        self.colors = [level_colors(g) for g in self.levels]
        self.labs = [bf.vision_labs(c, self.visions) for c in self.colors]
        self.free = [k for k, c in enumerate(self.colors) if len(c) > 1]
        self.gpu = opencl.available()
        self.res = {k: opencl.Resident(self.labs[k]) for k in self.free} if self.gpu else {}
        self._fixed = None

    def table(self, k, other, rows=None) -> np.ndarray:
        """Smallest dE2000 over the visions, colours of level ``k`` (or those
        in ``rows``) against the CIELAB colours ``other`` ``(V, m, 3)``."""
        if self.gpu:
            a = self.res[k] if rows is None else self.res[k].take(rows)
            return opencl.min_delta_e(a, other)
        a = self.labs[k] if rows is None else self.labs[k][:, rows]
        return bf.min_delta_e(a, other)

    def palette(self, sel) -> np.ndarray:
        return np.stack([self.colors[k][i] for k, i in enumerate(sel)])

    def key(self, sel) -> tuple:
        labs = np.stack([self.labs[k][:, i] for k, i in enumerate(sel)], axis=1)
        return tuple(bf.palette_key(labs[None].astype(np.float64))[0])

    def keys(self, sels) -> list:
        labs = np.stack([np.stack([self.labs[k][:, i] for k, i in enumerate(s)], axis=1) for s in sels])
        return [tuple(r) for r in bf.palette_key(labs.astype(np.float64))]

    def _chosen(self, sel, skip):
        ks = [k for k in range(self.n) if k not in skip]
        return np.stack([self.labs[k][:, sel[k]] for k in ks], axis=1)  # (V, len(ks), 3)

    def cap(self, k, sel, skip) -> np.ndarray:
        """For each colour of level ``k``: its smallest difference to the
        chosen colours of the levels not in ``skip``."""
        return self.table(k, self._chosen(sel, skip)).min(axis=1)

    def single_move(self, sel, key, top=32):
        """Best replacement of one level's colour; None if none raises the key."""
        best = None
        for k in self.free:
            _rest()
            score = self.cap(k, sel, {k})
            cand = np.argsort(score)[::-1][:top]
            cand = cand[score[cand] >= key[0] - 1e-3]
            if not len(cand):
                continue
            sels = []
            for i in cand:
                s = list(sel)
                s[k] = int(i)
                sels.append(tuple(s))
            for s, kk in zip(sels, self.keys(sels)):
                if kk > (best[1] if best else key):
                    best = (s, kk)
        return best

    def pair_move(self, sel, key, top=16):
        """Best replacement of two levels' colours; None if none raises the key."""
        best = None
        thr = key[0] - 1e-3
        f = self.free
        for a in range(len(f)):
            for b in range(a + 1, len(f)):
                _rest()
                k, l = f[a], f[b]
                ca = self.cap(k, sel, {k, l})
                cb = self.cap(l, sel, {k, l})
                ra, rb = np.flatnonzero(ca > thr), np.flatnonzero(cb > thr)
                if not len(ra) or not len(rb):
                    continue
                pb, arg = opencl.row_best(self.res[k].take(ra), self.res[l].take(rb), cb[rb])
                val = np.minimum(pb, ca[ra])
                order = np.argsort(val)[::-1][:top]
                order = order[(val[order] > thr) & (arg[order] >= 0)]
                if not len(order):
                    continue
                sels = []
                for o in order:
                    s = list(sel)
                    s[k], s[l] = int(ra[o]), int(rb[arg[o]])
                    sels.append(tuple(s))
                for s, kk in zip(sels, self.keys(sels)):
                    if kk > (best[1] if best else key):
                        best = (s, kk)
        return best

    def batch_descend(self, sels, top=4):
        """Single moves for many palettes at once, until none helps any of them.

        Each GPU call (``opencl.group_best``) finds the best colours of one
        level for every palette that is still changing.
        """
        sels = np.array(sels, np.int64)
        keys = self.keys(sels)
        G = self.n - 1
        active = np.ones(len(sels), bool)
        while active.any():
            moved = np.zeros(len(sels), bool)
            for k in self.free:
                _rest()
                rows = np.flatnonzero(active)
                others = [j for j in range(self.n) if j != k]
                o = np.stack([self.labs[j][:, sels[rows, j]] for j in others], axis=2)  # (V, B, G, 3)
                val, idx = opencl.group_best(self.res[k], o.reshape(o.shape[0], -1, 3), G, top=top)
                cand = np.repeat(sels[rows, None, :], idx.shape[1], axis=1)
                cand[:, :, k] = np.maximum(idx, 0)
                ck = self.keys(cand.reshape(-1, self.n))
                for r, b in enumerate(rows):
                    for t in range(idx.shape[1]):
                        kk = ck[r * idx.shape[1] + t]
                        if idx[r, t] >= 0 and kk > keys[b]:
                            keys[b], sels[b, k], moved[b] = kk, idx[r, t], True
            active = moved
        return [tuple(int(x) for x in s) for s in sels], keys

    def descend(self, sel, pairs=True):
        """Local search from ``sel`` until no single or pair move helps."""
        sel = tuple(sel)
        key = self.key(sel)
        while True:
            m = self.single_move(sel, key)
            if m is None and pairs:
                m = self.pair_move(sel, key)
            if m is None:
                return sel, key
            sel, key = m

    def variants(self, sel, floor, spread=10.0, per_level=8):
        """Palettes that differ from ``sel`` in one level's colour, by at least
        ``spread`` dE2000 in normal vision from each other and from ``sel``,
        with quality at least ``floor``: the best such colours of each level."""
        out = []
        nv = self.visions.index("normal")
        for k in self.free:
            _rest()
            score = self.cap(k, sel, {k})
            cand = np.flatnonzero(score >= floor)
            cand = cand[np.argsort(score[cand])[::-1]]
            picked = [sel[k]]
            lab = self.labs[k][nv][cand]
            near = color.delta_e_2000(lab, self.labs[k][nv][sel[k]][None]) < spread
            while len(picked) <= per_level and not near.all():
                f = int(np.argmin(near))  # the best colour not near any picked one
                picked.append(int(cand[f]))
                near |= color.delta_e_2000(lab, lab[f][None]) < spread
            for i in picked[1:]:
                s = list(sel)
                s[k] = i
                out.append(tuple(s))
        return out

    def pair_variants(self, sel, floor, spread=10.0, per_pair=24):
        """Palettes that differ from ``sel`` in two levels' colours.

        For each pair of levels, every colour of the first level that can
        reach ``floor`` gets its best partner in the second (``row_best``).
        Of these palettes, the best ones whose first colours are at least
        ``spread`` dE2000 apart in normal vision are returned.
        """
        out = []
        nv = self.visions.index("normal")
        f = self.free
        for a in range(len(f)):
            for b in range(len(f)):
                _rest()
                if a == b:
                    continue
                k, l = f[a], f[b]
                ca = self.cap(k, sel, {k, l})
                cb = self.cap(l, sel, {k, l})
                ra, rb = np.flatnonzero(ca >= floor), np.flatnonzero(cb >= floor)
                if not len(ra) or not len(rb):
                    continue
                pb, arg = opencl.row_best(self.res[k].take(ra), self.res[l].take(rb), cb[rb])
                val = np.minimum(pb, ca[ra])
                ok = np.flatnonzero((val >= floor) & (arg >= 0))
                ok = ok[np.argsort(val[ok])[::-1]]
                lab = self.labs[k][nv][ra[ok]]
                near = np.zeros(len(ok), bool)
                for _ in range(per_pair):
                    if near.all():
                        break
                    g = int(np.argmin(near))
                    s = list(sel)
                    s[k], s[l] = int(ra[ok[g]]), int(rb[arg[ok[g]]])
                    out.append(tuple(s))
                    near |= color.delta_e_2000(lab, lab[g][None]) < spread
        return out

    def random(self, rng) -> tuple:
        return tuple(int(rng.integers(len(c))) for c in self.colors)

    def perturb(self, sel, rng, k=2) -> tuple:
        s = list(sel)
        for lv in rng.choice(self.free, size=min(k, len(self.free)), replace=False):
            s[lv] = int(rng.integers(len(self.colors[lv])))
        return tuple(s)

    # -- clusters of a level: every colour of a level has the same grey, so
    # -- they are clustered by their dE2000 in normal vision

    def _normal(self, k) -> np.ndarray:
        return self.labs[k][self.visions.index("normal")]

    def cover(self, k, centre, count, radius=0.0, within=None):
        """Representatives of the colours of level ``k``, by farthest-point clustering.

        The representatives are colours of the level, ``centre`` first; each
        next one is the colour farthest from those already chosen.  It stops
        at ``count`` representatives or when every colour is within
        ``radius`` dE2000 (normal vision) of one.  With ``within``, only the
        colours within that distance of ``centre`` are clustered.

        Returns the representatives and the largest distance of a colour to
        its nearest representative (the cluster radius reached).
        """
        lab = self._normal(k)
        dist = color.delta_e_2000(lab, lab[centre][None])
        cand = np.arange(len(lab)) if within is None else np.flatnonzero(dist <= within)
        sub, dist = lab[cand], dist[cand]
        reps = [int(centre)]
        while len(reps) < count:
            f = int(np.argmax(dist))
            if dist[f] <= radius:
                break
            reps.append(int(cand[f]))
            dist = np.minimum(dist, color.delta_e_2000(sub, sub[f][None]))
        return np.array(reps, np.int64), float(dist.max())

    def combine(self, reps, key, deadline=None):
        """Every combination of the representatives ``reps`` (one array per
        level), exhaustively (``bruteforce.search_product``), or as many as
        fit before ``deadline`` (``time.time()``).

        Returns the combinations of higher quality than ``key``, best first,
        as ``(sel, key)``.
        """
        lists = [self.colors[k][r] for k, r in enumerate(reps)]
        try:
            res = bf.search_product(lists, visions=self.visions, floor=key[0] + 2e-4, workers=1,
                                    deadline=deadline)
        except OverflowError:  # too many better palettes: take the best only
            res = bf.search_product(lists, visions=self.visions, floor=key[0] + 2e-4, ratio=0.999, workers=1,
                                    deadline=deadline)
        sels = [tuple(int(reps[k][i]) for k, i in enumerate(r.indices)) for r in res]
        return list(zip(sels, self.keys(sels))) if sels else []

    def refine(self, sel, key, steps=FINE_STEPS, deadline=None, log=None, tick=None,
               step_seconds=FINE_SECONDS):
        """Exhaustive check of the neighbourhood of a palette, finest first.

        For each ``(within, radius, count)`` of ``steps``: on every level,
        the colours within ``within`` dE2000 (normal vision) of the chosen
        one are clustered to ``radius`` (``cover``, at most ``count``
        representatives, the chosen colour first), and every combination
        of the representatives of all levels is evaluated (``combine``).
        If one is better, it gets single and pair moves (``descend``), and
        the check starts again from the first step.  A step that takes
        longer than ``step_seconds`` is cut off.  ``tick`` is called after
        every step.

        Returns the final palette, its key and every better combination
        found on the way.
        """
        found = []
        i = 0
        while i < len(steps):
            if deadline is not None and time.time() > deadline:
                break
            within, radius, count = steps[i]
            reps = [self.cover(k, sel[k], count, radius=radius, within=within)[0] if k in self.free
                    else np.array([sel[k]], np.int64) for k in range(self.n)]
            t = time.time()
            until = t + step_seconds if deadline is None else min(t + step_seconds, deadline)
            better = self.combine(reps, key, deadline=until)
            if log and time.time() > until:
                size = math.prod(len(r) for r in reps)
                why = ("stopped by the time limit" if deadline is not None and until >= deadline
                       else f"cut off after {time.time() - t:.0f} s")
                log(f"fine check within {within:g} dE, clusters {radius:g} dE: {why} ({size:.2g} combinations)")
            if tick:
                tick()
            if not better:
                i += 1
                continue
            found += better
            start = key[0]
            sel, key = self.descend(better[0][0])
            found.append((sel, key))
            if log:
                log(f"fine check within {within:g} dE, clusters {radius:g} dE: {start:.6f} -> {key[0]:.6f}")
            i = 0
        return sel, key, found


    # -- exhaustive search (``bruteforce``): every palette, pruned exactly

    def bf_plan(self):
        """The levels of the exhaustive search: (enumerated, rows, columns).

        The two largest levels are solved together by ``opencl.row_best``;
        the others are enumerated, the smallest first.  The first
        enumerated level (the rows for CVF04) is split into the tasks.
        """
        f = sorted(self.free, key=lambda k: len(self.colors[k]))
        return f[:-2], f[-1], f[-2]

    def bf_split(self) -> int:
        enum, rows, _ = self.bf_plan()
        return enum[0] if enum else rows

    def _fixed_caps(self):
        """For each colour of each free level: its smallest difference to black and white."""
        if self._fixed is None:
            fixed = [k for k in range(self.n) if k not in self.free]
            other = np.stack([self.labs[k][:, 0] for k in fixed], axis=1)
            self._fixed = {k: self.table(k, other).min(axis=1) for k in self.free}
        return self._fixed

    def exhaust(self, firsts, best, ratio, chunk=4096, floor=None):
        """Every palette whose first level (``bf_split``) is one of ``firsts``.

        Returns the palettes of quality at least ``ratio * best`` (or at
        least ``floor``, if given; then it stays fixed) as ``(sel, quality)``: with two free levels the best palette of every
        row colour, otherwise the best palette of every combination of the
        enumerated colours.  ``best`` rises with the palettes found.

        A palette of quality q survives every pruning step below q, so the
        best palette of each combination is found exactly.
        """
        enum, ra, cb = self.bf_plan()
        split = enum[0] if enum else ra
        per_row = not enum
        fixed = self._fixed_caps()
        st = {"best": float(best)}
        fixed_floor = floor

        def floor():
            return (ratio * st["best"] if fixed_floor is None else fixed_floor) - 1e-4

        caps = {}
        for k in self.free:
            idx = np.asarray(firsts, np.int64) if k == split else np.arange(len(self.colors[k]))
            c = fixed[k][idx]
            keep = c >= floor()
            caps[k] = (idx[keep], c[keep])
        out = []
        sel = [0] * self.n

        def leaf(caps):
            ri, rc = caps[ra]
            ci, cc = caps[cb]
            if not len(ri) or not len(ci):
                return
            o = np.argsort(rc)[::-1]
            ri, rc = ri[o], rc[o]
            cols = self.res[cb].take(ci)
            lb, lsel = -np.inf, None
            for s in range(0, len(ri), chunk):
                _rest()
                if not per_row and rc[s] <= lb:  # no row left can beat this combination's best
                    break
                pb, arg = opencl.row_best(self.res[ra].take(ri[s : s + chunk]), cols, cc)
                val = np.minimum(pb, rc[s : s + chunk])
                if per_row:
                    for t in np.flatnonzero((val >= floor()) & (arg >= 0)):
                        q = list(sel)
                        q[ra], q[cb] = int(ri[s + t]), int(ci[arg[t]])
                        out.append((tuple(q), float(val[t])))
                        st["best"] = max(st["best"], float(val[t]))
                else:
                    t = int(np.argmax(val))
                    if arg[t] >= 0 and val[t] > lb:
                        lb, lsel = float(val[t]), (int(ri[s + t]), int(ci[arg[t]]))
            if lsel is not None and lb >= floor():
                q = list(sel)
                q[ra], q[cb] = lsel
                out.append((tuple(q), lb))
                st["best"] = max(st["best"], lb)

        def go(d, caps):
            if d == len(enum):
                leaf(caps)
                return
            k = enum[d]
            idx, cap = caps[k]
            for c, cv in zip(idx, cap):
                _rest()
                if cv < floor():
                    continue
                x = self.labs[k][:, [int(c)]]
                new = {}
                for k2, (i2, c2) in caps.items():
                    if k2 == k:
                        continue
                    nc = np.minimum(c2, self.table(k2, x)[:, 0][i2])
                    keep = nc >= floor()
                    if not keep.any():
                        break
                    new[k2] = (i2[keep], nc[keep])
                else:
                    sel[k] = int(c)
                    go(d + 1, new)

        go(0, caps)
        return out


def exact3(problem: Problem) -> dict:
    """Every palette of three colours: one free level, each colour is a palette."""
    k = problem.free[0]
    m = len(problem.colors[k])
    return {tuple(0 if j != k else i for j in range(3)): None for i in range(m)}


# --------------------------------------------------------------------------
# State: every local optimum found, saved in binary (NumPy .npz)


def _hexes(pal):
    return [pio.hexstr(c, prefix="") for c in pal]


#: The marks an optimum can carry, one bit each in the saved ``flags``.
FLAGS = ("polished", "refined", "bruteforce")


def optima_path(out, n: int) -> pathlib.Path:
    """Where the optima of size ``n`` are saved."""
    return pathlib.Path(out) / f"cvf{n:02d}.optima.npz"


def _json_twin(p: pathlib.Path) -> pathlib.Path:
    return p.with_suffix(".json")  # cvfNN.optima.npz -> cvfNN.optima.json, the format before 2026-12-13


def _read(path):
    """``(meta, optima)`` of an optima file, or ``({}, [])``; reads the old JSON format if there is no .npz."""
    p = pathlib.Path(path)
    if p.suffix == ".npz" and not p.exists() and _json_twin(p).exists():
        p = _json_twin(p)
    if not p.exists():
        return {}, []
    if p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if k != "optima"}, data["optima"]
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        rgb, mins, flags = z["rgb"], z["minimum"], z["flags"]
    hexes = [[f"{r:02x}{g:02x}{b:02x}" for r, g, b in pal] for pal in rgb.tolist()]
    optima = []
    for h, m, f in zip(hexes, mins.tolist(), flags.tolist()):
        s = {"hex": h, "minimum": m}
        for bit, name in enumerate(FLAGS):
            if f >> bit & 1:
                s[name] = True
        optima.append(s)
    return meta, optima


def load_state(path) -> dict:
    """The saved optima as ``{hex tuple: {"hex", "minimum", marks}}``; empty if there are none."""
    return {tuple(s["hex"]): s for s in _read(path)[1]}


#: The work done on a size, summed over every run and saved with its optima: local searches (one per start),
#: pair-move descents, fine checks, minutes of local search.  Optima files from before these were counted have none.
COUNTS = ("runs", "polished", "fine_checks", "minutes")


def load_counts(path) -> dict:
    """The work saved with the optima (``COUNTS``); an empty dict for a file that has none."""
    p = pathlib.Path(path)
    if p.suffix == ".npz" and p.exists():
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
    else:
        meta = _read(p)[0]
    return {k: meta[k] for k in COUNTS if k in meta}


def save_state(path, n, found: dict, counts: dict | None = None) -> None:
    """Write the optima, best first; ``counts`` (``COUNTS``) replace the saved ones, which are kept otherwise.

    The file holds ``rgb`` (uint8, palettes x colours x 3), ``minimum`` (float64), ``flags`` (uint8, one bit per
    mark of ``FLAGS``) and ``meta``, a JSON string with the size, the visions and the counts: a quarter to a fifth
    of the JSON of before.
    """
    p = pathlib.Path(path)
    if counts is None:
        counts = load_counts(p)
    optima = sorted(found.values(), key=lambda s: s["minimum"], reverse=True)
    rgb = np.array([[[int(h[i : i + 2], 16) for i in (0, 2, 4)] for h in s["hex"]] for s in optima],
                   np.uint8).reshape(len(optima), len(optima[0]["hex"]) if optima else n, 3)
    mins = np.array([s["minimum"] for s in optima], np.float64)
    flags = np.array([sum(1 << b for b, name in enumerate(FLAGS) if s.get(name)) for s in optima], np.uint8)
    meta = json.dumps({"n": n, "visions": list(VISIONS), **counts})
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, rgb=rgb, minimum=mins, flags=flags, meta=np.array(meta))
    tmp.replace(p)


_WORKER = None

#: Every log line of the command line also goes to this file, by date.
LOG_DIR = pathlib.Path(__file__).resolve().parent.parent / "work" / "logs"


def _no_quick_edit():
    """Turn off the QuickEdit mode of the Windows console while the program runs.

    With QuickEdit on, a click into the console window starts a selection, and
    the program stops at its next line of output until a key is pressed: a
    search once stood still for eight hours that way.  The mode is restored at
    exit.
    """
    if sys.platform != "win32":
        return
    try:
        import atexit  # noqa: PLC0415
        import ctypes  # noqa: PLC0415

        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)  # standard input
        mode = ctypes.c_uint32()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return  # not a console
        old = mode.value
        k.SetConsoleMode(h, (old & ~0x0040) | 0x0080)  # QuickEdit off, extended flags on
        atexit.register(k.SetConsoleMode, h, old)
    except Exception:  # noqa: BLE001 - the console stays as it was
        pass


def make_log():
    """The log of the command line: stamped lines to stderr and to ``LOG_DIR``/YYYY-MM-DD.log."""
    _no_quick_edit()

    def log(msg):
        line = bf.stamp(msg)
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / f"{time.strftime('%Y-%m-%d')}.log", "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
        except OSError:
            pass
        print(line, file=sys.stderr, flush=True)

    return log

#: Set when Ctrl+C stopped a search, so that a caller running several (``cvdpal.plan``) stops too.
STOPPED = False


def process_memory(problem: Problem) -> int:
    """Estimated memory of one search process, in bytes.

    Measured on CVF09 (565,000 colours): 255 MB per worker process.  About
    150 MB is Python, NumPy and the grey table; the rest grows with the colours.
    """
    return 150 * 2**20 + 200 * sum(len(c) for c in problem.colors)


def _fit_workers(workers, problem, log, name) -> int:
    """As many of ``workers`` as fit in 70 % of the free memory, besides this process."""
    if not workers:
        return 0
    free = bf._available_memory()
    if free is None:
        return workers
    each = process_memory(problem)
    fit = max(0, int((0.7 * free - each) // each))
    if fit < workers:
        log(f"{name}: {fit} worker processes instead of {workers}: {free / 2**30:.1f} GB free memory, "
            f"{each / 2**20:.0f} MB each")
    return min(workers, fit)


#: The share of the time the search computes, 1.0 for full speed.  Below 1 every process pauses after each
#: small step (a GPU call, a pair of levels) for as long as it takes to keep to that share, so the GPU and the
#: processor run cooler and the fans quieter.  Set by ``-ld`` (percent).
LOAD = 1.0
_last_rest = 0.0


def _rest():
    """Pause for the share of the time beyond ``LOAD`` of the work since the last pause."""
    global _last_rest
    if LOAD >= 1:
        return
    now = time.time()
    if _last_rest:
        time.sleep(min((now - _last_rest) * (1 / LOAD - 1), 5.0))
    _last_rest = time.time()


def _rest_reset():
    """A wait (for a batch, for input) is not work: the next pause counts from now."""
    global _last_rest
    _last_rest = time.time()


def set_load(percent: float) -> None:
    """``LOAD`` from a percentage, 5 to 100."""
    global LOAD
    LOAD = min(1.0, max(0.05, percent / 100))


def _init_worker(n, load=1.0):
    global _WORKER, LOAD
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the main process, which ends the pool
    LOAD = load
    _WORKER = Problem(n)


def _batch_descend(starts):
    return _WORKER.batch_descend(starts)


def _exhaust(task, firsts, best, ratio, floor=None):
    return task, len(firsts), _WORKER.exhaust(firsts, best, ratio, floor=floor)


def search(n: int, seconds: float, state=None, seed=None, log=print, batch=256, workers=6,
           refine=True, on_better=None) -> list:
    """Collect local optima for ``seconds``; returns them best first.

    With ``refine``, the best ``_ELITE`` optima also get the fine check of
    their neighbourhood (``Problem.refine``).

    Each entry is a dict with ``hex`` (colours) and ``minimum``.  With
    ``state``, earlier optima are loaded from and saved to that JSON file.

    ``on_better`` is called with the optima, best first, when the best
    quality has risen: at most once a minute, and at the end.  Ctrl+C stops
    the search as the time limit does.
    """
    t0 = time.time()
    if n <= 3:  # solved exactly every time, nothing to save
        state = None
    found = load_state(state) if state else {}
    p = Problem(n)
    log(f"CVF{n:02d}: grey levels {', '.join(f'{g:02X}' for g in p.levels)}; "
        f"{' '.join(str(len(c)) for c in p.colors)} colours; {len(found)} optima loaded "
        f"({time.time() - t0:.0f} s)")

    def add(sel, key):
        pal = p.palette(sel)
        h = tuple(_hexes(pal))
        if h not in found:
            found[h] = {"hex": list(h), "minimum": float(key[0])}
            return True
        return False

    if n <= 2:
        add(tuple(0 for _ in range(n)), (100.0,) if n == 2 else (0.0,))
        sels = []
    elif n == 3:
        sels = list(exact3(p))
        keys = p.keys(sels)
        top = max(k[0] for k in keys)
        for s, k in zip(sels, keys):
            if k[0] >= _KEEP * top:
                add(s, k)
        log(f"CVF03: all {len(sels)} palettes evaluated")
    else:
        rng = np.random.default_rng(seed)

        def sel_of(h):
            rgbs = [tuple(int(x[i : i + 2], 16) for i in (0, 2, 4)) for x in h]
            return tuple(int(np.flatnonzero((c == rgb).all(axis=1))[0]) for c, rgb in zip(p.colors, rgbs))

        def mark(sel, flag):
            """Note in the saved state that ``sel`` got pair moves or the fine check."""
            h = tuple(_hexes(p.palette(sel)))
            if h in found:
                found[h][flag] = True

        # Restart from the best saved optima.  Those that have not had pair
        # moves yet (a batch's best when the time ran out) get them first.
        saved = sorted(found.items(), key=lambda x: x[1]["minimum"], reverse=True)[:_ELITE]
        sels = [sel_of(h) for h, _ in saved]
        keys = p.keys(sels) if sels else []
        elite = [sel for sel, _ in sorted(zip(sels, keys), key=lambda x: x[1], reverse=True)]
        best_sel, best_key = (elite[0], max(keys)) if elite else (None, None)
        if saved:
            log(f"CVF{n:02d}: record {saved[0][1]['minimum']:.6f}  {' '.join(saved[0][0])}")
        else:
            log(f"CVF{n:02d}: no record yet")
        polished = {sel for sel, (_, s) in zip(sels, saved) if s.get("polished")}
        refined = {sel for sel, (_, s) in zip(sels, saved) if s.get("refined")}
        # Local optima of single moves waiting for pair moves, (key, sel).
        queue = [(k, sel) for sel, k in zip(sels, keys) if sel not in polished]
        runs = new = npol = nref = 0
        before = load_counts(state) if state else {}
        last_save = time.time()
        published = max((s["minimum"] for s in found.values()), default=0.0)

        def publish():
            """Save, and pass the optima on if the best has risen."""
            nonlocal published
            if state:
                save_state(state, n, found, counts())
            if on_better and top() > published:
                published = top()
                on_better(sorted(found.values(), key=lambda s: s["minimum"], reverse=True))

        def counts():
            """The work of every run so far, this one included."""
            now = {"runs": runs, "polished": npol, "fine_checks": nref, "minutes": (time.time() - t0) / 60}
            out = {k: before.get(k, 0) + now[k] for k in COUNTS}
            out["minutes"] = round(out["minutes"], 1)
            return out

        def top():
            """The best quality saved, variants included."""
            return max(s["minimum"] for s in found.values())

        def report():
            log(f"CVF{n:02d}: {runs} runs, {npol} polished, {nref} fine checks, {new} new optima, "
                f"{len(found)} in all, best {top():.6f}, {(time.time() - t0) / 60:.0f} min")

        def new_best(sel, key, how):
            nonlocal best_sel, best_key
            if best_key is None or key > best_key:
                best_sel, best_key = sel, key
                log(f"CVF{n:02d}: run {runs}: new best {key[0]:.6f} ({how})  {' '.join(_hexes(p.palette(sel)))}")

        def take(sel, key):
            """A polished optimum: keep it, its variants, and the best."""
            nonlocal elite, new
            polished.add(sel)
            new += add(sel, key)
            mark(sel, "polished")
            if sel not in elite:
                elite = sorted(elite + [sel], key=p.key, reverse=True)[:_ELITE]
            if best_key is None or key[0] >= _KEEP * best_key[0]:
                fl = _KEEP * max(key[0], best_key[0] if best_key else 0)
                vs = p.variants(sel, fl) + (p.pair_variants(sel, fl) if p.gpu else [])
                if vs:
                    new += sum(add(v, k) for v, k in zip(vs, p.keys(vs)))
            new_best(sel, key, "polished")

        def absorb(sels, keys):
            """A batch of local optima of single moves."""
            nonlocal runs, new
            runs += len(sels)
            for sel, key in dict(zip(sels, keys)).items():
                new += add(sel, key)
                new_best(sel, key, "single moves")
                if sel not in polished:
                    queue.append((key, sel))

        def starts():
            return [p.perturb(elite[int(rng.integers(len(elite)))], rng, k=int(rng.integers(1, 3)))
                    if elite and i % 2 else p.random(rng) for i in range(batch)]

        def time_left():
            return time.time() - t0 < seconds

        # Worker processes descend batches of palettes, each with its own GPU
        # context, so the GPU always has work while a process is on the CPU.
        # This process polishes the good ones with pair moves meanwhile, and
        # takes the finished batches between any two steps of its own, so
        # that the workers never wait for it.
        workers = _fit_workers(workers, p, log, f"CVF{n:02d}")
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(n, LOAD)) if workers else None
        pending = collections.deque()

        def service(block=False):
            """Take the finished batches (wait for one with ``block``), queue
            new ones, and save and report once a minute."""
            nonlocal last_save
            if pool is None:
                if block:
                    ss = starts()
                    absorb(*(p.batch_descend(ss) if p.gpu else zip(*[p.descend(x, pairs=False) for x in ss])))
            else:
                while (time_left() or runs == 0) and len(pending) < 6 * workers:
                    pending.append(pool.apply_async(_batch_descend, (starts(),)))
                while pending and (block or pending[0].ready()):
                    absorb(*pending.popleft().get())
                    block = False
                    _rest_reset()  # the wait was not work
            if time.time() - last_save > 60:
                report()
                publish()
                last_save = time.time()

        def next_polish():
            """The best queued palette worth pair moves, or None."""
            while queue:
                queue.sort(key=lambda x: x[0])
                key, sel = queue.pop()
                if sel in polished:
                    continue
                if best_key is not None and key[0] < _POLISH * best_key[0]:
                    queue.clear()  # the rest are worse still
                    return None
                return sel
            return None

        if pool is not None:
            service()
        # Order of the work: the fine check of the best palette as soon as it
        # has had pair moves, then the pair moves of the queue, best first,
        # then the fine check of the other elite palettes.  Batches are taken
        # between any two of these.
        try:
            while runs == 0 or time_left():  # at least one batch
                todo = [s for s in elite if s not in refined] if refine and time_left() else []
                first = todo and todo[0] == elite[0] and elite[0] in polished
                sel = next_polish() if time_left() and not first else None
                if sel is not None:
                    polished.add(sel)
                    mark(sel, "polished")
                    npol += 1
                    take(*p.descend(sel))  # pair moves
                elif todo:
                    # The fine check of the best elite palette not checked yet.
                    todo = todo[0]
                    refined.add(todo)
                    nref += 1
                    sel, key, better = p.refine(todo, p.key(todo), deadline=t0 + seconds,
                                                log=lambda m: log(f"CVF{n:02d}: {m}"), tick=service)
                    for s, k in better:
                        new += add(s, k)
                    if time.time() < t0 + seconds:  # a check cut off by the time limit is done again
                        mark(todo, "refined")
                        refined.add(sel)
                        mark(sel, "refined")
                    take(sel, key)
                else:
                    service(block=True)
                    continue
                service()
        except KeyboardInterrupt:
            global STOPPED
            STOPPED = True
            log(f"CVF{n:02d}: stopped by Ctrl+C")
        if pool is not None:
            pool.terminate()
            pool.join()
        log(f"CVF{n:02d}: {runs} runs, {npol} polished, {nref} fine checks, {new} new optima, "
            f"{len(found)} in all, best {top():.6f}")
        publish()
        return sorted(found.values(), key=lambda s: s["minimum"], reverse=True)
    if state:
        save_state(state, n, found)
    return sorted(found.values(), key=lambda s: s["minimum"], reverse=True)


# --------------------------------------------------------------------------
# Exhaustive search

#: Colours of the split level per task of the exhaustive search.
BF_TASK = 16


def bruteforce(n: int, seconds: float, state, ratio=0.9, log=print, workers=6, progress=None,
               floor=None) -> list:
    """Every palette of ``n`` colours, pruned exactly (``Problem.exhaust``).

    It finds the best palette of each combination of the enumerated
    colours down to ``ratio`` times the best (or down to ``floor``, a fixed
    dE2000 value, for example the weakest palette of the assortment), adds them to the optima in
    ``state`` (marked ``"bruteforce": true``), and so proves the best
    quality.  The work is split into tasks of ``BF_TASK`` colours of one
    level, run in random order; the tasks done are saved in
    ``cvfNN.bruteforce.json`` next to ``state``, so a run that stops
    (``seconds``, 0 for no limit, or Ctrl+C) continues next time.
    ``progress`` (default: stderr is a terminal) refreshes one line every
    2 s; a log line is written every minute anyway.

    Returns the optima, best first.
    """
    t0 = time.time()
    found = load_state(state)
    if not found:
        raise SystemExit(f"CVF{n:02d}: no saved optima; run the local search first, it gives the starting value")
    p = Problem(n)
    split = p.bf_split()
    m = len(p.colors[split])
    total = math.prod(len(p.colors[k]) for k in p.free)
    order = np.random.default_rng(0).permutation(m)  # random order: the share done is a fair sample
    tasks = [order[i : i + BF_TASK] for i in range(0, m, BF_TASK)]
    meta_path = pathlib.Path(state).with_name(f"cvf{n:02d}.bruteforce.json")
    sig = {"n": n, "ratio": None if floor else ratio, "floor": floor, "split": int(p.levels[split]), "colours": m, "task": BF_TASK}
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if {k: meta.get(k) for k in sig} != sig:
        meta = dict(sig, done=[], complete=False)
    done = set(meta["done"])
    done_w = sum(len(tasks[t]) for t in done)
    best = max(s["minimum"] for s in found.values())
    rec = max(found.values(), key=lambda s: s["minimum"])
    log(f"CVF{n:02d}: grey levels {', '.join(f'{g:02X}' for g in p.levels)}; "
        f"{' '.join(str(len(c)) for c in p.colors)} colours; {len(found)} optima loaded")
    log(f"CVF{n:02d}: record {best:.6f}  {' '.join(rec['hex'])}")
    down = f"{floor:.6f}" if floor else f"{ratio:g} of the best ({ratio * best:.6f})"
    log(f"CVF{n:02d}: bruteforce over {total:.3e} palettes down to {down}, "
        f"{len(tasks)} tasks of {BF_TASK} colours of level {p.levels[split]:02X}"
        + (f"; {len(done)} done before" if done else ""))
    if progress is None:
        progress = sys.stderr.isatty()
    todo = [t for t in range(len(tasks)) if t not in done]
    w_start, last_line, last_save, new = done_w, 0.0, time.time(), 0
    shown = 0  # width of the status line on the terminal, 0 if none is open

    def status(text):
        """Rewrite the status line in place, covering a longer previous one."""
        nonlocal shown
        text = bf.stamp(text)
        print("\r" + text.ljust(shown), end="", file=sys.stderr, flush=True)
        shown = len(text)

    def note(msg):
        """A log line in place of the status line; the next refresh brings it back."""
        nonlocal shown
        if shown:
            print("\r" + " " * shown + "\r", end="", file=sys.stderr, flush=True)
            shown = 0
        log(msg)

    def save():
        meta["done"] = sorted(done)
        meta["complete"] = len(done) == len(tasks)
        meta["best"] = max(s["minimum"] for s in found.values())
        save_state(state, n, found)
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(meta_path)

    def line():
        el = time.time() - t0
        frac = done_w / m
        rate = (done_w - w_start) / el if el > 0 else 0
        left = (m - done_w) / rate if rate > 0 else None
        return (f"CVF{n:02d}: bruteforce {100 * frac:6.2f}%  {done_w:,}/{m:,} colours  "
                f"{frac * total:.2e}/{total:.2e} palettes  best {best:.6f}  "
                f"elapsed {bf._fmt_time(el)}  left ~{bf._fmt_time(left)}")

    def absorb(t, w, res):
        nonlocal done_w, best, new
        if res:
            sels = [s for s, _ in res]
            for s, k in zip(sels, p.keys(sels)):
                h = tuple(_hexes(p.palette(s)))
                if h not in found:
                    found[h] = {"hex": list(h), "minimum": float(k[0])}
                    new += 1
                found[h]["bruteforce"] = True
                if k[0] > best + 1e-9:
                    best = float(k[0])
                    note(f"CVF{n:02d}: new best {best:.6f} (bruteforce)  {' '.join(h)}")
        done.add(t)  # only after its palettes are in, so that Ctrl+C loses nothing
        done_w += w

    workers = _fit_workers(workers, p, log, f"CVF{n:02d}")
    pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(n, LOAD)) if workers else None
    pending = collections.deque()
    stopped = None
    try:
        while todo or pending:
            if seconds and time.time() - t0 > seconds:
                stopped = "the time limit"
                break
            if pool is None:
                t = todo.pop(0)
                absorb(t, len(tasks[t]), p.exhaust(tasks[t], best, ratio, floor=floor))
            else:
                while todo and len(pending) < 3 * workers:
                    t = todo.pop(0)
                    pending.append(pool.apply_async(_exhaust, (t, tasks[t], best, ratio, floor)))
                absorb(*pending.popleft().get())
                _rest_reset()  # the wait was not work
            now = time.time()
            if now - last_save > 60:
                save()
                note(line())
                last_save = last_line = now
            elif progress and now - last_line > 2:
                status(line())
                last_line = now
    except KeyboardInterrupt:
        stopped = "Ctrl+C"
    if pool is not None:
        pool.terminate()
        pool.join()
    save()
    note(line())
    if stopped:
        note(f"CVF{n:02d}: bruteforce stopped by {stopped}; the same command continues it")
    else:
        note(f"CVF{n:02d}: bruteforce complete, {new} new optima: no palette is better than {best:.6f}")
    return sorted(found.values(), key=lambda s: s["minimum"], reverse=True)


# --------------------------------------------------------------------------
# Assortment


def assortment(optima, ratio=0.9, limit=ASSORTMENT, at_least=ASSORTMENT_MIN) -> list[np.ndarray]:
    """At most ``limit`` palettes, ranked by ``bruteforce.palette_key``.

    The candidates are the palettes within ``ratio`` of the best (by the
    smallest dE2000); if fewer than ``at_least``, the next best ones fill
    up to ``at_least``.  If there are no more than ``limit`` candidates,
    all of them are shown.  Otherwise they are clustered by farthest-point
    (k-center) clustering: the winner and every palette whose whole key
    equals it come first, then each next palette is the one farthest from
    all palettes chosen so far, until ``limit``.  The distance of two
    palettes is the mean dE2000 of their colours in normal vision (the
    colours of a level correspond, as every palette has the same greys)."""
    if not optima:
        return []
    top = optima[0]["minimum"]
    ranked = sorted(optima, key=lambda s: s["minimum"], reverse=True)
    cands = [s for s in ranked if s["minimum"] >= ratio * top - _TOL]
    if len(cands) < at_least:
        cands = ranked[:at_least]
    pals = [np.array([[int(h[i : i + 2], 16) for i in (0, 2, 4)] for h in s["hex"]], np.uint8) for s in cands]
    labs = np.stack([bf.vision_labs(q, VISIONS) for q in pals])
    keys = bf.palette_key(labs)
    order = sorted(range(len(pals)), key=lambda i: tuple(keys[i]), reverse=True)
    if limit and len(order) > limit:
        normal = labs[:, 0]  # (k, n, 3)
        chosen = [i for i in order if np.allclose(keys[i], keys[order[0]], rtol=0, atol=_TOL)][:limit]
        far = np.full(len(pals), np.inf)
        for c in chosen:
            far = np.minimum(far, color.delta_e_2000(normal, normal[c][None]).mean(axis=1))
        rank = np.empty(len(pals), int)
        rank[order] = np.arange(len(order))
        while len(chosen) < limit:
            # the farthest one; of equally far ones, the better
            c = int(np.lexsort((rank, -far))[0])
            if far[c] <= 0:
                break
            chosen.append(c)
            far = np.minimum(far, color.delta_e_2000(normal, normal[c][None]).mean(axis=1))
        order = [i for i in order if i in set(chosen)]
    return [pals[i] for i in order]


# --------------------------------------------------------------------------
# Output


def write_level(out, n: int, palettes) -> dict:
    """Write ``OUT/cvfNN/``: every palette and the whole level, like the old
    ``cvf/cvfNN`` folders.  The palettes are ``cvfNN.01``, ``cvfNN.02``, ...
    Returns a summary."""
    name = f"cvf{n:02d}"
    d = pathlib.Path(out) / name
    d.mkdir(parents=True, exist_ok=True)
    # palettes of an earlier, larger assortment, the old cvfNN-0001 names
    # and the enlarged images
    for pat in (f"{name}-*.*", f"{name}.[0-9][0-9].*", "*x.png"):
        for old in d.glob(pat):
            old.unlink()
    # the simulated images are no longer written: the reports hold the colours
    for v in ("protanopia", "deuteranopia", "tritanopia", "achromatopsia"):
        if (d / v).is_dir():
            shutil.rmtree(d / v)
    reports = []
    rows = []
    for r, pal in enumerate(palettes, 1):
        base = d / f"{name}.{r:02d}"
        pio.write_hex(d / f"{base.name}.hex", pal)
        pio.write_pal(d / f"{base.name}.pal", pal)
        pio.write_png(d / f"{base.name}.png", pal)
        rep = bf.report(pal, VISIONS, rank=r, show=SHOW)
        (d / f"{base.name}.txt").write_text(rep, encoding="utf-8", newline="\n")
        reports.append(rep)
        labs = bf.vision_labs(pal, VISIONS)
        rows.append({"file": base.name, "hex": _hexes(pal), "minimum": float(bf.palette_key(labs[None])[0, 0])})
    (d / f"{name}.txt").write_text("\n\n".join(reports), encoding="utf-8", newline="\n")
    pio.write_png(d / f"{name}.png", np.stack(palettes))
    return {"n": n, "name": name.upper(), "palettes": rows}


def _parse_sizes(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def publish_level(out, n: int, optima, ratio=0.9, limit=ASSORTMENT, at_least=ASSORTMENT_MIN, log=print) -> None:
    """Write the assortment of a size from its optima, best first."""
    pals = assortment(optima, ratio=ratio, limit=limit, at_least=at_least)
    write_level(out, n, pals)
    log(f"CVF{n:02d}: {len(pals)} palettes written, best {optima[0]['minimum']:.6f}")


def main(argv=None) -> int:
    """Search CVF palettes and write them."""
    ap = argparse.ArgumentParser(prog="python -m cvdpal.cvf", description=main.__doc__)
    ap.add_argument("sizes", help="palette sizes, e.g. 2-7 or 5,7")
    ap.add_argument("-o", "--out", default="data/cvf", help="output directory (default: data/cvf)")
    ap.add_argument("-m", "--minutes", type=float, default=5.0, help="search time per size (default 5)")
    ap.add_argument("-r", "--ratio", type=float, default=0.9, help="assortment: fraction of the best (default 0.9)")
    ap.add_argument("-l", "--limit", type=int, default=ASSORTMENT,
                    help=f"assortment: most palettes per size (default {ASSORTMENT})")
    ap.add_argument("-al", "--at-least", type=int, default=ASSORTMENT_MIN,
                    help=f"assortment: fewest palettes per size, below the ratio if need be (default {ASSORTMENT_MIN})")
    ap.add_argument("-bf", "--bruteforce", action="store_true",
                    help="exhaustive search instead of the local search; --minutes 0 for no time limit, "
                         "a stopped run continues next time")
    ap.add_argument("-fl", "--floor", type=float, default=None,
                    help="bruteforce: check every palette down to this dE2000 value, "
                         "for example the weakest palette shown (default: the ratio of the best)")
    ap.add_argument("-ws", "--write-only", action="store_true", help="do not search, write the saved optima")
    ap.add_argument("-ld", "--load", type=float, default=100,
                    help="percent of the time to compute, e.g. 50 for a cooler and quieter machine at night (default 100)")
    ap.add_argument("-w", "--workers", type=int, default=6,
                    help="processes that feed the GPU, 0 to search in this process only (default 6)")
    ap.add_argument("-nr", "--no-refine", action="store_true", help="no fine check of the best optima")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    set_load(args.load)
    if not opencl.available():
        print("warning: no OpenCL GPU, the search will be very slow", file=sys.stderr)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = make_log()
    for n in _parse_sizes(args.sizes):
        state = optima_path(out, n)

        def publish(optima, n=n):
            """Write the level."""
            publish_level(out, n, optima, args.ratio, args.limit, args.at_least, log)

        if args.write_only and n > 3:
            publish(sorted(load_state(state).values(), key=lambda s: s["minimum"], reverse=True))
            continue
        if args.bruteforce and n > 3:
            publish(bruteforce(n, args.minutes * 60, state, ratio=args.ratio, log=log, workers=args.workers,
                               floor=args.floor))
            continue
        optima = search(n, args.minutes * 60, state=state, seed=args.seed, log=log, workers=args.workers,
                        refine=not args.no_refine, on_better=publish)
        if args.write_only or n <= 3 or not (out / f"cvf{n:02d}").is_dir():
            publish(optima)
    return 0


if __name__ == "__main__":
    sys.exit(main())
