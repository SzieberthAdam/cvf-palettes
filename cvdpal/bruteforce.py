"""Exhaustive max-min palette search for a chosen set of colour visions.

Two problems are solved exactly:

* ``search_subset``: choose ``n`` colours from one palette.
* ``search_product``: choose one colour from each of ``n`` palettes.

The quality of a palette is the smallest CIEDE2000 difference over all its
colour pairs and all the requested visions.  The search returns every
palette whose quality is at least ``ratio`` times the best one (``ratio=1``
returns the optimum and its ties), ranked by the key of ``palette_key``.

Method
------
1. The CIELAB view of every candidate is computed once per vision, and the
   pairwise differences once per pair: ``D[i, j]`` is the smallest dE2000 of
   the pair over the visions.  The search itself only reads ``D``.
2. Depth-first search with forward checking: after each choice, every
   remaining candidate list is filtered to the colours that still keep all
   differences above the threshold.  A branch dies as soon as a list runs
   empty (or, for ``search_subset``, too short).
3. The threshold is ``ratio`` times the best quality found so far, so it
   rises during the search.  Greedy palettes improved by local search give
   the starting value.
4. About 4000 branches of equal size run in random order in parallel
   processes that share ``D`` through shared memory and the best value
   through a shared double.  The random order makes the finished share a
   fair sample, which gives an honest estimate of the time left.
5. ``D`` is stored as float32 and the search keeps a small safety margin.
   The final qualities and the ranking are recomputed in float64.

The search is exhaustive: pruning only drops branches that provably cannot
reach the threshold, so no local optimum can trap it.  Long runs can be
checkpointed per branch and resumed.  Memory is guarded: ``D`` must fit in
the free memory, and the palettes kept are limited to ``max_results``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import color, cvd, opencl

__all__ = [
    "VISION_CODES",
    "parse_visions",
    "Result",
    "Progress",
    "format_progress",
    "vision_labs",
    "min_delta_e",
    "palette_key",
    "search_subset",
    "search_product",
    "report",
]

# One-letter codes for the visions, e.g. "pda" = protanopia, deuteranopia, achromatopsia.
VISION_CODES = {
    "n": "normal",
    "p": "protanopia",
    "d": "deuteranopia",
    "t": "tritanopia",
    "a": "achromatopsia",
}


def parse_visions(spec) -> tuple:
    """Visions from full names and/or letter codes, in ``cvd.VISIONS`` order.

    ``spec`` is a string or an iterable of strings.  Each string is a full
    vision name (``"protanopia"``) or a run of letter codes (``"pda"``).
    """
    tokens = [spec] if isinstance(spec, str) else list(spec)
    chosen = set()
    for tok in tokens:
        if tok in cvd.VISIONS:
            chosen.add(tok)
            continue
        bad = [ch for ch in tok if ch not in VISION_CODES]
        if bad or not tok:
            raise ValueError(f"unknown vision {tok!r}; use names or letters from "
                             f"{''.join(VISION_CODES)} ({', '.join(f'{k}={v}' for k, v in VISION_CODES.items())})")
        chosen.update(VISION_CODES[ch] for ch in tok)
    return tuple(v for v in cvd.VISIONS if v in chosen)


# float32 storage of D: absolute rounding error below 1e-5 for dE <= 100.
_MARGIN = 1e-4

# Tables at least this large (vision-pairs) go to the GPU when there is one.
_GPU_MIN_PAIRS = 1_000_000


# --------------------------------------------------------------------------
# Colour differences


def vision_labs(colors, visions, **sim) -> np.ndarray:
    """CIELAB of ``colors`` in each vision, shape ``(len(visions), n, 3)``.

    ``sim`` is passed to ``cvd.vision_lab`` (e.g. ``clip``).
    """
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    return np.stack([cvd.vision_lab(colors, v, **sim) for v in visions])


def min_delta_e(labs_a, labs_b, out_dtype=np.float32, chunk_elems: int = 1 << 19,
                out: np.ndarray | None = None) -> np.ndarray:
    """Smallest dE2000 over the visions for every pair, shape ``(na, nb)``.

    ``labs_a`` and ``labs_b`` come from ``vision_labs`` with the same visions.
    Works in row chunks to bound memory.  ``out``, if given, receives the result.

    A float32 table of at least ``_GPU_MIN_PAIRS`` vision-pairs is computed on
    the GPU when OpenCL is available (see ``cvdpal.opencl``).
    """
    nv, na, _ = labs_a.shape
    nb = labs_b.shape[1]
    if out is None:
        out = np.empty((na, nb), dtype=out_dtype)
    if (out.dtype == np.float32 and out.flags.c_contiguous and nv * na * nb >= _GPU_MIN_PAIRS
            and opencl.available()):
        return opencl.min_delta_e(labs_a, labs_b, out=out)
    rows = max(1, chunk_elems // max(1, nb))
    for s in range(0, na, rows):
        e = min(na, s + rows)
        d = None
        for v in range(nv):
            dv = color.delta_e_2000(labs_a[v, s:e, None, :], labs_b[v, None, :, :])
            d = dv if d is None else np.minimum(d, dv)
        out[s:e] = d
    return out


def _pair_index(n):
    return np.triu_indices(n, 1)


def palette_key(labs_pal: np.ndarray) -> np.ndarray:
    """Ranking key rows for palettes, larger is better (compare lexicographically).

    ``labs_pal`` has shape ``(k, V, n, 3)``: ``k`` palettes of ``n`` colours in
    ``V`` visions.  Each key row is the concatenation of

    1. the per-vision minima, ascending;
    2. the per-pair minima over the visions, ascending;
    3. all pairwise differences, ascending.

    The first entry is the palette's quality.  Ranking by the ascending
    per-vision minima puts the weakest vision first, then the next weakest,
    and so on.
    """
    k, nv, n, _ = labs_pal.shape
    i, j = _pair_index(n)
    de = color.delta_e_2000(labs_pal[:, :, i, :], labs_pal[:, :, j, :])  # (k, V, P)
    vmin = np.sort(de.min(axis=2), axis=1)
    pmin = np.sort(de.min(axis=1), axis=1)
    alld = np.sort(de.reshape(k, -1), axis=1)
    return np.concatenate([vmin, pmin, alld], axis=1)


@dataclasses.dataclass(frozen=True)
class Result:
    """One palette found by a search."""

    colors: np.ndarray  # (n, 3) uint8
    indices: tuple  # subset: positions in the palette; product: position in each list
    minimum: float  # smallest dE2000 over all pairs and visions
    vision_minima: dict  # vision -> smallest dE2000 of the palette in that vision


# --------------------------------------------------------------------------
# Shared memory for D


class _Packed:
    """Several float32 arrays packed into one buffer (optionally shared)."""

    def __init__(self, shapes: dict, shared: bool):
        self.layout = {}
        off = 0
        for name, shp in shapes.items():
            self.layout[name] = (off, tuple(shp))
            off += math.prod(shp)
        self.size = max(off, 1)
        self.shm = None
        if shared:
            from multiprocessing import shared_memory  # noqa: PLC0415

            self.shm = shared_memory.SharedMemory(create=True, size=self.size * 4)
            buf = np.ndarray((self.size,), dtype=np.float32, buffer=self.shm.buf)
        else:
            buf = np.empty(self.size, dtype=np.float32)
        self.buf = buf
        self.views = _views(buf, self.layout)

    def spec(self):
        return (self.shm.name if self.shm else None, self.size, self.layout)

    def close(self):
        if self.shm is not None:
            del self.buf, self.views
            self.shm.close()
            self.shm.unlink()


def _views(buf, layout):
    return {name: buf[o : o + math.prod(shp)].reshape(shp) for name, (o, shp) in layout.items()}


# --------------------------------------------------------------------------
# Worker state and depth-first search

_W = {}


def _init_worker(spec, mode, n, ratio, floor, best, cut, limit, sizes=None, deadline=None):
    from multiprocessing import shared_memory  # noqa: PLC0415

    name, size, layout = spec
    shm = shared_memory.SharedMemory(name=name)
    _W["shm"] = shm  # keep the mapping alive
    buf = np.ndarray((size,), dtype=np.float32, buffer=shm.buf)
    _set_state(_views(buf, layout), mode, n, ratio, floor, best, cut, limit, sizes, deadline)


def _set_state(views, mode, n, ratio, floor, best, cut, limit, sizes=None, deadline=None):
    _W.update(views=views, mode=mode, n=n, ratio=ratio, floor=floor, limit=limit, sizes=sizes,
              deadline=deadline)
    for key, val in (("best", best), ("cut", cut)):
        if hasattr(val, "get_obj"):
            _W[key] = (val.get_obj(), val.get_lock())
        else:
            _W[key] = (val, None)


class _Timeout(Exception):
    """The deadline of the search has passed (``time.time()``)."""


def _check_deadline():
    d = _W.get("deadline")
    if d is not None and time.time() > d:
        raise _Timeout


def _thr():
    """Current pruning threshold.

    ``cut`` is raised when more palettes reach the threshold than
    ``max_results``: every palette at or below it has been dropped.
    """
    return max(max(_W["ratio"] * _W["best"][0].value, _W["floor"]) - _MARGIN, _W["cut"][0].value)


def _raise(key, v):
    raw, lock = _W[key]
    if v > raw.value:
        if lock is None:
            raw.value = v
        else:
            with lock:
                if v > raw.value:
                    raw.value = v


def _rows(out):
    return sum(len(last) for _, last, _ in out)


def _truncate(out, limit):
    """Keep at most ``limit`` palettes of ``out``; returns (kept, cut).

    Every dropped palette has quality <= cut, every kept one > cut.
    """
    s = np.concatenate([mins for _, _, mins in out])
    cut = float(np.partition(s, len(s) - limit - 1)[len(s) - limit - 1])
    return [(p, l[m > cut], m[m > cut]) for p, l, m in out if (m > cut).any()], cut


def _record(prefix, last, mins, out):
    """Store complete palettes ``prefix + (last[i],)`` that pass the threshold."""
    keep = mins >= _thr()
    if keep.any():
        last, mins = last[keep], mins[keep]
        out.append((prefix, last.astype(np.int32), mins.astype(np.float32)))
        _raise("best", float(mins.max()))
        _W["rows"] += len(last)
        if _W["rows"] > 2 * _W["limit"]:
            thr = _thr()
            out[:] = [(p, l[m >= thr], m[m >= thr]) for p, l, m in out if (m >= thr).any()]
            if _rows(out) > _W["limit"]:
                out[:], cut = _truncate(out, _W["limit"])
                _raise("cut", cut)
            _W["rows"] = _rows(out)


def _dfs_subset(chosen, m, cand, cm, out, lo=0, hi=None):
    """Extend ``chosen`` with candidates; ``lo:hi`` limits this level's choices."""
    D = _W["views"]["D"]
    need = _W["n"] - len(chosen)
    if need == 1:
        cand, cm = cand[lo:hi], cm[lo:hi]
        keep = cm >= _thr()
        _record(tuple(chosen), cand[keep], np.minimum(m, cm[keep]), out)
        return
    stop = len(cand) - need + 1
    for k in range(lo, stop if hi is None else min(hi, stop)):
        _check_deadline()
        thr = _thr()
        mk = min(m, float(cm[k]))
        if mk < thr:
            continue
        c = int(cand[k])
        rest = cand[k + 1 :]
        rcm = np.minimum(cm[k + 1 :], D[c, rest])
        keep = rcm >= thr
        if np.count_nonzero(keep) < need - 1:
            continue
        chosen.append(c)
        _dfs_subset(chosen, mk, rest[keep], rcm[keep], out)
        chosen.pop()


def _block(a, b, c, cols):
    """D between colour ``c`` of list ``a`` and colours ``cols`` of list ``b``."""
    v = _W["views"]
    return v[f"{a}:{b}"][c, cols] if a < b else v[f"{b}:{a}"][cols, c]


def _dfs_product(chosen, m, domains, out):
    # Dynamic ordering: branch on the list with the fewest candidates left.
    a = min(domains, key=lambda k: len(domains[k][0]))
    cand, cm = domains.pop(a)
    try:
        if not domains:
            order = sorted(chosen)
            prefix = tuple((lst, chosen[lst]) for lst in order) + ((a, None),)
            _record(prefix, cand, np.minimum(m, cm), out)
            return
        for k in range(len(cand)):
            _check_deadline()
            thr = _thr()
            mk = min(m, float(cm[k]))
            if mk < thr:
                continue
            c = int(cand[k])
            new = {}
            for b, (bc, bcm) in domains.items():
                ncm = np.minimum(bcm, _block(a, b, c, bc))
                keep = ncm >= thr
                if not keep.any():
                    break
                new[b] = (bc[keep], ncm[keep])
            else:
                chosen[a] = c
                _dfs_product(chosen, mk, new, out)
                del chosen[a]
    finally:
        domains[a] = (cand, cm)


def _run_task(task):
    """Run one branch; returns (task, stored palettes, seconds, complete).

    A branch stopped by the deadline is not complete: its palettes are
    valid, but the branch may hold better ones.
    """
    t0 = time.perf_counter()
    out = []
    _W["rows"] = 0
    try:
        _search_task(task, out)
        complete = True
    except _Timeout:
        complete = False
    thr = _thr()
    out = [(p, l[s >= thr], s[s >= thr]) for p, l, s in out if (s >= thr).any()]
    return task, out, time.perf_counter() - t0, complete


def _search_task(task, out):
    _check_deadline()
    if _W["mode"] == "subset":
        # Branch: the colours of ``prefix``, then the next colour among
        # positions lo:hi of the colours after the last one in ``prefix``.
        D = _W["views"]["D"]
        prefix, lo, hi = task
        start = prefix[-1] + 1 if prefix else 0
        rest = np.arange(start, D.shape[0])
        m, cm = float("inf"), np.full(len(rest), np.inf, dtype=np.float32)
        for x, p in enumerate(prefix):
            for q in prefix[x + 1 :]:
                m = min(m, float(D[p, q]))
            cm = np.minimum(cm, D[p, rest])
        if m >= _thr():
            _dfs_subset(list(prefix), m, rest, cm, out, lo, hi)
    else:
        # Branch: colour c of list a, and colours lo:hi of list b.
        a, c, b2, lo, hi = task
        sizes = _W["sizes"]
        thr = _thr()
        domains = {}
        for b in range(len(sizes)):
            if b == a:
                continue
            bc = np.arange(lo, hi) if b == b2 else np.arange(sizes[b])
            bcm = _block(a, b, c, bc)
            keep = bcm >= thr
            if not keep.any():
                return
            domains[b] = (bc[keep], bcm[keep])
        _dfs_product({a: c}, float("inf"), domains, out)


# --------------------------------------------------------------------------
# Starting value: greedy palettes improved by local search
#
# The exhaustive search prunes with ratio x (best so far), so a good starting
# value makes it faster and its cost more even, which keeps the time
# estimate honest.  Random restarts of a greedy palette are improved by
# replacing one colour at a time with the best colour for that place.


def _improve(get_row, n, chosen, rows=None):
    """Replace one colour at a time while that raises the minimum.

    ``get_row(k, i)`` returns D between the colour at place ``i`` of the
    palette and every candidate for place ``k`` (a 1-D array).
    """
    while True:
        cur = min(float(get_row(i, j)[chosen[i]]) for j in range(n) for i in range(n) if i != j)
        best_val, best_move = cur, None
        for k in range(n):
            others = [i for i in range(n) if i != k]
            base = min((float(get_row(i, j)[chosen[i]]) for j in others for i in others if i != j),
                       default=math.inf)
            score = np.min(np.stack([get_row(k, i) for i in others]), axis=0)
            if rows is not None:
                score = score.copy()
                score[[chosen[i] for i in others]] = -np.inf  # subset: no repeats
            c = int(np.argmax(score))
            val = min(base, float(score[c]))
            if val > best_val + 1e-9:
                best_val, best_move = val, (k, c)
        if best_move is None:
            return cur, chosen
        chosen[best_move[0]] = best_move[1]


def _start_subset(D, n, restarts=64, seed=0):
    rng = np.random.default_rng(seed)
    m = len(D)
    best = -math.inf
    get_row = lambda k, i: D[chosen[i]]  # noqa: E731
    first = int(np.argmax(np.max(D, axis=1)))
    others = rng.permutation(np.delete(np.arange(m), first))[: restarts - 1]
    firsts = [first] + [int(x) for x in others]
    for first in firsts:
        chosen = [int(first)]
        cm = D[first].copy()
        cm[first] = -np.inf
        while len(chosen) < n:
            k = int(np.argmax(cm))
            chosen.append(k)
            cm = np.minimum(cm, D[k])
            cm[chosen] = -np.inf
        val, chosen = _improve(get_row, n, chosen, rows=True)
        best = max(best, val)
    return best


def _start_product(blocks, sizes, restarts=64, seed=0):
    rng = np.random.default_rng(seed)
    n = len(sizes)
    get = lambda a, b: blocks[f"{a}:{b}"] if a < b else blocks[f"{b}:{a}"].T  # noqa: E731
    get_row = lambda k, i: get(i, k)[chosen[i]]  # noqa: E731
    best = -math.inf
    order = sorted(range(n), key=lambda k: sizes[k])
    first = order[0]
    for c0 in rng.permutation(sizes[first])[:restarts]:
        chosen = [0] * n
        chosen[first] = int(c0)
        placed = [first]
        for b in order[1:]:
            cm = np.min(np.stack([get(a, b)[chosen[a]] for a in placed]), axis=0)
            chosen[b] = int(np.argmax(cm))
            placed.append(b)
        val, chosen = _improve(get_row, n, chosen)
        best = max(best, val)
    return best


# --------------------------------------------------------------------------
# Driver


def _signature(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(pickle.dumps(p, protocol=4) if not isinstance(p, np.ndarray) else p.tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------
# Memory


_MEMORY_FRACTION = 0.7  # use at most this share of the free physical memory
_CHUNK_BYTES_PER_CELL = 300  # measured peak of the chunked dE computation: about 281
_SPARE = 64 << 20  # bytes kept for the results and the rest


def _available_memory():
    """Free physical memory in bytes, or None if it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes  # noqa: PLC0415

            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (f, ctypes.c_ulonglong) for f in ("total", "avail", "total_page", "avail_page",
                                                      "total_virt", "avail_virt", "avail_ext")]

            st = _Status()
            st.dwLength = ctypes.sizeof(_Status)
            return int(st.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return None


def _gb(nbytes):
    return f"{nbytes / 2**30:.1f} GB" if nbytes >= 2**30 else f"{nbytes / 2**20:.1f} MB"


def _check_memory(nbytes, hint, cells=None):
    """Refuse a difference table that would not fit in the free memory."""
    avail = _available_memory()
    work = _CHUNK_BYTES_PER_CELL * min(1 << 19, nbytes // 4 if cells is None else cells)
    if avail is not None and nbytes + work + _SPARE > _MEMORY_FRACTION * avail:
        raise MemoryError(f"the difference table needs {_gb(nbytes)}, but only {_gb(avail)} "
                          f"of memory is free; {hint}")


# --------------------------------------------------------------------------
# Progress


@dataclasses.dataclass(frozen=True)
class Progress:
    """State of a running search, passed to a ``progress`` callback."""

    done: int  # finished branches
    total: int  # all branches
    fraction: float  # finished share of the search space (by size, not by count)
    elapsed: float  # seconds since the start (or the resume)
    remaining: float | None  # estimated seconds left, None while unknown
    best: float  # best quality found so far
    kept: int  # palettes kept so far (at or above the current threshold)


def _fmt_time(sec):
    if sec is None:
        return "?"
    sec = int(round(sec))
    d, sec = divmod(sec, 86400)
    h, sec = divmod(sec, 3600)
    m, sec = divmod(sec, 60)
    return (f"{d}d " if d else "") + f"{h}:{m:02d}:{sec:02d}"


def format_progress(p: Progress) -> str:
    return (f"{100 * p.fraction:5.1f}%  {p.done}/{p.total} branches  best {p.best:.4f}  "
            f"kept {p.kept}  elapsed {_fmt_time(p.elapsed)}  left ~{_fmt_time(p.remaining)}")


def stamp(msg: str) -> str:
    """``msg`` with the local date and time in front, for log lines."""
    return f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"


class _Reporter:
    """Prints progress to stderr, or passes it to a callback.

    On a terminal the line is refreshed every 2 s; when stderr goes to a file
    a new line is written every minute.
    """

    def __init__(self, progress):
        self.callback = progress if callable(progress) else None
        self.on = bool(progress)
        tty = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
        self.tty = tty and self.callback is None
        self.interval = 2.0 if (self.tty or self.callback) else 60.0
        self.last = -math.inf

    def log(self, msg):
        if self.on and self.callback is None:
            print(stamp(msg), file=sys.stderr, flush=True)

    def update(self, p: Progress, final=False):
        if not self.on:
            return
        now = time.monotonic()
        if not final and now - self.last < self.interval:
            return
        self.last = now
        if self.callback:
            self.callback(p)
        elif self.tty:
            print("\r" + stamp(format_progress(p)), end="\n" if final else "", file=sys.stderr, flush=True)
        else:
            print(stamp(format_progress(p)), file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Driver


def _drive(mode, packed, tasks, weights, n, ratio, floor, best0, workers, checkpoint, sig,
           reporter, limit, sizes=None, deadline=None):
    import multiprocessing as mp  # noqa: PLC0415

    wmap = dict(zip(tasks, weights))
    total_w = float(sum(weights))
    done, stored, cut0 = set(), [], -math.inf
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as f:
            ck = pickle.load(f)
        if ck.get("signature") == sig:
            done, stored = ck["done"], ck["stored"]
            best0, cut0 = max(best0, ck["best"]), ck.get("cut", -math.inf)
            reporter.log(f"resumed: {len(done)}/{len(tasks)} branches done")
    # Random order: then the finished share of the search space is a fair
    # sample, and the time per unit of it predicts the time left.
    todo = [t for t in tasks if t not in done]
    todo = [todo[i] for i in np.random.default_rng(0).permutation(len(todo))]
    done_w = float(sum(wmap[t] for t in done))
    reporter.log(f"searching {len(tasks)} branches, starting value {best0:.4f}")

    t0 = last_save = time.monotonic()
    w_start = done_w  # already done before this run (resume)
    state = {"rows": _rows(stored)}

    def threshold(best, cut):
        return max(max(ratio * best.value, floor) - _MARGIN, cut.value)

    def save(best, cut):
        if checkpoint:
            tmp = checkpoint + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump({"signature": sig, "done": done, "stored": stored,
                             "best": best.value, "cut": cut.value}, f)
            os.replace(tmp, checkpoint)

    def snapshot(best, final=False):
        now = time.monotonic()
        remaining = None
        if final:
            remaining = 0.0
        elif done_w - w_start > 0.002 * total_w:
            # Wall time per unit of search space in this run.
            remaining = (now - t0) / (done_w - w_start) * (total_w - done_w)
        return Progress(done=len(done), total=len(tasks),
                        fraction=done_w / total_w if total_w else 1.0, elapsed=now - t0,
                        remaining=remaining, best=best.value, kept=state["rows"])

    def absorb(task, out, best, cut, lock, complete=True):
        nonlocal done_w, last_save
        if complete:  # a branch cut off by the deadline is done again on resume
            done.add(task)
            done_w += wmap[task]
        stored.extend(out)
        state["rows"] += _rows(out)
        now = time.monotonic()
        if state["rows"] > 2 * limit:
            thr = threshold(best, cut)
            stored[:] = [(p, l[s >= thr], s[s >= thr]) for p, l, s in stored if (s >= thr).any()]
            if _rows(stored) > limit:
                stored[:], c = _truncate(stored, limit)
                if lock is None:
                    cut.value = max(cut.value, c)
                else:
                    with lock:
                        cut.value = max(cut.value, c)
            state["rows"] = _rows(stored)
        reporter.update(snapshot(best))
        if now - last_save > 60:
            thr = threshold(best, cut)
            stored[:] = [(p, l[s >= thr], s[s >= thr]) for p, l, s in stored if (s >= thr).any()]
            state["rows"] = _rows(stored)
            save(best, cut)
            last_save = now

    # Start in this process.  Starting worker processes costs seconds on
    # Windows, so they are started only if the search is not over by then.
    best, cut = mp.RawValue("d", best0), mp.RawValue("d", cut0)
    _set_state(packed.views, mode, n, ratio, floor, best, cut, limit, sizes, deadline)
    k = 0
    late = lambda: deadline is not None and time.time() > deadline  # noqa: E731
    while k < len(todo) and not late() and (workers == 1 or time.monotonic() - t0 < _SOLO_SECONDS):
        t, out, _, complete = _run_task(todo[k])
        absorb(t, out, best, cut, None, complete)
        k += 1
    if k < len(todo) and not late():
        reporter.log(f"starting {workers} processes for the remaining {len(todo) - k} branches")
        ctx = mp.get_context("spawn")
        best, cut = ctx.Value("d", best.value), ctx.Value("d", cut.value)
        args = (packed.spec(), mode, n, ratio, floor, best, cut, limit, sizes, deadline)
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                                 initargs=args) as ex:
            futs = [ex.submit(_run_task, t) for t in todo[k:]]
            for fut in as_completed(futs):  # past the deadline, the branches return at once
                t, out, _, complete = fut.result()
                absorb(t, out, best, cut, cut.get_lock(), complete)
    best_v, cut_v = best.value, cut.value
    thr = max(ratio * best_v, floor) - _MARGIN
    stored[:] = [(p, l[s >= thr], s[s >= thr]) for p, l, s in stored if (s >= thr).any()]
    state["rows"] = _rows(stored)
    save(best, cut)
    if len(done) < len(tasks):
        reporter.log(f"stopped at the deadline: {len(done)}/{len(tasks)} branches done, "
                     f"{done_w / total_w:.1%} of the search")
    reporter.update(snapshot(best, final=len(done) == len(tasks)), final=True)
    if thr <= cut_v:
        raise OverflowError(f"more than {limit} palettes reach the threshold; "
                            "raise ratio, floor or max_results")
    return [(p, l) for p, l, _ in stored]


def _finish(idx, colors_of, labs_of, visions, ratio, floor, max_results):
    """Exact float64 evaluation, final threshold and ranking."""
    if len(idx) == 0:
        return []
    if len(idx) > max_results:
        raise OverflowError(f"{len(idx)} palettes above the threshold; raise ratio or max_results")
    keys = []
    for s in range(0, len(idx), 20000):
        keys.append(palette_key(labs_of(idx[s : s + 20000])))
    keys = np.concatenate(keys)
    q = keys[:, 0]
    best = q.max()
    ok = q >= max(ratio * best, floor)
    idx, keys = idx[ok], keys[ok]
    order = np.lexsort(keys.T[::-1])[::-1]
    nv = len(visions)
    res = []
    for r in order:
        labs = labs_of(idx[r : r + 1])[0]  # (V, n, 3)
        i, j = _pair_index(labs.shape[1])
        vm = color.delta_e_2000(labs[:, i], labs[:, j]).min(axis=1)
        res.append(Result(colors=colors_of(idx[r]), indices=tuple(int(x) for x in idx[r]),
                          minimum=float(keys[r, 0]),
                          vision_minima={visions[v]: float(vm[v]) for v in range(nv)}))
    return res


_SOLO_SECONDS = 1.0  # run this long in one process before starting the others
_TASKS = 4000  # about this many branches of equal size, so that the processes stay busy


def _subset_tasks(m, n):
    """Branches ``(prefix, lo, hi)`` of about equal size, largest-first order.

    A branch fixes the colours in ``prefix`` and takes the next colour from
    positions ``lo:hi`` of the colours after the last one in ``prefix``.  A
    position whose subtree alone is larger than the target size is split
    one level deeper.  Returns the branches and their sizes (palette counts).
    """
    target = max(1, math.comb(m, n) // _TASKS)
    tasks, weights = [], []

    def split(prefix, start):
        need = n - len(prefix)
        L = m - start
        lo, acc = None, 0

        def flush(hi):
            nonlocal lo, acc
            if lo is not None:
                tasks.append((prefix, lo, hi))
                weights.append(acc)
            lo, acc = None, 0

        for j in range(L - need + 1):
            w = math.comb(L - 1 - j, need - 1)
            if w > target and need > 1:
                flush(j)
                split(prefix + (start + j,), start + j + 1)
                continue
            if lo is None:
                lo = j
            acc += w
            if acc >= target:
                flush(j + 1)
        flush(L - need + 1)

    split((), 0)
    return tasks, weights


def _product_tasks(sizes):
    """(list a, colour, list b, colour range) branches over the two largest lists."""
    a, b = (int(x) for x in np.argsort(sizes)[::-1][:2])
    step = max(1, -(-sizes[a] * sizes[b] // _TASKS))
    tasks = [(a, c, b, lo, min(sizes[b], lo + step))
             for c in range(sizes[a]) for lo in range(0, sizes[b], step)]
    return tasks, [t[4] - t[3] for t in tasks]


def _workers(workers):
    return max(1, (os.cpu_count() or 1) if workers is None else workers)


def search_subset(colors, n: int, visions=cvd.VISIONS, ratio: float = 1.0, floor: float = 0.0,
                  workers: int | None = None, checkpoint: str | None = None,
                  progress=False, max_results: int = 100_000, deadline: float | None = None,
                  **sim) -> list[Result]:
    """Choose ``n`` of ``colors`` that are as distinguishable as possible.

    ``visions`` takes names or letter codes (see ``parse_visions``).
    ``progress`` is False, True (report to stderr) or a callable that
    receives ``Progress`` objects.

    Returns every ``n``-subset whose quality is at least ``ratio`` times the
    best quality and at least ``floor``, best first.  ``indices`` are
    ascending positions in ``colors``.  Raises ``OverflowError`` if more than
    ``max_results`` palettes qualify, and ``MemoryError`` up front if the
    difference table would not fit in the free memory.

    With ``deadline`` (a ``time.time()`` value) the search stops at that
    time and returns what it found so far: then the results are valid
    palettes, but not necessarily the best ones.  A checkpoint keeps the
    unfinished branches for the next run.
    """
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    visions = parse_visions(visions)
    m = len(colors)
    if not 2 <= n <= m:
        raise ValueError("need 2 <= n <= len(colors)")
    rep = _Reporter(progress)
    _check_memory(m * m * 4, "use fewer candidate colours")
    rep.log(f"{m} colours, {len(visions)} visions: computing the {_gb(m * m * 4)} difference table")
    labs = vision_labs(colors, visions, **sim)
    w = _workers(workers)
    packed = _Packed({"D": (m, m)}, shared=w > 1)
    try:
        D = packed.views["D"]
        min_delta_e(labs, labs, out=D)
        np.fill_diagonal(D, -np.inf)
        best0 = _start_subset(D, n)
        del D
        tasks, weights = _subset_tasks(m, n)
        sig = _signature("subset-v2", colors, n, visions, ratio, floor, sorted(sim.items()))
        stored = _drive("subset", packed, tasks, weights, n, ratio, floor, best0, w,
                        checkpoint, sig, rep, max_results, deadline=deadline)
    finally:
        packed.close()
    rep.log("ranking the results")
    idx = np.array([p + (int(x),) for p, last in stored for x in last], dtype=np.int64).reshape(-1, n)
    return _finish(idx, lambda r: colors[r], lambda R: labs[:, R].transpose(1, 0, 2, 3),
                   visions, ratio, floor, max_results)


def search_product(lists, visions=cvd.VISIONS, ratio: float = 1.0, floor: float = 0.0,
                   workers: int | None = None, checkpoint: str | None = None,
                   progress=False, max_results: int = 100_000, deadline: float | None = None,
                   **sim) -> list[Result]:
    """Choose one colour from each list so that they are as distinguishable as possible.

    Returns every combination whose quality is at least ``ratio`` times the
    best quality and at least ``floor``, best first.  Colours are in list
    order; ``indices[k]`` is the position of the colour in ``lists[k]``.
    The other parameters are as for ``search_subset``.
    """
    lists = [np.asarray(c, dtype=np.uint8).reshape(-1, 3) for c in lists]
    visions = parse_visions(visions)
    n = len(lists)
    if n < 2 or any(len(c) == 0 for c in lists):
        raise ValueError("need at least two non-empty lists")
    sizes = tuple(len(c) for c in lists)
    rep = _Reporter(progress)
    shapes = {f"{a}:{b}": (sizes[a], sizes[b]) for a in range(n) for b in range(a + 1, n)}
    nbytes = 4 * sum(math.prod(s) for s in shapes.values())
    _check_memory(nbytes, "use fewer colours per list")
    rep.log(f"{n} lists of {min(sizes)}-{max(sizes)} colours, {len(visions)} visions: "
            f"computing the {_gb(nbytes)} difference table")
    labs = [vision_labs(c, visions, **sim) for c in lists]
    w = _workers(workers)
    packed = _Packed(shapes, shared=w > 1)
    try:
        for key in shapes:
            a, b = (int(x) for x in key.split(":"))
            min_delta_e(labs[a], labs[b], out=packed.views[key])
        best0 = _start_product(packed.views, sizes)
        tasks, weights = _product_tasks(sizes)
        sig = _signature("product-v2", *lists, visions, ratio, floor, sorted(sim.items()))
        stored = _drive("product", packed, tasks, weights, n, ratio, floor, best0, w, checkpoint,
                        sig, rep, max_results, sizes, deadline)
    finally:
        packed.close()
    rep.log("ranking the results")
    rows = []
    for prefix, last in stored:
        base = np.empty(n, dtype=np.int64)
        lastlist = None
        for lst, c in prefix:
            if c is None:
                lastlist = lst
            else:
                base[lst] = c
        for x in last:
            r = base.copy()
            r[lastlist] = x
            rows.append(r)
    idx = np.array(rows, dtype=np.int64).reshape(-1, n)

    def labs_of(R):
        return np.stack([labs[k][:, R[:, k]] for k in range(n)], axis=2).transpose(1, 0, 2, 3)

    def colors_of(r):
        return np.stack([lists[k][r[k]] for k in range(n)])

    return _finish(idx, colors_of, labs_of, visions, ratio, floor, max_results)


# --------------------------------------------------------------------------
# Command line


def _read_colors(path):
    """The distinct colours of a palette file, in their order in the file.

    A PNG palette is usually enlarged (one block of pixels per colour), so
    its pixels are reduced to the distinct colours, read row by row.
    """
    from . import io  # noqa: PLC0415

    p = str(path).lower()
    if p.endswith(".pal"):
        cols = io.read_pal(path)
    elif p.endswith(".hex"):
        cols = io.read_hex(path)
    elif p.endswith(".png"):
        cols = io.read_png(path)
    else:
        raise ValueError(f"unknown palette format: {path}")
    cols = np.asarray(cols, dtype=np.uint8).reshape(-1, 3)
    _, first = np.unique(cols, axis=0, return_index=True)
    return cols[np.sort(first)]


def format_results(results, visions) -> str:
    """Plain-text table: rank, quality, per-vision minima, colours."""
    head = "rank  minimum  " + "  ".join(f"{v[:8]:>8s}" for v in visions) + "  colours"
    lines = [head]
    for r, res in enumerate(results, 1):
        vm = "  ".join(f"{res.vision_minima[v]:8.4f}" for v in visions)
        cols = " ".join(f"{c[0]:02X}{c[1]:02X}{c[2]:02X}" for c in res.colors)
        lines.append(f"{r:4d}  {res.minimum:7.4f}  {vm}  {cols}")
    return "\n".join(lines) + "\n"


def report(colors, optimised, rank: int = 1, show=("normal",), **sim) -> str:
    """Text report of one palette in the layout of the old ``sortall.py``.

    The visions in ``optimised`` are shown, and also those in ``show``
    (names or letter codes); the latter are put in parentheses and take no
    part in the per-pair minima.  The first table
    gives the colours as seen in each vision (8-bit, clipped), the second
    every colour pair, weakest first, with its dE2000 in each vision.
    Columns go from the weakest vision to the strongest, optimised ones
    first.  Markers: ``*`` the pair's minimum over the optimised visions,
    ``§`` the vision's minimum over the pairs, ``#`` both.
    """
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    optimised = parse_visions(optimised)
    show = parse_visions(show) if show else ()
    allv = tuple(v for v in cvd.VISIONS if v in optimised or v in show)
    labs = vision_labs(colors, allv, **sim)  # (V, n, 3)
    nc = len(colors)
    i, j = _pair_index(nc)
    de = color.delta_e_2000(labs[:, i], labs[:, j]).T  # (pairs, V)
    opt = np.array([v in optimised for v in allv])
    vmin = de.min(axis=0)
    order = sorted(range(len(allv)), key=lambda v: (not opt[v], vmin[v]))
    pmin = de[:, opt].min(axis=1)
    porder = np.argsort(pmin, kind="stable")

    names = [allv[v] if opt[v] else f"({allv[v]})" for v in order]
    rows = [f"C{a + 1} vs. C{b + 1}" for a, b in zip(i, j)]
    rw = max(len(r) for r in rows)
    cw = max(12, max(len(nm) for nm in names))
    sep = "   "
    val = lambda x: f"{x:>{cw}.6f}"  # noqa: E731
    pad = " " * rw + "   "
    tol = 5e-7

    head = sep.join(f"{nm:^{cw}}" for nm in names)
    rule = sep.join("=" * cw for _ in names)
    lines = [f"{f'[ {rank} ]':^{rw}}   " + " " * (cw - 7) + "color" + sep
             + head.replace(f"{'normal':^{cw}}", f"{'* normal *':^{cw}}"),
             pad + " " * (cw - 7) + "=====" + sep + rule]
    views = {v: cvd.vision_srgb8(colors, allv[v]) for v in order}
    for c in range(nc):
        hexes = sep.join(f"{'#%02x%02x%02x' % tuple(int(x) for x in views[v][c]):^{cw}}" for v in order)
        lines.append(pad + " " * (cw - 7) + f"{'C' + str(c + 1):^5}" + sep + hexes)
    lines += ["",
              pad + " " * (cw - 2) + sep + head,
              pad + " " * (cw - 2) + sep + rule,
              f"{'pairs':^{rw}}   " + f"{'lowest':>{cw - 2}}" + " --"
              + " --".join(val(vmin[v]) for v in order),
              "=" * rw + "   " + f"{'    | ':>{cw - 2}}" + sep + sep.join("-" * cw for _ in order)]
    for r in porder:
        cells = []
        for v in order:
            s = val(de[r, v])
            at_v = abs(de[r, v] - vmin[v]) < tol
            at_p = opt[v] and abs(de[r, v] - pmin[r]) < tol
            mark = "#" if at_v and at_p else "§" if at_v else "*" if at_p else None
            cells.append(mark + s[1:] if mark else s)
        lines.append(f"{rows[r]:<{rw}} | " + f"{pmin[r]:>{cw - 2}.6f}" + sep + sep.join(cells))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    """Exhaustive max-min palette search."""
    import argparse  # noqa: PLC0415
    import pathlib  # noqa: PLC0415

    from . import io  # noqa: PLC0415

    codes = ", ".join(f"{k}={v}" for k, v in VISION_CODES.items())
    ap = argparse.ArgumentParser(prog="python -m cvdpal.bruteforce", description=main.__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    sp = sub.add_parser("subset", aliases=["s"], help="choose N colours from one palette")
    sp.add_argument("palette", help=".pal, .hex or .png")
    sp.add_argument("n", type=int)
    pp = sub.add_parser("product", aliases=["p"],
                        help="choose one colour from each palette, in order")
    pp.add_argument("palettes", nargs="+", help=".pal, .hex or .png files")
    for p in (sp, pp):
        p.add_argument("-vi", "--visions", nargs="+", default=["npdta"], metavar="V",
                       help=f"visions to optimise for, names or letters ({codes}); default: all")
        p.add_argument("-ex", "--exclude", nargs="+", default=[], metavar="V",
                       help="visions to leave out, names or letters")
        p.add_argument("-r", "--ratio", type=float, default=1.0,
                       help="keep palettes at least this fraction of the best (default 1.0)")
        p.add_argument("-fl", "--floor", type=float, default=0.0,
                       help="keep palettes at least this good")
        p.add_argument("-w", "--workers", type=int, default=None,
                       help="processes (default: all CPUs)")
        p.add_argument("-cp", "--checkpoint", help="file to save progress to and resume from")
        p.add_argument("-mr", "--max-results", "--max_results", dest="max_results", type=int,
                       default=100_000, help="stop with an error above this many results "
                                             "(default 100000)")
        p.add_argument("-sh", "--show", nargs="+", default=["n"], metavar="V",
                       help="visions to show in the reports and images besides the optimised "
                            "ones, names or letters (default: n)")
        p.add_argument("-t", "--top", type=int, default=10,
                       help="output only the best this many palettes, 0 for all (default 10)")
        p.add_argument("-c", "--clip", action="store_true",
                       help="clip CVD simulations to the sRGB gamut")
        p.add_argument("-o", "--out", help="write the result table to this file")
        p.add_argument("-pd", "--palettes", dest="palette_dir", metavar="DIR",
                       help="also write each result as DIR/NNNN.pal/.hex/.png, a report "
                            "DIR/NNNN.txt and the palette in each shown colour vision "
                            "deficiency, DIR/VISION/NNNN.png")
    args = ap.parse_args(argv)
    args.mode = {"s": "subset", "p": "product"}.get(args.mode, args.mode)
    try:
        excluded = set(parse_visions(args.exclude)) if args.exclude else set()
        visions = [v for v in parse_visions(args.visions) if v not in excluded]
        shown = [v for v in cvd.VISIONS if v in visions or v in parse_visions(args.show)]
    except ValueError as e:
        ap.error(str(e))
    if not visions:
        ap.error("no vision left to optimise for")
    if args.top < 0:
        ap.error("--top must be 0 or more")
    common = dict(visions=visions, ratio=args.ratio, floor=args.floor, workers=args.workers,
                  checkpoint=args.checkpoint, progress=True, max_results=args.max_results,
                  clip=args.clip)
    try:
        if args.mode == "subset":
            res = search_subset(_read_colors(args.palette), args.n, **common)
        else:
            res = search_product([_read_colors(p) for p in args.palettes], **common)
    except (MemoryError, OverflowError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    found = len(res)
    if args.top:
        res = res[: args.top]
    text = format_results(res, visions)
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.palette_dir:
        d = pathlib.Path(args.palette_dir)
        d.mkdir(parents=True, exist_ok=True)
        width = max(4, len(str(len(res))))
        for r, x in enumerate(res, 1):
            stem = d / f"{r:0{width}d}"
            io.write_pal(stem.with_suffix(".pal"), x.colors)
            io.write_hex(stem.with_suffix(".hex"), x.colors)
            io.write_png(stem.with_suffix(".png"), x.colors, scale=32)
            stem.with_suffix(".txt").write_text(
                report(x.colors, visions, r, show=shown, clip=args.clip),
                encoding="utf-8", newline="\n")
            for v in shown:
                if v != "normal":
                    (d / v).mkdir(exist_ok=True)
                    io.write_png(d / v / f"{stem.name}.png", cvd.vision_srgb8(x.colors, v), scale=32)
    print(f"{found} palettes" + (f", the best {len(res)} written" if len(res) < found else ""),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
