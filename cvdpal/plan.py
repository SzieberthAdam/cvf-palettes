"""The state of the whole CVF collection, and a working time spread over it.

    python -m cvdpal.plan status [SIZES]
    python -m cvdpal.plan auto 5h [SIZES] [-s 20] [-w 6]
    python -m cvdpal.plan auto 07:00 [SIZES]

``status`` lists every size: how it was searched (exact, proven, a proof under way with its share done, or local
search only), its best quality, the work done so far and the number of all its palettes.

``auto`` runs the local search for a given time (``5h``, ``90m``) or until a time of day (``07:00``), in slices of
a few minutes, and gives each slice to the size that needs it most.
Every size of the local search gets a weight, the number of digits of its palette count (``log10``), so that the
large sizes, whose space is the least explored, get the most time.
The next slice goes to the size whose time so far is smallest beside its weight.
The time so far is the minutes of local search saved with the optima (``cvf.COUNTS``), summed over every run, so a
new ``auto`` continues the spread of the last ones instead of starting again with the largest size.
A slice that raises the best palette of its size makes that size's weight half as large again, a slice that does not
lowers it by a tenth (to no less than a quarter of where it started), so the time moves to where it still pays.
Sizes that are exact, proven or under proof are left out unless named.
Ctrl+C stops the slice running and the plan; everything found so far is saved.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import re
import sys
import time

from . import cvf

#: The weight of a size, after improvements and idle slices, stays within these multiples of where it started.
WEIGHT_MIN, WEIGHT_UP, WEIGHT_DOWN = 0.25, 1.5, 0.9


# --------------------------------------------------------------------------
# State


def spaces(sizes) -> dict[int, int]:
    """How many palettes of each size there are: one colour from each free grey level, black and white fixed."""
    import numpy as np
    from . import grayscale

    counts = np.bincount(cvf.all_grays().ravel().astype(np.int64), minlength=256)
    return {n: math.prod(int(counts[g]) for g in grayscale.optimal_palette(n)[1:-1]) for n in sizes}


def size_state(out: pathlib.Path, n: int) -> dict:
    """kind (exact, proven, proving, local or new), best, progress of a proof, and the work saved (``cvf.COUNTS``)."""
    bfp = out / f"cvf{n:02d}.bruteforce.json"
    if n <= 3:
        return {"kind": "exact"}
    data, optima = cvf._read(cvf.optima_path(out, n))
    if not optima:
        return {"kind": "new"}
    st = {"kind": "local", "best": max(o["minimum"] for o in optima), "optima": len(optima),
          **{k: data[k] for k in cvf.COUNTS if k in data}}
    top = max(optima, key=lambda o: o["minimum"])
    st["refined"] = bool(top.get("refined") or top.get("bruteforce"))
    if bfp.exists():
        b = json.loads(bfp.read_text(encoding="utf-8"))
        if b.get("complete"):
            st["kind"] = "proven"
        else:
            st["kind"] = "proving"
            st["progress"] = len(b["done"]) / math.ceil(b["colours"] / b["task"])
    return st


def _sizes(spec: str | None, out: pathlib.Path) -> list[int]:
    if spec:
        return cvf._parse_sizes(spec)
    found = sorted(int(m[1]) for f in out.glob("cvf??.optima.*") if (m := re.match(r"cvf(\d\d)\.optima\.(npz|json)$", f.name)))
    return sorted({2, 3, *found})


def status(out: pathlib.Path, sizes: list[int], show=print) -> None:
    space = spaces(sizes)
    show(f"{'Size':5}  {'Search':12}  {'Best':>9}  {'Runs':>9}  {'Polished':>8}  {'Optima':>7}  {'Palettes':>9}")
    for n in sizes:
        st = size_state(out, n)
        kind = st["kind"]
        if kind == "proving":
            kind = f"proof {100 * st['progress']:.1f} %"
        elif kind == "local":
            kind = "local" + (", fine" if st.get("refined") else "")
        best = f"{st['best']:.3f}" if "best" in st else ""
        runs = f"{st['runs']:,}" if "runs" in st else ("" if n <= 3 else "?")
        pol = f"{st['polished']:,}" if "polished" in st else ("" if n <= 3 else "?")
        opt = f"{st['optima']:,}" if "optima" in st else ""
        show(f"CVF{n:02d}  {kind:12}  {best:>9}  {runs:>9}  {pol:>8}  {opt:>7}  {space[n]:>9.2e}")
    show("Runs: local searches, one per start; ? = searched before they were counted.  "
         "Palettes: all palettes of the size.")


# --------------------------------------------------------------------------
# A working time spread over the sizes


def deadline(spec: str, now: float | None = None) -> float:
    """``5h``, ``90m``, ``1h30m`` or ``07:00`` (the next such time of day) as a ``time.time()``."""
    now = time.time() if now is None else now
    if m := re.fullmatch(r"(\d{1,2}):(\d\d)", spec):
        t = dt.datetime.fromtimestamp(now).replace(hour=int(m[1]), minute=int(m[2]), second=0, microsecond=0)
        if t.timestamp() <= now:
            t += dt.timedelta(days=1)
        return t.timestamp()
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?", spec)
    if not m or not (m[1] or m[2]):
        raise SystemExit(f"working time: {spec!r} is not like 5h, 90m, 1h30m or 07:00")
    return now + 3600 * float(m[1] or 0) + 60 * float(m[2] or 0)


def choose(weights: dict[int, float], spent: dict[int, float]) -> int:
    """The size whose time so far is the smallest beside its weight; of equal ones the larger size."""
    return min(weights, key=lambda n: (spent[n] / weights[n], -n))


def auto(out: pathlib.Path, sizes: list[int], until: float, slice_minutes=20.0, workers=6, ratio=0.9,
         limit=cvf.ASSORTMENT, at_least=cvf.ASSORTMENT_MIN, log=print) -> dict:
    """Local search on ``sizes`` until ``until``; returns, per size, the minutes spent and the best before and after."""
    space = spaces(sizes)
    base = {n: math.log10(space[n]) for n in sizes}
    weights = dict(base)
    spent = {n: float(size_state(out, n).get("minutes", 0.0)) for n in sizes}  # every run so far
    spent0 = dict(spent)
    best0 = {n: size_state(out, n).get("best", 0.0) for n in sizes}
    best = dict(best0)
    log(f"plan: {', '.join(f'CVF{n:02d}' for n in sizes)} until "
        f"{dt.datetime.fromtimestamp(until):%Y-%m-%d %H:%M}, slices of {slice_minutes:g} min")
    while not cvf.STOPPED:
        left = until - time.time()
        if left < 60:
            break
        n = choose(weights, spent)
        seconds = min(slice_minutes * 60, left)
        log(f"plan: CVF{n:02d} for {seconds / 60:.0f} min (weight {weights[n]:.1f}, "
            f"{spent[n]:.0f} min so far, {left / 3600:.1f} h left)")
        t = time.time()

        def publish(optima, n=n):
            cvf.publish_level(out, n, optima, ratio, limit, at_least, log)

        optima = cvf.search(n, seconds, state=cvf.optima_path(out, n), log=log, workers=workers,
                            on_better=publish)
        spent[n] += (time.time() - t) / 60
        top = optima[0]["minimum"] if optima else 0.0
        if top > best[n] + 1e-9:
            weights[n] *= WEIGHT_UP
            log(f"plan: CVF{n:02d} rose from {best[n]:.6f} to {top:.6f}")
        else:
            weights[n] = max(WEIGHT_MIN * base[n], WEIGHT_DOWN * weights[n])
        best[n] = max(best[n], top)
    if cvf.STOPPED:
        log("plan: stopped by Ctrl+C")
    for n in sizes:
        if spent[n] > spent0[n]:
            log(f"plan: CVF{n:02d}  {spent[n] - spent0[n]:6.0f} min  best {best0[n]:.6f} -> {best[n]:.6f}")
    return {n: {"minutes": spent[n] - spent0[n], "before": best0[n], "after": best[n]} for n in sizes}


# --------------------------------------------------------------------------


def main(argv=None) -> int:
    """The state of the CVF collection, and a working time spread over it."""
    ap = argparse.ArgumentParser(prog="python -m cvdpal.plan", description=main.__doc__)
    ap.add_argument("-o", "--out", default="data/cvf", help="the CVF folder (default: data/cvf)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("status", help="how far each size has got")
    sp.add_argument("sizes", nargs="?", help="e.g. 4-16 (default: every size)")
    ap_auto = sub.add_parser("auto", help="local search for a working time, spread over the sizes")
    ap_auto.add_argument("time", help="how long (5h, 90m, 1h30m) or until when (07:00)")
    ap_auto.add_argument("sizes", nargs="?",
                         help="e.g. 7-16 (default: every size with a local search only, not exact, proven or under proof)")
    ap_auto.add_argument("-s", "--slice", type=float, default=20.0, help="minutes per slice (default 20)")
    ap_auto.add_argument("-w", "--workers", type=int, default=6, help="processes that feed the GPU (default 6)")
    ap_auto.add_argument("-ld", "--load", type=float, default=100,
                         help="percent of the time to compute, e.g. 50 for a cooler and quieter machine (default 100)")
    ap_auto.add_argument("-r", "--ratio", type=float, default=0.9, help="assortment: fraction of the best (default 0.9)")
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    log = cvf.make_log()
    if args.cmd == "status":
        status(out, _sizes(args.sizes, out))
        return 0
    until = deadline(args.time)
    cvf.set_load(args.load)
    sizes = _sizes(args.sizes, out)
    if not args.sizes:
        sizes = [n for n in sizes if size_state(out, n)["kind"] == "local"]
    sizes = [n for n in sizes if n > 3]
    if not sizes:
        raise SystemExit("plan: no size to search")
    auto(out, sizes, until, args.slice, args.workers, args.ratio, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
