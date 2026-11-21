"""CIEDE2000 on the GPU through OpenCL, called with ctypes.

The graphics driver brings ``OpenCL.dll`` (``libOpenCL.so.1`` on Linux) and
compiles the kernels when the program runs, so nothing has to be installed.

Two operations on colours seen in several visions (CIELAB arrays of shape
``(V, n, 3)``, as from ``bruteforce.vision_labs``):

* ``min_delta_e(labs_a, labs_b)``: the ``(na, nb)`` table of the smallest
  dE2000 over the visions, like ``bruteforce.min_delta_e``.
* ``row_stats(labs_a, labs_b, thr)``: for each colour of ``labs_a``, the
  largest of those values over ``labs_b`` and how many reach ``thr``.  It
  never builds the table, so it is limited by the GPU only.
* ``row_best(labs_a, labs_b, cap_b)``: for each colour of ``labs_a``, the
  largest ``min(value, cap_b[j])`` over the colours ``j`` of ``labs_b`` and
  that ``j``.  With ``cap_b`` the limits that other colours set, this is the
  best partner for every colour: the exact joint optimum of two choices.

Precision: the kernels compute in float32, with an error below 3e-5 dE.
Float32 alone is not enough where CIEDE2000 jumps: when the hue angles of
the two colours differ by 180 degrees, the mean hue flips to the other side
of the circle, and rounding can pick the wrong side, an error of up to 14
dE.  Pairs within 0.01 degree of that are recomputed in float64 from
float64 input, so the result matches ``color.delta_e_2000`` everywhere.

Long kernels make Windows reset the graphics driver (after about 2 s), so
the work is split into launches of a fraction of a second.

Set the environment variable ``CVDPAL_OPENCL=0`` to turn the GPU off.
"""

from __future__ import annotations

import ctypes as C
import os
import sys

import numpy as np

__all__ = ["available", "device_name", "min_delta_e", "row_stats", "row_best", "group_best", "Resident"]

_PAIRS_PER_LAUNCH = 1_500_000_000  # vision-pairs: about 0.25 s on a GTX 1660 Ti
_OUT_CELLS = 1 << 24  # cells of the table per launch (64 MB)
_ROW_WIDTH = 256  # columns per work item in row_stats

# --------------------------------------------------------------------------
# Kernels

_DE2000 = r"""
/* CIEDE2000 as color.delta_e_2000 (Sharma, Wu and Dalal 2005), in type REAL.
   *near is set when the hue angles differ by 180 degrees within 0.01. */
inline REAL NAME(REAL L1, REAL a1, REAL b1, REAL L2, REAL a2, REAL b2, int *near)
{
    const REAL DEG = (REAL)57.29577951308232, RAD = (REAL)0.017453292519943295;
    REAL cbar = (REAL)0.5 * (hypot(a1, b1) + hypot(a2, b2));
    REAL cbar7 = pown(cbar, 7);
    REAL g = (REAL)0.5 * ((REAL)1 - sqrt(cbar7 / (cbar7 + (REAL)6103515625.0)));
    REAL a1p = ((REAL)1 + g) * a1, a2p = ((REAL)1 + g) * a2;
    REAL c1p = hypot(a1p, b1), c2p = hypot(a2p, b2);
    REAL cprod = c1p * c2p;
    REAL h1p = (c1p == (REAL)0) ? (REAL)0 : atan2(b1, a1p) * DEG;
    if (h1p < (REAL)0) h1p += (REAL)360;
    REAL h2p = (c2p == (REAL)0) ? (REAL)0 : atan2(b2, a2p) * DEG;
    if (h2p < (REAL)0) h2p += (REAL)360;
    *near = (cprod != (REAL)0) && (fabs(fabs(h1p - h2p) - (REAL)180) < (REAL)0.01);
    REAL dL = L2 - L1, dC = c2p - c1p;
    REAL dh = h2p - h1p;
    if (dh > (REAL)180) dh -= (REAL)360; else if (dh < (REAL)-180) dh += (REAL)360;
    if (cprod == (REAL)0) dh = (REAL)0;
    REAL dH = (REAL)2 * sqrt(cprod) * sin((REAL)0.5 * dh * RAD);
    REAL Lbar = (REAL)0.5 * (L1 + L2), cbarp = (REAL)0.5 * (c1p + c2p);
    REAL hsum = h1p + h2p, hbar;
    if (cprod == (REAL)0) hbar = hsum;
    else if (fabs(h1p - h2p) > (REAL)180)
        hbar = (hsum < (REAL)360) ? (REAL)0.5 * (hsum + (REAL)360) : (REAL)0.5 * (hsum - (REAL)360);
    else hbar = (REAL)0.5 * hsum;
    REAL t = (REAL)1 - (REAL)0.17 * cos((hbar - (REAL)30) * RAD) + (REAL)0.24 * cos((REAL)2 * hbar * RAD)
             + (REAL)0.32 * cos(((REAL)3 * hbar + (REAL)6) * RAD) - (REAL)0.20 * cos(((REAL)4 * hbar - (REAL)63) * RAD);
    REAL q = (hbar - (REAL)275) / (REAL)25;
    REAL dtheta = (REAL)30 * exp(-q * q);
    REAL cbarp7 = pown(cbarp, 7);
    REAL rc = (REAL)2 * sqrt(cbarp7 / (cbarp7 + (REAL)6103515625.0));
    REAL l50 = (Lbar - (REAL)50) * (Lbar - (REAL)50);
    REAL sl = (REAL)1 + (REAL)0.015 * l50 / sqrt((REAL)20 + l50);
    REAL sc = (REAL)1 + (REAL)0.045 * cbarp;
    REAL sh = (REAL)1 + (REAL)0.015 * cbarp * t;
    REAL rt = -sin((REAL)2 * dtheta * RAD) * rc;
    REAL tl = dL / sl, tc = dC / sc, th = dH / sh;
    return sqrt(fmax(tl * tl + tc * tc + th * th + rt * tc * th, (REAL)0));
}
"""

_KERNELS = r"""
/* The smallest dE2000 over the visions between colour i of A and colour j of B.
   Labs are (L, a, b, 0); AD and BD hold the same colours in double. */
inline float pair_min(__global const float4 *A, __global const float4 *B,
                      __global const double4 *AD, __global const double4 *BD,
                      int i, int j, int na, int nb, int nv)
{
    float m = INFINITY;
    for (int v = 0; v < nv; v++) {
        float4 x = A[v * na + i], y = B[v * nb + j];
        int near;
        float d = de2000f(x.x, x.y, x.z, y.x, y.y, y.z, &near);
#if HAVE_FP64
        if (near) {
            double4 xd = AD[v * na + i], yd = BD[v * nb + j];
            d = (float)de2000d(xd.x, xd.y, xd.z, yd.x, yd.y, yd.z, &near);
        }
#endif
        m = fmin(m, d);
    }
    return m;
}

/* out[i - i0, j] for rows i0 .. i0 + rows - 1 */
__kernel void min_de(__global const float4 *A, __global const float4 *B,
                     __global const double4 *AD, __global const double4 *BD,
                     __global float *out, const int i0, const int rows,
                     const int na, const int nb, const int nv)
{
    int j = get_global_id(0), r = get_global_id(1);
    if (j >= nb || r >= rows) return;
    out[(size_t)r * nb + j] = pair_min(A, B, AD, BD, i0 + r, j, na, nb, nv);
}

/* For row i0 + r and columns c*W .. c*W+W-1: the largest value and how many reach thr. */
__kernel void row_stats(__global const float4 *A, __global const float4 *B,
                        __global const double4 *AD, __global const double4 *BD,
                        __global float *rmax, __global int *rcnt, const int i0, const int rows,
                        const int na, const int nb, const int nv, const int W, const float thr)
{
    int c = get_global_id(0), r = get_global_id(1), nc = get_global_size(0);
    if (r >= rows) return;
    int i = i0 + r;
    float best = -INFINITY;
    int cnt = 0;
    int j1 = min(nb, (c + 1) * W);
    for (int j = c * W; j < j1; j++) {
        float m = pair_min(A, B, AD, BD, i, j, na, nb, nv);
        best = fmax(best, m);
        cnt += (m >= thr);
    }
    rmax[(size_t)r * nc + c] = best;
    rcnt[(size_t)r * nc + c] = cnt;
}

/* Palette b has the colours O[b*G .. b*G+G-1].  For candidates c*W .. c*W+W-1 of A: the
   largest smallest-difference to the palette's colours, and that candidate. */
__kernel void group_best(__global const float4 *A, __global const float4 *O,
                         __global const double4 *AD, __global const double4 *OD,
                         __global float *gbest, __global int *garg, const int b0, const int nbp,
                         const int na, const int no, const int nv, const int G, const int W, const int nc)
{
    int c = get_global_id(0), r = get_global_id(1);
    if (r >= nbp || c >= nc) return;
    int b = b0 + r;
    float best = -INFINITY;
    int arg = -1;
    int j1 = min(na, (c + 1) * W);
    for (int j = c * W; j < j1; j++) {
        float m = INFINITY;
        for (int g = 0; g < G && m > best; g++)
            m = fmin(m, pair_min(A, O, AD, OD, j, b * G + g, na, no, nv));
        if (m > best) { best = m; arg = j; }
    }
    gbest[(size_t)r * nc + c] = best;
    garg[(size_t)r * nc + c] = arg;
}

/* For row i0 + r and columns c*W .. c*W+W-1: the largest min(value, capB[j]) and its column. */
__kernel void row_best(__global const float4 *A, __global const float4 *B,
                       __global const double4 *AD, __global const double4 *BD, __global const float *capB,
                       __global float *rbest, __global int *rarg, const int i0, const int rows,
                       const int na, const int nb, const int nv, const int W)
{
    int c = get_global_id(0), r = get_global_id(1), nc = get_global_size(0);
    if (r >= rows) return;
    int i = i0 + r;
    float best = -INFINITY;
    int arg = -1;
    int j1 = min(nb, (c + 1) * W);
    for (int j = c * W; j < j1; j++) {
        float cap = capB[j];
        if (cap <= best) continue;
        float m = fmin(pair_min(A, B, AD, BD, i, j, na, nb, nv), cap);
        if (m > best) { best = m; arg = j; }
    }
    rbest[(size_t)r * nc + c] = best;
    rarg[(size_t)r * nc + c] = arg;
}
"""

# --------------------------------------------------------------------------
# ctypes binding (OpenCL 1.2)

_P, _int, _uint, _size = C.c_void_p, C.c_int32, C.c_uint32, C.c_size_t
_GPU = 1 << 2
_MEM_READ_ONLY, _MEM_WRITE_ONLY, _MEM_COPY_HOST_PTR = 1 << 2, 1 << 1, 1 << 5
_DEVICE_NAME, _DEVICE_EXTENSIONS, _PROGRAM_BUILD_LOG = 0x102B, 0x1030, 0x1183


class _Device:
    """One GPU with the compiled kernels."""

    def __init__(self):
        lib = C.WinDLL("OpenCL.dll") if sys.platform == "win32" else C.CDLL("libOpenCL.so.1")

        def f(name, res, *args):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = res, list(args)
            return fn

        self.GetPlatformIDs = f("clGetPlatformIDs", _int, _uint, C.POINTER(_P), C.POINTER(_uint))
        self.GetDeviceIDs = f("clGetDeviceIDs", _int, _P, C.c_uint64, _uint, C.POINTER(_P), C.POINTER(_uint))
        self.GetDeviceInfo = f("clGetDeviceInfo", _int, _P, _uint, _size, _P, C.POINTER(_size))
        self.CreateContext = f("clCreateContext", _P, _P, _uint, C.POINTER(_P), _P, _P, C.POINTER(_int))
        self.CreateCommandQueue = f("clCreateCommandQueue", _P, _P, _P, C.c_uint64, C.POINTER(_int))
        self.CreateProgramWithSource = f("clCreateProgramWithSource", _P, _P, _uint, C.POINTER(C.c_char_p),
                                         C.POINTER(_size), C.POINTER(_int))
        self.BuildProgram = f("clBuildProgram", _int, _P, _uint, C.POINTER(_P), C.c_char_p, _P, _P)
        self.GetProgramBuildInfo = f("clGetProgramBuildInfo", _int, _P, _P, _uint, _size, _P, C.POINTER(_size))
        self.CreateKernel = f("clCreateKernel", _P, _P, C.c_char_p, C.POINTER(_int))
        self.CreateBuffer = f("clCreateBuffer", _P, _P, C.c_uint64, _size, _P, C.POINTER(_int))
        self.SetKernelArg = f("clSetKernelArg", _int, _P, _uint, _size, _P)
        self.EnqueueNDRangeKernel = f("clEnqueueNDRangeKernel", _int, _P, _P, _uint, C.POINTER(_size),
                                      C.POINTER(_size), C.POINTER(_size), _uint, _P, _P)
        self.EnqueueReadBuffer = f("clEnqueueReadBuffer", _int, _P, _P, _uint, _size, _size, _P, _uint, _P, _P)
        self.ReleaseMemObject = f("clReleaseMemObject", _int, _P)

        n = _uint()
        self._check(self.GetPlatformIDs(0, None, C.byref(n)), "clGetPlatformIDs")
        platforms = (_P * n.value)()
        self._check(self.GetPlatformIDs(n.value, platforms, None), "clGetPlatformIDs")
        self.device = None
        for p in platforms:
            d, nd = _P(), _uint()
            if self.GetDeviceIDs(p, _GPU, 1, C.byref(d), C.byref(nd)) == 0 and nd.value:
                self.device = d
                break
        if self.device is None:
            raise RuntimeError("no OpenCL GPU")
        self.name = self._info(_DEVICE_NAME)
        self.fp64 = "cl_khr_fp64" in self._info(_DEVICE_EXTENSIONS)

        err = _int()
        self.ctx = self.CreateContext(None, 1, C.byref(self.device), None, None, C.byref(err))
        self._check(err.value, "clCreateContext")
        self.queue = self.CreateCommandQueue(self.ctx, self.device, 0, C.byref(err))
        self._check(err.value, "clCreateCommandQueue")

        src = (("#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#define HAVE_FP64 1\n" if self.fp64
                else "#define HAVE_FP64 0\n")
               + _DE2000.replace("REAL", "float").replace("NAME", "de2000f")
               + (_DE2000.replace("REAL", "double").replace("NAME", "de2000d") if self.fp64 else "")
               + (_KERNELS if self.fp64 else _KERNELS.replace("double4", "float4")))
        csrc = C.c_char_p(src.encode())
        prog = self.CreateProgramWithSource(self.ctx, 1, C.byref(csrc), None, C.byref(err))
        self._check(err.value, "clCreateProgramWithSource")
        if self.BuildProgram(prog, 1, C.byref(self.device), b"-cl-std=CL1.2", None, None):
            log = C.create_string_buffer(1 << 16)
            self.GetProgramBuildInfo(prog, self.device, _PROGRAM_BUILD_LOG, 1 << 16, log, None)
            raise RuntimeError("OpenCL build failed:\n" + log.value.decode(errors="replace"))
        self.k_min_de = self.CreateKernel(prog, b"min_de", C.byref(err))
        self._check(err.value, "clCreateKernel")
        self.k_row_stats = self.CreateKernel(prog, b"row_stats", C.byref(err))
        self._check(err.value, "clCreateKernel")
        self.k_row_best = self.CreateKernel(prog, b"row_best", C.byref(err))
        self._check(err.value, "clCreateKernel")
        self.k_group_best = self.CreateKernel(prog, b"group_best", C.byref(err))
        self._check(err.value, "clCreateKernel")

    @staticmethod
    def _check(err, what):
        if err:
            raise RuntimeError(f"OpenCL error {err} in {what}")

    def _info(self, param):
        buf = C.create_string_buffer(1 << 14)
        self.GetDeviceInfo(self.device, param, 1 << 14, buf, None)
        return buf.value.decode(errors="replace")

    def buffer(self, nbytes, host=None):
        err = _int()
        flags = _MEM_READ_ONLY | _MEM_COPY_HOST_PTR if host is not None else _MEM_WRITE_ONLY
        b = self.CreateBuffer(self.ctx, flags, max(1, nbytes),
                              host.ctypes.data_as(_P) if host is not None else None, C.byref(err))
        self._check(err.value, "clCreateBuffer")
        return b

    def set_args(self, kernel, args):
        for k, (kind, v) in enumerate(args):
            if kind == "mem":
                val, size = _P(v), C.sizeof(_P)
            elif kind == "int":
                val, size = _int(v), 4
            else:
                val, size = C.c_float(v), 4
            self._check(self.SetKernelArg(kernel, k, size, C.byref(val)), "clSetKernelArg")

    def run(self, kernel, glob, loc):
        g, lo = (_size * 2)(*glob), (_size * 2)(*loc)
        self._check(self.EnqueueNDRangeKernel(self.queue, kernel, 2, None, g, lo, 0, None, None),
                    "clEnqueueNDRangeKernel")

    def read(self, buf, nbytes, dest):
        self._check(self.EnqueueReadBuffer(self.queue, buf, 1, 0, nbytes, dest.ctypes.data_as(_P), 0, None, None),
                    "clEnqueueReadBuffer")


_DEV = None
_FAILED = None


def _device():
    global _DEV, _FAILED
    if _DEV is None and _FAILED is None:
        if os.environ.get("CVDPAL_OPENCL", "1") == "0":
            _FAILED = "turned off by CVDPAL_OPENCL=0"
        else:
            try:
                _DEV = _Device()
            except (OSError, RuntimeError, AttributeError) as e:
                _FAILED = str(e)
    return _DEV


def available() -> bool:
    """True if an OpenCL GPU can be used."""
    return _device() is not None


def device_name() -> str | None:
    d = _device()
    return d.name if d else None


class Resident:
    """CIELAB colours, shape ``(V, n, 3)``, kept on the GPU.

    Pass one instead of an array to ``min_delta_e``, ``row_stats`` or
    ``row_best`` to save uploading the same colours again and again.
    ``take(rows)`` makes a resident subset.
    """

    def __init__(self, labs):
        dev = _device()
        if dev is None:
            raise RuntimeError(f"OpenCL is not available: {_FAILED}")
        self.labs = np.ascontiguousarray(labs, np.float64)
        if self.labs.ndim != 3:
            raise ValueError("expected CIELAB of shape (V, n, 3)")
        self.shape = self.labs.shape
        self.dev = dev
        f = np.zeros(self.shape[:2] + (4,), np.float32)
        f[..., :3] = self.labs
        d = np.zeros(self.shape[:2] + (4,), np.float64 if dev.fp64 else np.float32)
        d[..., :3] = self.labs
        self.f32, self.f64 = dev.buffer(f.nbytes, f), dev.buffer(d.nbytes, d)

    def take(self, rows) -> "Resident":
        return Resident(self.labs[:, rows])

    def __del__(self):
        try:
            self.dev.ReleaseMemObject(self.f32)
            self.dev.ReleaseMemObject(self.f64)
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


class _Inputs:
    """The two colour sets on the GPU, in float32 and float64."""

    def __init__(self, dev, labs_a, labs_b):
        self.dev = dev
        self.nv, self.na, _ = labs_a.shape
        self.nb = labs_b.shape[1]
        self.keep = [x if isinstance(x, Resident) else Resident(x) for x in (labs_a, labs_b)]
        self.bufs = [self.keep[0].f32, self.keep[1].f32, self.keep[0].f64, self.keep[1].f64]

    def args(self):
        return [("mem", b) for b in self.bufs]

    def release(self, *more):
        for b in more:
            self.dev.ReleaseMemObject(b)


def _check_shapes(labs_a, labs_b):
    if isinstance(labs_a, Resident) or isinstance(labs_b, Resident):
        if labs_a.shape[0] != labs_b.shape[0] or labs_a.shape[2] != 3 or labs_b.shape[2] != 3:
            raise ValueError("expected CIELAB arrays of shape (V, n, 3) with the same V")
        return labs_a, labs_b
    labs_a, labs_b = np.asarray(labs_a, np.float64), np.asarray(labs_b, np.float64)
    if labs_a.ndim != 3 or labs_b.ndim != 3 or labs_a.shape[0] != labs_b.shape[0]:
        raise ValueError("expected CIELAB arrays of shape (V, n, 3) with the same V")
    return labs_a, labs_b


def min_delta_e(labs_a, labs_b, out: np.ndarray | None = None) -> np.ndarray:
    """Smallest dE2000 over the visions for every pair, shape ``(na, nb)``, float32."""
    dev = _device()
    if dev is None:
        raise RuntimeError(f"OpenCL is not available: {_FAILED}")
    labs_a, labs_b = _check_shapes(labs_a, labs_b)
    nv, na, nb = labs_a.shape[0], labs_a.shape[1], labs_b.shape[1]
    if out is None:
        out = np.empty((na, nb), np.float32)
    if out.shape != (na, nb) or out.dtype != np.float32 or not out.flags.c_contiguous:
        raise ValueError("out must be a C-contiguous float32 array of shape (na, nb)")
    if na == 0 or nb == 0:
        return out
    rows = max(1, min(na, _OUT_CELLS // nb, _PAIRS_PER_LAUNCH // (nb * nv)))
    inp = _Inputs(dev, labs_a, labs_b)
    tile = dev.buffer(rows * nb * 4)
    try:
        for i0 in range(0, na, rows):
            r = min(rows, na - i0)
            dev.set_args(dev.k_min_de, inp.args() + [("mem", tile), ("int", i0), ("int", r),
                                                     ("int", na), ("int", nb), ("int", nv)])
            dev.run(dev.k_min_de, (-(-nb // 64) * 64, r), (64, 1))
            dev.read(tile, r * nb * 4, out[i0 : i0 + r])
    finally:
        inp.release(tile)
    return out


def row_stats(labs_a, labs_b, thr: float):
    """For each colour of ``labs_a``: the largest smallest-over-visions dE2000 to
    the colours of ``labs_b``, and how many of those reach ``thr``.

    Returns ``(rmax float32 (na,), count int64 (na,))``.
    """
    dev = _device()
    if dev is None:
        raise RuntimeError(f"OpenCL is not available: {_FAILED}")
    labs_a, labs_b = _check_shapes(labs_a, labs_b)
    nv, na, nb = labs_a.shape[0], labs_a.shape[1], labs_b.shape[1]
    rmax = np.full(na, -np.inf, np.float32)
    count = np.zeros(na, np.int64)
    if na == 0 or nb == 0:
        return rmax, count
    nc = -(-nb // _ROW_WIDTH)
    rows = max(64, min(na, _PAIRS_PER_LAUNCH // (nb * nv)) // 64 * 64)
    inp = _Inputs(dev, labs_a, labs_b)
    tm, tc = np.empty((rows, nc), np.float32), np.empty((rows, nc), np.int32)
    bm, bc = dev.buffer(tm.nbytes), dev.buffer(tc.nbytes)
    try:
        for i0 in range(0, na, rows):
            r = min(rows, na - i0)
            dev.set_args(dev.k_row_stats, inp.args() + [
                ("mem", bm), ("mem", bc), ("int", i0), ("int", r), ("int", na), ("int", nb),
                ("int", nv), ("int", _ROW_WIDTH), ("float", float(thr))])
            dev.run(dev.k_row_stats, (nc, -(-r // 64) * 64), (1, 64))
            dev.read(bm, r * nc * 4, tm)
            dev.read(bc, r * nc * 4, tc)
            rmax[i0 : i0 + r] = tm[:r].max(axis=1)
            count[i0 : i0 + r] = tc[:r].sum(axis=1)
    finally:
        inp.release(bm, bc)
    return rmax, count


def row_best(labs_a, labs_b, cap_b=None):
    """For each colour ``i`` of ``labs_a``: the largest ``min(D[i, j], cap_b[j])``
    over the colours ``j`` of ``labs_b``, where ``D`` is the smallest dE2000 over
    the visions, and the ``j`` that gives it (the first one on ties).

    Returns ``(best float32 (na,), arg int64 (na,))``; ``arg`` is -1 where every
    ``cap_b`` is -inf.
    """
    dev = _device()
    if dev is None:
        raise RuntimeError(f"OpenCL is not available: {_FAILED}")
    labs_a, labs_b = _check_shapes(labs_a, labs_b)
    nv, na, nb = labs_a.shape[0], labs_a.shape[1], labs_b.shape[1]
    cap = np.full(nb, np.inf, np.float32) if cap_b is None else np.ascontiguousarray(cap_b, np.float32)
    if cap.shape != (nb,):
        raise ValueError("cap_b must have one value per colour of labs_b")
    best = np.full(na, -np.inf, np.float32)
    arg = np.full(na, -1, np.int64)
    if na == 0 or nb == 0:
        return best, arg
    nc = -(-nb // _ROW_WIDTH)
    rows = max(64, min(na, _PAIRS_PER_LAUNCH // (nb * nv)) // 64 * 64)
    inp = _Inputs(dev, labs_a, labs_b)
    bcap = dev.buffer(cap.nbytes, cap)
    tb, ta = np.empty((rows, nc), np.float32), np.empty((rows, nc), np.int32)
    bb, ba = dev.buffer(tb.nbytes), dev.buffer(ta.nbytes)
    try:
        for i0 in range(0, na, rows):
            r = min(rows, na - i0)
            dev.set_args(dev.k_row_best, inp.args() + [
                ("mem", bcap), ("mem", bb), ("mem", ba), ("int", i0), ("int", r), ("int", na), ("int", nb),
                ("int", nv), ("int", _ROW_WIDTH)])
            dev.run(dev.k_row_best, (nc, -(-r // 64) * 64), (1, 64))
            dev.read(bb, r * nc * 4, tb)
            dev.read(ba, r * nc * 4, ta)
            k = np.argmax(tb[:r], axis=1)  # first chunk with the largest value
            best[i0 : i0 + r] = tb[np.arange(r), k]
            arg[i0 : i0 + r] = ta[np.arange(r), k]
    finally:
        inp.release(bcap, bb, ba)
    return best, arg


def group_best(labs_a, labs_o, group: int, top: int = 4):
    """Best colour of ``labs_a`` for each of many palettes at once.

    ``labs_o`` holds ``B`` palettes of ``group`` colours each, one after the
    other.  For each palette ``b`` and each colour ``i`` of ``labs_a``, let
    ``s[i, b]`` be the smallest dE2000 over the visions and over the palette's
    colours.  ``labs_a`` is split into blocks of 256 colours; the GPU returns
    the best colour of every block, and the ``top`` best blocks are kept.

    Returns ``(value float32 (B, top), index int64 (B, top))``, best first;
    every colour outside these has ``s`` at most the last value.
    """
    dev = _device()
    if dev is None:
        raise RuntimeError(f"OpenCL is not available: {_FAILED}")
    labs_a, labs_o = _check_shapes(labs_a, labs_o)
    nv, na, no = labs_a.shape[0], labs_a.shape[1], labs_o.shape[1]
    if group < 1 or no % group:
        raise ValueError("labs_o must hold whole palettes of `group` colours")
    nb = no // group
    W = 64
    nc = -(-na // W)
    top = min(top, nc)
    val = np.full((nb, top), -np.inf, np.float32)
    idx = np.full((nb, top), -1, np.int64)
    if na == 0 or nb == 0:
        return val, idx
    rows = max(1, min(nb, _PAIRS_PER_LAUNCH // (na * group * nv)))
    inp = _Inputs(dev, labs_a, labs_o)
    tb, ta = np.empty((rows, nc), np.float32), np.empty((rows, nc), np.int32)
    bb, ba = dev.buffer(tb.nbytes), dev.buffer(ta.nbytes)
    try:
        for b0 in range(0, nb, rows):
            r = min(rows, nb - b0)
            dev.set_args(dev.k_group_best, inp.args() + [
                ("mem", bb), ("mem", ba), ("int", b0), ("int", r), ("int", na), ("int", no),
                ("int", nv), ("int", group), ("int", W), ("int", nc)])
            dev.run(dev.k_group_best, (-(-nc // 32) * 32, r), (32, 1))
            dev.read(bb, r * nc * 4, tb)
            dev.read(ba, r * nc * 4, ta)
            k = np.argsort(-tb[:r], axis=1, kind="stable")[:, :top]
            val[b0 : b0 + r] = np.take_along_axis(tb[:r], k, axis=1)
            idx[b0 : b0 + r] = np.take_along_axis(ta[:r], k, axis=1)
    finally:
        inp.release(bb, ba)
    return val, idx
