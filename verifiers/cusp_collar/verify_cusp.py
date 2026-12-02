#!/usr/bin/env python3
"""Pillar 2: Unified strict-IEEE-754 C11 verifier for all 1,470 cusp boxes (`cusp-box-v1`)
and all global peripheral-collar, overlap, and polar-sum checks.

Reads ONLY from the unified 4-column `cusp_box_v1` schema in `certificates/cusp_boxes/*.sqlite`
(`case_id`, `box_spec`, `pos_certs [CBV1]`, `polar_json`) + local `engine/`, `globals/`,
and `cusp_core.c` (compiled on demand via `Makefile`).

Every Hermitian matrix Taylor-model positivity obligation on a box flows through ONE unified C11
positivity engine over ONE unified `CBV1` binary container:
  - Block 1 (`tree_pairs`)  : 2-term float16 dyadic BASIC cover tree (377.1M rows across 1,470 boxes)
  - Block 2 (`pair_cells`)  : ALL 2-term float64 cells (ext N.3t, tail_short, tail_tail, time, ext T/C/M)
  - Block 3 (`multi_cells`) : ALL m-term signed float64 cells (support18, ext N.sup)
  + Deterministic C11 scalar path verification (`path_spec` in `box_spec`; zero saved path floats)
  + Exact polar-sum verification (`polar_json`, p10..p13) via `globals/polar_sums.py`
  + Global peripheral collar, overlap, outer prose & Tits star checks (`--globals`, D_10..D_18)

Usage:
    python3 -I -B verifiers/cusp_collar/verify_cusp.py --smoke --globals --jobs 4
    python3 -I -B verifiers/cusp_collar/verify_cusp.py --all --globals --jobs 8
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import multiprocessing as mp
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from typing import Any

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import flint as _flint
_flint.ctx.threads = 1
import numpy as np
import zstandard as zstd

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE / "engine"
GLOBALS_DIR = HERE / "globals"
LIB_PATH = HERE / ("libcusp_core.dylib" if sys.platform == "darwin" else "libcusp_core.so")
DEFAULT_CERTS_DIR = HERE.parents[1] / "certificates" / "cusp_boxes"

FAMILIES = ("p10", "p11", "p12", "p13", "p14", "p15", "p16_17", "p18_29", "p30_inf")

SMOKE_CASES = [
    "p10/b0000",
    "p11/b0091",
    "p12/b0122",
    "p13/b0095",
    "p14/b0073",
    "p15/b0043",
    "p16_17/b0224",
    "p18_29/b0453",
    "p30_inf/b0073",
]

FAMILY_DOMAIN = {
    "p10":     (Q(361, 100), Q(253, 250), Q(-67, 100), -0.6700000000000002),
    "p11":     (Q(92, 25),   Q(511, 500), Q(-67, 100), -0.6700000000000002),
    "p12":     (Q(373, 100), Q(257, 250), Q(-67, 100), -0.6700000000000002),
    "p13":     (Q(377, 100), Q(129, 125), Q(-67, 100), -0.6700000000000002),
    "p14":     (Q(19, 5),    Q(29, 25),   Q(-67, 100), -0.6700000000000002),
    "p15":     (Q(153, 40),  Q(28, 25),   Q(-16, 25),  -0.6400000000000001),
    "p16_17":  (Q(96, 25),   Q(11, 10),   Q(-31, 50),  -0.6200000000000001),
    "p18_29":  (Q(31, 8),    Q(11, 10),   Q(-3, 5),    -0.6000000000000001),
    "p30_inf": (Q(31, 8),    Q(11, 10),   Q(-3, 5),    -0.6000000000000001),
}

MAT3_DOUBLES = 36
TREE_MAGIC = b"CB1T\x00\x00\x00\x00"

TAG_EXT_N3 = 1
TAG_TAIL_SHORT = 2
TAG_TAIL_TAIL = 3
TAG_TIME = 4
TAG_EXT_T = 5
TAG_EXT_C = 6
TAG_EXT_M = 7
TAG_SUPPORT = 8
TAG_EXT_NSUP = 9

H_EXPECTED_6 = frozenset({
    (352, 396, 397), (353, 397, 398),
    (366, 367, 426), (367, 368, 427),
    (1027, 1086, 1087), (1028, 1087, 1088),
})


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _require_disjoint_dyadic_paths(paths_list: list[tuple], msg: str) -> None:
    """Prove exact interior disjointness of a list of dyadic subdivision paths (arbitrary axis order)."""
    n_b = len(paths_list)
    if n_b <= 1:
        return
    boxes: list[dict[int, tuple[int, int]]] = []
    for pt in paths_list:
        iv: dict[int, tuple[int, int]] = {}
        for ax, sd in pt:
            num, sh = iv.get(ax, (0, 0))
            iv[ax] = (num * 2 + sd, sh + 1)
        boxes.append(iv)

    def _pairwise_ok(idxs: list[int]) -> bool:
        m = len(idxs)
        for i in range(m):
            bi = boxes[idxs[i]]
            for j in range(i + 1, m):
                bj = boxes[idxs[j]]
                ov = True
                for ax in bi.keys() & bj.keys():
                    n1, s1 = bi[ax]
                    n2, s2 = bj[ax]
                    if s1 <= s2:
                        if (n2 >> (s2 - s1)) != n1:
                            ov = False
                            break
                    else:
                        if (n1 >> (s1 - s2)) != n2:
                            ov = False
                            break
                if ov:
                    return False
        return True

    def _disjoint_kd(idxs: list[int], cell: dict[int, tuple[int, int]]) -> bool:
        if len(idxs) <= 1:
            return True
        if len(idxs) <= 16:
            return _pairwise_ok(idxs)
        axes = sorted({ax for idx in idxs for ax in boxes[idx]})
        for ax in axes:
            cn, cs = cell.get(ax, (0, 0))
            left: list[int] = []
            right: list[int] = []
            any_split = False
            for idx in idxs:
                num, sh = boxes[idx].get(ax, (0, 0))
                if sh <= cs:
                    left.append(idx)
                    right.append(idx)
                else:
                    any_split = True
                    if ((num >> (sh - cs - 1)) & 1) == 0:
                        left.append(idx)
                    else:
                        right.append(idx)
            if any_split:
                c_l = dict(cell)
                c_l[ax] = (cn * 2, cs + 1)
                c_r = dict(cell)
                c_r[ax] = (cn * 2 + 1, cs + 1)
                return _disjoint_kd(left, c_l) and _disjoint_kd(right, c_r)
        return False

    _require(_disjoint_kd(list(range(n_b)), {}), msg)


# ---------------------------------------------------------------------------
# C11 library bindings
# ---------------------------------------------------------------------------

def _ensure_c_lib() -> None:
    if not LIB_PATH.exists():
        r = subprocess.run(["make", "-C", str(HERE)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        _require(r.returncode == 0 and LIB_PATH.exists(), f"Failed to build {LIB_PATH.name}:\n{r.stdout}")


def _load_c_lib() -> ctypes.CDLL:
    _ensure_c_lib()
    lib = ctypes.CDLL(str(LIB_PATH))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    c_vp = ctypes.c_void_p

    lib.test_up_dn_exact.argtypes = []
    lib.test_up_dn_exact.restype = ctypes.c_int
    lib.test_f16_exact.argtypes = []
    lib.test_f16_exact.restype = ctypes.c_int
    lib.decode_f16_weights.argtypes = [ctypes.c_int64, c_u16p, c_u16p, c_dp, c_dp, c_dp]
    lib.decode_f16_weights.restype = None

    lib.tm_conv.argtypes = [c_dp, c_dp, c_dp, c_dp, c_i64p, c_i64p, c_i64p, ctypes.c_int64, ctypes.c_int64, c_dp, c_dp]
    lib.tm_conv.restype = None
    lib.tm_fconv.argtypes = [c_dp, c_dp, c_i64p, c_i64p, c_i64p, ctypes.c_int64, ctypes.c_int64, c_dp]
    lib.tm_fconv.restype = None
    lib.tm_finverse.argtypes = [c_dp, c_i64p, c_i64p, c_i64p, ctypes.c_int64, ctypes.c_int64, c_dp]
    lib.tm_finverse.restype = None
    lib.tm_fsqrt.argtypes = [c_dp, c_i64p, c_i64p, c_i64p, ctypes.c_int64, ctypes.c_int64, c_dp]
    lib.tm_fsqrt.restype = None
    lib.tm_normdegrees.argtypes = [c_dp, c_dp, c_i64p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_dp]
    lib.tm_normdegrees.restype = None
    lib.tm_omitted.argtypes = [c_dp, c_dp, ctypes.c_int64, ctypes.c_int64, c_dp]
    lib.tm_omitted.restype = None

    lib.pack_bank_P.argtypes = [c_dp, c_dp, c_dp, c_dp, ctypes.c_int64, ctypes.c_int64, c_vp]
    lib.pack_bank_P.restype = None
    lib.pack_bank_E.argtypes = [c_dp, c_dp, c_dp, c_dp, ctypes.c_int64, c_vp]
    lib.pack_bank_E.restype = None
    lib.bank_build_LN.argtypes = [c_vp, c_vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_i64p, c_u8p, c_u8p, c_vp, c_vp]
    lib.bank_build_LN.restype = None
    lib.bank_restrict_sparse.argtypes = [c_vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_i32p, c_i32p, c_dp, c_dp, c_vp]
    lib.bank_restrict_sparse.restype = None
    lib.bank_split_z.argtypes = [c_vp, c_vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, c_vp, c_vp]
    lib.bank_split_z.restype = None

    lib.verify_basic_batch.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_i64p, c_u8p, c_u8p, c_i32p, c_dp, c_dp,
        ctypes.c_int64, c_i32p, c_i32p, c_u8p, c_dp, c_dp, c_dp,
        c_dp,
    ]
    lib.verify_basic_batch.restype = ctypes.c_int64

    lib.verify_multi_term_residual.argtypes = [
        c_vp, c_vp, c_vp, c_vp,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_i64p, c_u8p, c_u8p, c_i32p, c_dp, c_dp,
        ctypes.c_int32, c_i32p, c_dp, ctypes.c_double,
        c_dp, c_i32p,
    ]
    lib.verify_multi_term_residual.restype = ctypes.c_int

    lib.verify_scalar_positive.argtypes = [
        c_dp, c_dp, ctypes.c_double, ctypes.c_double,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_u8p, c_i32p, c_dp, c_dp,
        c_dp, c_i32p,
    ]
    lib.verify_scalar_positive.restype = ctypes.c_int
    return lib


def _dp(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
def _i64p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
def _i32p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
def _u8p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
def _u16p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


# ---------------------------------------------------------------------------
# Worker-global runtime
# ---------------------------------------------------------------------------

_W: dict[str, Any] = {}


def _init_worker(certs_dir_str: str) -> None:
    lib = _load_c_lib()
    dctx = zstd.ZstdDecompressor()

    for p_str in (str(ENGINE_DIR), str(GLOBALS_DIR)):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)

    import catalogue
    import intervals as iv
    import polar_sums
    import taylor_model as tm_engine
    import tits_stars

    def _c_conv(al, ah, bl, bh, offset, ai, bi):
        al = np.ascontiguousarray(al, np.float64)
        ah = np.ascontiguousarray(ah, np.float64)
        bl = np.ascontiguousarray(bl, np.float64)
        bh = np.ascontiguousarray(bh, np.float64)
        K, B = al.shape
        lo = np.empty((K, B), np.float64)
        hi = np.empty((K, B), np.float64)
        lib.tm_conv(_dp(al), _dp(ah), _dp(bl), _dp(bh), _i64p(offset), _i64p(ai), _i64p(bi), K, B, _dp(lo), _dp(hi))
        return lo, hi

    def _c_fconv(a, b, offset, ai, bi):
        a = np.ascontiguousarray(a, np.float64)
        b = np.ascontiguousarray(b, np.float64)
        K, B = a.shape
        out = np.empty((K, B), np.float64)
        lib.tm_fconv(_dp(a), _dp(b), _i64p(offset), _i64p(ai), _i64p(bi), K, B, _dp(out))
        return out

    def _c_finverse(a, offset, ai, bi):
        a = np.ascontiguousarray(a, np.float64)
        K, B = a.shape
        out = np.empty((K, B), np.float64)
        lib.tm_finverse(_dp(a), _i64p(offset), _i64p(ai), _i64p(bi), K, B, _dp(out))
        return out

    def _c_fsqrt(a, offset, ai, bi):
        a = np.ascontiguousarray(a, np.float64)
        K, B = a.shape
        out = np.empty((K, B), np.float64)
        lib.tm_fsqrt(_dp(a), _i64p(offset), _i64p(ai), _i64p(bi), K, B, _dp(out))
        return out

    def _c_normdegrees(lo, hi, degrees, N):
        lo = np.ascontiguousarray(lo, np.float64)
        hi = np.ascontiguousarray(hi, np.float64)
        K, B = lo.shape
        out = np.empty((N + 1, B), np.float64)
        lib.tm_normdegrees(_dp(lo), _dp(hi), _i64p(degrees), K, B, N, _dp(out))
        return out

    def _c_omitted(an, bn, N):
        an = np.ascontiguousarray(an, np.float64)
        bn = np.ascontiguousarray(bn, np.float64)
        B = an.shape[1]
        out = np.empty(B, np.float64)
        lib.tm_omitted(_dp(an), _dp(bn), B, N, _dp(out))
        return out

    tm_engine._conv = _c_conv
    tm_engine._fconv = _c_fconv
    tm_engine._finverse = _c_finverse
    tm_engine._fsqrt = _c_fsqrt
    tm_engine._normdegrees = _c_normdegrees
    tm_engine._omitted = _c_omitted

    import sympy as sp
    A, B_sym, C_sym, U_sym, K_sym = sp.symbols("A B C U K")
    a_s, b_s, c_s, u_s, k_s = A + 4, B_sym + 4, C_sym + 4, U_sym - sp.Rational(1, 2), K_sym + 1
    h_s = a_s + b_s + c_s - 3
    F_s = 2 * k_s * u_s**3 + h_s * u_s**2 + 2 * k_s * (h_s - 3) * u_s + h_s**2 - 2 * h_s + 4 * k_s**2 + 1 - a_s * b_s * c_s
    root_polys = [
        [(p, Q(str(v))) for p, v in sp.Poly(ex, A, B_sym, C_sym, U_sym, K_sym).terms()]
        for ex in (sp.expand(F_s), sp.diff(sp.expand(F_s), U_sym))
    ]

    cm_names, cm_text = catalogue.compiled_centered_base()
    cm_code = compile(cm_text, "<validated-centered-Taylor-evaluator>", "exec")
    UV, CU = catalogue.chebyshev_tables()

    keys, aliases = catalogue.canonical_basic()
    keys_i64 = np.asarray(keys, dtype=np.int64)
    key_digest = (
        _sha256_bytes(keys_i64.astype("<i8").tobytes()),
        _sha256_bytes(aliases.astype("<i8").tobytes()),
    )

    short_labels = catalogue.short_labels()
    stars = catalogue.star_catalogue()
    star_of = [frozenset((nu, a_s + (i % 15 - 7)) for nu, a_s in stars[short_labels[i // 15]]) for i in range(2205)]

    ix = {l: i for i, l in enumerate(short_labels)}
    t_short_orig = np.array([
        ((nu * 2 + e) * 15 + 7, ix[h] * 15 + 7 + j)
        for nu, e, h, j in product(range(3), range(2), short_labels, range(-7, 8))
        if (nu, 0) not in {(p, q + j) for p, q in stars[h]}
    ], dtype=np.int64)
    t_tail_orig = np.array([
        ((nu * 2 + e) * 15 + 7, (p * 2 + f) * 15 + 7 + j)
        for nu, e, p, f, j in product(range(3), range(2), range(3), range(2), range(-7, 8))
        if not (p == nu and j == 0)
    ], dtype=np.int64)
    _require(len(t_short_orig) == 12852 and len(t_tail_orig) == 528, "tail base catalogue census")

    ctx_cache: dict[tuple[int, int], dict[str, Any]] = {}
    for d, N in ((1, 12), (2, 10), (3, 10), (4, 6)):
        ctx = tm_engine.Context(N, d)
        lin_idx = np.ascontiguousarray([0] + list(ctx.linear), dtype=np.int64)
        deg_ge2 = np.ascontiguousarray([1 if sum(p) >= 2 else 0 for p in ctx.exponents], dtype=np.uint8)
        is_even = np.ascontiguousarray([1 if all(x % 2 == 0 for x in p) else 0 for p in ctx.exponents], dtype=np.uint8)
        M = N + 1
        strides = [M ** (d - 1 - ax) for ax in range(d)]
        exp_flat = np.ascontiguousarray([sum(p[ax] * strides[ax] for ax in range(d)) for p in ctx.exponents], dtype=np.int32)
        uw = tm_engine.univariate_weights(N)
        uw_lo = np.empty((M, M), dtype=np.float64)
        uw_hi = np.empty((M, M), dtype=np.float64)
        for j in range(M):
            for e in range(M):
                uw_lo[j, e], uw_hi[j, e] = iv.qbound(str(uw[j][e]))
        restrict_tabs = {}
        for ax in range(d):
            for side in (0, 1):
                sig = 2 * side - 1
                sk, dk, wl, wh = [], [], [], []
                for i_exp, p in enumerate(ctx.exponents):
                    deg = p[ax]
                    for n_exp in range(deg + 1):
                        q_tup = list(p)
                        q_tup[ax] = n_exp
                        j_exp = ctx.index[tuple(q_tup)]
                        lo_w, hi_w = iv.qbound(str(Q(math.comb(deg, n_exp) * (sig ** (deg - n_exp)), 1 << deg)))
                        sk.append(i_exp)
                        dk.append(j_exp)
                        wl.append(lo_w)
                        wh.append(hi_w)
                restrict_tabs[(ax, side)] = (
                    np.ascontiguousarray(sk, np.int32), np.ascontiguousarray(dk, np.int32),
                    np.ascontiguousarray(wl, np.float64), np.ascontiguousarray(wh, np.float64),
                )
        ctx_cache[(d, N)] = {
            "ctx": ctx, "lin_idx": lin_idx, "deg_ge2": deg_ge2, "is_even": is_even,
            "exp_flat": exp_flat, "uw_lo": np.ascontiguousarray(uw_lo.reshape(-1)),
            "uw_hi": np.ascontiguousarray(uw_hi.reshape(-1)), "restrict": restrict_tabs,
        }

    sn, tn = catalogue.norms()
    alias_tbl = catalogue.alias_table()
    hard_raw = json.loads((ENGINE_DIR / "hard_pairs.json").read_text())
    hard_pairs_ab = tuple(
        (ix[tuple(r["g"])] * 15 + 7, ix[tuple(r["h"])] * 15 + 7 + int(r["j"]))
        for r in hard_raw
    )
    enc_angles = tits_stars._exact_angle_enclosures()
    _W.clear()
    _W.update({
        "certs_dir": Path(certs_dir_str), "lib": lib, "dctx": dctx,
        "iv": iv, "tm_engine": tm_engine, "tm_geometry": tm_engine,
        "catalogue": catalogue, "polar_sums": polar_sums, "tits_stars": tits_stars,
        "root_polys": root_polys, "cm_names": cm_names, "cm_code": cm_code,
        "CU": CU, "UV": UV, "short_labels": short_labels,
        "star_of": star_of, "t_short_orig": t_short_orig, "t_tail_orig": t_tail_orig,
        "rep_fn": catalogue.representative, "aliases": alias_tbl, "hard_pairs_ab": hard_pairs_ab,
        "enc_angles": enc_angles, "pat_cache": {}, "ext_ck_cache": {}, "coh_word_cache": {},
        "sn": sn, "tn": tn, "keys": keys_i64,
        "key_digest": key_digest, "ctx_cache": ctx_cache, "cons": {},
    })


def _get_con(family: str) -> sqlite3.Connection:
    if family not in _W["cons"]:
        p = _W["certs_dir"] / f"{family}.sqlite"
        _W["cons"][family] = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    return _W["cons"][family]


# ---------------------------------------------------------------------------
# Unified CBV1 (`cusp-box-v1`) binary unpacker
# ---------------------------------------------------------------------------

def _unshuf(raw: bytes, off: int, n: int, dtype_str: str) -> tuple[np.ndarray, int]:
    itemsize = np.dtype(dtype_str).itemsize
    if n == 0:
        return np.empty(0, dtype=dtype_str), off
    buf = np.empty((n, itemsize), dtype=np.uint8)
    for col in range(itemsize):
        buf[:, col] = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off)
        off += n
    return np.ascontiguousarray(buf.view(dtype_str).reshape(n)), off


def _unpack_tree_pairs(raw: bytes, expected_rows: int, lib: ctypes.CDLL):
    _require(len(raw) >= 20 and raw[:8] == TREE_MAGIC, "invalid CB1T header")
    n, n_esc, n_fb = struct.unpack_from("<III", raw, 8)
    _require(n == expected_rows, f"CB1T row count mismatch: {n} != {expected_rows}")
    off = 20
    deltas, off = _unshuf(raw, off, n, "<u2")
    esc_u32 = np.frombuffer(raw, dtype="<u4", count=n_esc, offset=off)
    off += n_esc * 4
    esc_idx = np.flatnonzero(deltas == 65535)
    _require(len(esc_idx) == n_esc, "CB1T delta escape mismatch")
    ids = deltas.astype(np.int64)
    if n_esc > 0:
        ids[esc_idx] = esc_u32.astype(np.int64)
        starts = esc_idx if esc_idx[0] == 0 else np.concatenate(([0], esc_idx))
        stops = np.concatenate((starts[1:], [n]))
        for a_s, b_s in zip(starts, stops):
            np.cumsum(ids[a_s:b_s], out=ids[a_s:b_s])
    elif n > 0:
        np.cumsum(ids, out=ids)
    meth = np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8, count=n, offset=off))
    off += n
    wa_u16, off = _unshuf(raw, off, n, "<u2")
    gm_u16, off = _unshuf(raw, off, n, "<u2")
    wa = np.empty(n, np.float64)
    wb = np.empty(n, np.float64)
    gm = np.empty(n, np.float64)
    lib.decode_f16_weights(n, _u16p(wa_u16), _u16p(gm_u16), _dp(wa), _dp(wb), _dp(gm))
    if n_fb > 0:
        fb_idx = np.frombuffer(raw, dtype="<u4", count=n_fb, offset=off)
        off += n_fb * 4
        wa[fb_idx] = np.frombuffer(raw, dtype="<f8", count=n_fb, offset=off)
        off += n_fb * 8
        wb[fb_idx] = np.frombuffer(raw, dtype="<f8", count=n_fb, offset=off)
        off += n_fb * 8
        gm[fb_idx] = np.frombuffer(raw, dtype="<f8", count=n_fb, offset=off)
        off += n_fb * 8
    _require(off == len(raw), "CB1T trailing bytes")
    return ids, meth, wa, wb, gm


def _unpack_cbv1(blob: bytes, dctx: zstd.ZstdDecompressor):
    raw = dctx.decompress(blob)
    _require(len(raw) >= 20 and raw[:4] == b"CBV1", "invalid CBV1 magic")
    hl, l1, l2, l3 = struct.unpack_from("<IIII", raw, 4)
    off = 20
    hdr = json.loads(raw[off:off + hl].decode("utf-8"))
    off += hl
    b1_raw = raw[off:off + l1]
    off += l1
    b2_raw = raw[off:off + l2]
    off += l2
    b3_raw = raw[off:off + l3]
    off += l3
    _require(off == len(raw), "CBV1 trailing bytes")

    # Unpack Block 2 (pair_cells)
    (n2,) = struct.unpack_from("<I", b2_raw, 0)
    o2 = 4
    p2_tag = np.frombuffer(b2_raw, dtype="<u1", count=n2, offset=o2)
    o2 += n2
    p2_pid, o2 = _unshuf(b2_raw, o2, n2, "<u2")
    p2_rid, o2 = _unshuf(b2_raw, o2, n2, "<u4")
    p2_a, o2 = _unshuf(b2_raw, o2, n2, "<u4")
    p2_b, o2 = _unshuf(b2_raw, o2, n2, "<u4")
    p2_wa, o2 = _unshuf(b2_raw, o2, n2, "<f8")
    p2_wb, o2 = _unshuf(b2_raw, o2, n2, "<f8")
    p2_gm, o2 = _unshuf(b2_raw, o2, n2, "<f8")
    _require(o2 == len(b2_raw), "CBV1 Block 2 trailing bytes")
    b2 = (p2_tag, p2_pid, p2_rid, p2_a, p2_b, p2_wa, p2_wb, p2_gm)

    # Unpack Block 3 (multi_cells)
    n3, n3t = struct.unpack_from("<II", b3_raw, 0)
    o3 = 8
    m3_tag = np.frombuffer(b3_raw, dtype="<u1", count=n3, offset=o3)
    o3 += n3
    m3_kind = np.frombuffer(b3_raw, dtype="<u1", count=n3, offset=o3)
    o3 += n3
    m3_pid, o3 = _unshuf(b3_raw, o3, n3, "<u2")
    m3_rid, o3 = _unshuf(b3_raw, o3, n3, "<u4")
    m3_nt = np.frombuffer(b3_raw, dtype="<u1", count=n3, offset=o3)
    o3 += n3
    m3_nm = np.frombuffer(b3_raw, dtype="<u1", count=n3, offset=o3)
    o3 += n3
    m3_gm, o3 = _unshuf(b3_raw, o3, n3, "<f8")
    m3_ids, o3 = _unshuf(b3_raw, o3, n3t, "<u4")
    m3_w, o3 = _unshuf(b3_raw, o3, n3t, "<f8")
    _require(o3 == len(b3_raw), "CBV1 Block 3 trailing bytes")
    b3 = (m3_tag, m3_kind, m3_pid, m3_rid, m3_nt, m3_nm, m3_gm, m3_ids, m3_w)

    paths = [tuple((int(a), int(s)) for a, s in p) for p in hdr["paths"]]
    return hdr, paths, b1_raw, b2, b3


# ---------------------------------------------------------------------------
# Fresh Taylor model & unified source bank builder
# ---------------------------------------------------------------------------

def _ff(a, b, c, k, u):
    h = a + b + c - 3
    return 2 * k * u**3 + h * u * u + 2 * k * (h - 3) * u + h * h - 2 * h + 4 * k * k + 1 - a * b * c


def _bisect_root(a, b, c, k, u_lo: Q, bits: int = 40):
    lo, hi = u_lo, Q(-1, 2)
    if _ff(a, b, c, k, lo) > 0 or _ff(a, b, c, k, hi) < 0:
        raise ArithmeticError("root not bracketed")
    for _ in range(bits):
        mid = (lo + hi) / 2
        if _ff(a, b, c, k, mid) <= 0:
            lo = mid
        else: hi = mid
    return lo, hi


def _polyval(data, args):
    pp = [{0: 1, 1: x} for x in args]
    out = 0
    for powers, coef in data:
        t = coef
        for i, n in enumerate(powers):
            if n not in pp[i]:
                pp[i][n] = args[i] ** n
            t = t * pp[i][n]
        out = out + t
    return out


class _FreshModel:
    def __init__(self, family: str, box_spec: dict[str, Any]):
        iv = _W["iv"]
        te = _W["tm_engine"]
        I = iv.I
        TM = te.TM
        CT = te.CT
        raw_box = box_spec["box"]
        self.degree = int(box_spec.get("degree", 6))
        self.consts = [len(e) > 2 and e[2] == "const" for e in raw_box]
        self.d = sum(1 for z in self.consts if not z)
        self.box = tuple((Q(e[0]), Q(e[1])) for e in raw_box)
        self.zeta_raw = box_spec.get("zeta", [["-1/13", "1/13"]] * 3)

        a_min, k_max, u_lo_q, u_lo_dn = FAMILY_DOMAIN[family]
        _require(
            len(self.box) == 4 and all(a_min <= l <= h <= 4 for l, h in self.box[:3])
            and 1 <= self.box[3][0] < self.box[3][1] <= k_max and not self.consts[3],
            f"{family}: box outside family domain",
        )
        self.cinfo = _W["ctx_cache"][(self.d, self.degree)]
        ctx = self.cinfo["ctx"]
        self.ctx = ctx

        vals = []
        ax = 0
        for bounds, isconst in zip(self.box, self.consts):
            if isconst:
                vals.append(TM(ctx, I(bounds[0], bounds[1])))
            else:
                vals.append(ctx.variable(ax, *bounds))
                ax += 1
        a, b, c, kap = vals

        kr = kap.range()
        kr = I(max(1.0, float(kr.l)), float(kr.h))
        _require(Q(float(kr.h)) <= k_max + Q(1, 1 << 40), "Taylor physical spectral cover")
        kr = I(max(Q(1), Q(float(kr.l))), min(k_max, Q(float(kr.h))))

        f_poly, fu_poly = _W["root_polys"]
        off = [a - 4, b - 4, c - 4]
        ko = kap - 1
        midpoint = [(l + h) / 2 for l, h in self.box]
        rl, rh = _bisect_root(*midpoint[:3], midpoint[3], u_lo_q, bits=64)
        uf = ctx.proposal(float((rl + rh) / 2 + Q(1, 2)))
        f_args = [ctx.proposal(x) for x in off]
        kf = ctx.proposal(ko)
        for _ in range(5):
            uf = uf - _polyval(f_poly, f_args + [uf, kf]) / _polyval(fu_poly, f_args + [uf, kf])
        uq = uf.exact()
        residual = _polyval(f_poly, off + [uq, ko])
        ur = uq.range() - I(Q(1, 2))
        uu = I(min(float(ur.l), u_lo_dn), max(float(ur.h), -0.5))
        h_r = a.range() + b.range() + c.range() - 3
        fui = 6 * kr * uu.square() + 2 * h_r * uu + 2 * kr * (h_r - 3)
        _require(float(fui.l) > 0.0, "Taylor root residual denominator")
        er = residual.range() / I(fui.l, fui.h)
        uoff = TM.from_coefficients(ctx, uq.lo, uq.hi, -er)
        u = uoff - I(Q(1, 2))

        ul = _bisect_root(*(t[0] for t in self.box[:3]), Q(float(kr.h)), u_lo_q, bits=48)[0]
        uh = _bisect_root(*(t[1] for t in self.box[:3]), Q(float(kr.l)), u_lo_q, bits=48)[1]
        _require(u_lo_q <= ul <= uh <= Q(-1, 2), "Taylor root branch bound")

        ell = ((4 - u * u) / 15).sqrt()
        self.lam = CT(ctx, u, ell * I(15).sqrt()) / 2
        self.kap = kap
        env = {"RJ": lambda x: TM(ctx, x), "I": I}
        exec(_W["cm_code"], env)
        eoff = (TM(ctx, Q(1, 4)) - u * u) / (15 * (ell + I(Q(1, 2))))
        evals = env["evaluate"](a - 4, b - 4, c - 4, uoff, kap - 1, eoff)

        out_mats = {}
        pos = 0
        rt = I(15).sqrt()
        for name in _W["cm_names"]:
            rows = []
            for _ in range(3):
                row = []
                for _ in range(3):
                    re_v, im_v, den_v = evals[pos:pos + 3]
                    pos += 3
                    row.append(CT(ctx, re_v / den_v, (im_v / den_v) * rt))
                rows.append(row)
            out_mats[name] = te.mat(ctx, rows)

        self.H = out_mats["H"]
        self.J = out_mats["J"]
        self.P = out_mats["P"]
        self.Dp = out_mats["Dp"]
        self.Q = te.eye_t(ctx) - self.P
        self.angles = [a, b, c]
        self.gens = [out_mats["R0"], out_mats["R1"], out_mats["R2"]]
        self.powers = {0: te.eye_t(ctx)}
        self.pairs_cache: dict[int, Any] = {}
        self.raw_cache: dict[Any, Any] = {}
        self.short_cache: dict[int, Any] = {}
        self.tb_cache: dict[int, list[Any]] = {}
        self.path_weights_cache: dict[int, Any] = {}

    def zeta(self, nu: int) -> tuple[Q, Q] | None:
        z = self.zeta_raw[nu]
        if z is None:
            return None
        lo, hi = Q(z[0]), Q(z[1])
        _require(Q(-1, 13) <= lo < hi <= Q(1, 13), "tail interval outside [-1/13, 1/13]")
        return lo, hi

    def zeta_strings(self):
        return [None if self.zeta(nu) is None else [str(z) for z in self.zeta(nu)] for nu in range(3)]  # type: ignore[misc]

    def power(self, k_val: int):
        if k_val not in self.powers:
            te = _W["tm_engine"]
            TM = te.TM
            ctx = self.ctx
            n_val = abs(k_val)
            sig = 1 if k_val > 0 else -1
            tc, uc = _W["CU"][n_val]
            t_p = TM(ctx, tc[-1])
            for qv in tc[-2::-1]:
                t_p = t_p * (self.kap - 1) + qv
            u_p = TM(ctx, uc[-1])
            for qv in uc[-2::-1]:
                u_p = u_p * (self.kap - 1) + qv
            self.powers[k_val] = (
                (self.lam if sig > 0 else self.lam.bar()) ** n_val * (t_p * self.Q + sig * self.kap * u_p * self.Dp)
                + (self.lam.bar() if sig > 0 else self.lam) ** (2 * n_val) * self.P
            )
        return self.powers[k_val]

    def pair(self, nu: int):
        if nu not in self.pairs_cache:
            te = _W["tm_engine"]
            r, o = self.gens[nu], self.gens[(nu + 1) % 3]
            T_m = te.mm_t(r, o)
            Ti_m = te.mm_t(o, r)
            self.pairs_cache[nu] = (r, (T_m - Ti_m) / 2, (T_m + Ti_m - 2 * te.eye_t(self.ctx)) / 2, 4 - self.angles[(nu + 2) % 3])
        return self.pairs_cache[nu]

    def get_tail_bernstein(self, index: int) -> list[Any]:
        if index not in self.tb_cache:
            zz = self.zeta(index // 30)
            _require(zz is not None, f"tail chart {index} requested when zeta is None")
            self.tb_cache[index] = _W["tm_geometry"].tail_bernstein(self, index, zz[0], zz[1])
        return self.tb_cache[index]

    def short_form(self, idx_val: int):
        rep = _W["rep_fn"](idx_val)
        if rep not in self.short_cache:
            self.build_sources([idx_val])
        F_m = self.short_cache[rep]
        if idx_val != rep:
            sn = _W["sn"]
            F_m = F_m * _W["iv"].I(Q(float(sn[rep])) / Q(float(sn[idx_val])))
        return F_m

    def build_sources(self, indices: list[int], ext_words: list[str] | None = None):
        iv = _W["iv"]
        te = _W["tm_engine"]
        I = iv.I
        TM = te.TM
        ctx = self.ctx
        short_labels = _W["short_labels"]
        rep_fn = _W["rep_fn"]
        sn = _W["sn"]
        UV = _W["UV"]

        old_indices = [i for i in indices if 0 <= i < 2205]
        ext_indices = [i for i in indices if i >= 4000]
        _require(len(old_indices) + len(ext_indices) == len(indices), "unexpected source index")

        reps_needed = sorted({rep_fn(int(i)) for i in old_indices})
        for rep in reps_needed:
            rawkey = short_labels[rep // 15]
            if rawkey not in self.raw_cache:
                nu, kv, ev = rawkey
                r, A_m, C0_m, d_ang = self.pair(nu)
                cu, cv = UV[abs(kv)]
                U_p = TM(ctx, cu[-1])
                for qv in cu[-2::-1]:
                    U_p = U_p * d_ang + qv
                if kv < 0:
                    U_p = -U_p
                V_p = TM(ctx, cv[-1])
                for qv in cv[-2::-1]:
                    V_p = V_p * d_ang + qv
                G_m = te.eye_t(ctx) - U_p * A_m + V_p * C0_m
                if ev:
                    G_m = te.mm_t(r, G_m)
                self.raw_cache[rawkey] = te.cong_t(self.J, G_m) - self.J

        by_shift: dict[int, list[int]] = {}
        for rep in reps_needed:
            if rep not in self.short_cache:
                by_shift.setdefault(rep % 15 - 7, []).append(rep)
        for shift, rep_list in by_shift.items():
            if shift == 0:
                for rep in rep_list:
                    self.short_cache[rep] = self.raw_cache[short_labels[rep // 15]] / float(sn[rep])
            else:
                F_batch = te.stack_t([self.raw_cache[short_labels[rep // 15]] for rep in rep_list], axis=0)
                C_batch = te.cong_t(F_batch, self.power(-shift))
                for kb, rep in enumerate(rep_list):
                    self.short_cache[rep] = C_batch[kb] / float(sn[rep])

        ext_cache: dict[int, Any] = {}
        if ext_indices:
            _require(ext_words is not None, "ext ID requested without ext_words")
            gens_map = {"S": self.gens[0], "R": self.gens[1], "C": self.gens[2]}

            def _prod(v: str):
                G = None
                for ch in v:
                    G = gens_map[ch] if G is None else te.mm_t(G, gens_map[ch])
                return G

            def _squaring(M, k_p: int):
                out_m = None
                while k_p:
                    if k_p & 1:
                        out_m = M if out_m is None else te.mm_t(out_m, M)
                    k_p >>= 1
                    if k_p:
                        M = te.mm_t(M, M)
                return out_m

            def _two_refl(blk: str):
                for i_s in range(1, len(blk), 2):
                    x_s, y_s = blk[:i_s], blk[i_s:]
                    if len(y_s) % 2 == 1 and x_s == x_s[::-1] and y_s == y_s[::-1]:
                        return x_s, y_s
                return None

            def _uv(k_p: int):
                def mul2x(p):
                    return [2 * (p[i] if i < len(p) else 0) - (p[i - 1] if i >= 1 else 0) for i in range(len(p) + 1)]
                def sub(p, q):
                    return [(p[i] if i < len(p) else 0) - (q[i] if i < len(q) else 0) for i in range(max(len(p), len(q)))]
                U0, U1 = [Q(0)], [Q(1)]
                T0, T1 = [Q(1)], [Q(1), Q(-1, 2)]
                for _ in range(k_p - 1):
                    U0, U1 = U1, sub(mul2x(U1), U0)
                    T0, T1 = T1, sub(mul2x(T1), T0)
                one_minus = sub([Q(1)], T1)
                _require(one_minus[0] == 0, "T_k(1) = 1")
                cu_l, cv_l = U1, [2 * c_v for c_v in one_minus[1:]]
                while len(cu_l) > 1 and cu_l[-1] == 0:
                    cu_l = cu_l[:-1]
                while len(cv_l) > 1 and cv_l[-1] == 0:
                    cv_l = cv_l[:-1]
                return cu_l, cv_l

            def _pol(co, x_t):
                y_t = TM(ctx, co[-1])
                for qv in co[-2::-1]:
                    y_t = y_t * x_t + qv
                return y_t

            def _word_matrix(w: str):
                r_w = w[::-1]
                best = None
                for L_p in range(2, 9):
                    for st_p in range(0, len(r_w) - 2 * L_p + 1):
                        blk = r_w[st_p:st_p + L_p]
                        k_p = 1
                        while r_w[st_p + k_p * L_p:st_p + (k_p + 1) * L_p] == blk:
                            k_p += 1
                        if k_p >= 2 and (best is None or k_p * L_p > best[2] * best[1]):
                            best = (st_p, L_p, k_p)
                if best is None:
                    return _prod(r_w)
                st_p, L_p, k_p = best
                blk = r_w[st_p:st_p + L_p]
                M_b = _prod(blk)
                sp_r = _two_refl(blk)
                if sp_r is None:
                    pw = _squaring(M_b, k_p)
                else:
                    x_s, y_s = sp_r
                    Mi = te.mm_t(_prod(y_s), _prod(x_s))
                    A_b = (M_b - Mi) / 2
                    C0_b = (M_b + Mi - 2 * te.eye_t(ctx)) / 2
                    d_b = 3 - (M_b[0, 0] + M_b[1, 1] + M_b[2, 2]).r
                    cu_b, cv_b = _uv(k_p)
                    pw = te.eye_t(ctx) + _pol(cu_b, d_b) * A_b + _pol(cv_b, d_b) * C0_b
                parts = ([_prod(r_w[:st_p])] if st_p else []) + [pw] + ([_prod(r_w[st_p + k_p * L_p:])] if r_w[st_p + k_p * L_p:] else [])
                G_m = parts[0]
                for X_m in parts[1:]:
                    G_m = te.mm_t(G_m, X_m)
                return G_m

            word_raw: dict[int, Any] = {}
            ext_by_shift: dict[int, list[tuple[int, int]]] = {}
            for eid in sorted(set(ext_indices)):
                c_idx, rem_s = divmod(eid - 4000, 15)
                shift = rem_s - 7
                if c_idx not in word_raw:
                    word_raw[c_idx] = te.cong_t(self.J, _word_matrix(ext_words[c_idx])) - self.J
                ext_by_shift.setdefault(shift, []).append((eid, c_idx))
            norm_ext = float(2.0 ** 13)
            for shift, pairs_ec in ext_by_shift.items():
                if shift == 0:
                    for eid, c_idx in pairs_ec:
                        ext_cache[eid] = word_raw[c_idx] / norm_ext
                else:
                    F_batch = te.stack_t([word_raw[c_idx] for _, c_idx in pairs_ec], axis=0)
                    C_batch = te.cong_t(F_batch, self.power(-shift))
                    for kb, (eid, _) in enumerate(pairs_ec):
                        ext_cache[eid] = C_batch[kb] / norm_ext

        fs = []
        for idx_val in indices:
            if idx_val >= 4000:
                fs.append(ext_cache[idx_val])
            else:
                rep = rep_fn(idx_val)
                F_m = self.short_cache[rep]
                if idx_val != rep:
                    F_m = F_m * I(Q(float(sn[rep])) / Q(float(sn[idx_val])))
                fs.append(F_m)

        return (
            iv.hermitian(iv.stack([x.coefficients() for x in fs], axis=1)),
            iv.hermitian(iv.stack([x.remainder() for x in fs])),
            iv.hermitian(self.H.coefficients()),
            iv.hermitian(self.H.remainder()),
        )


def _pack_forms_to_c(forms: list[Any], K: int, lib: ctypes.CDLL) -> tuple[np.ndarray, np.ndarray]:
    iv = _W["iv"]
    S = len(forms)
    P_c = iv.hermitian(iv.stack([x.coefficients() for x in forms], axis=1))
    E_c = iv.hermitian(iv.stack([x.remainder() for x in forms]))
    P_buf = np.empty((S, K, MAT3_DOUBLES), np.float64)
    E_buf = np.empty((S, MAT3_DOUBLES), np.float64)
    lib.pack_bank_P(_dp(np.ascontiguousarray(P_c.r.l, np.float64)), _dp(np.ascontiguousarray(P_c.r.h, np.float64)),
                    _dp(np.ascontiguousarray(P_c.i.l, np.float64)), _dp(np.ascontiguousarray(P_c.i.h, np.float64)), K, S, P_buf.ctypes.data)
    lib.pack_bank_E(_dp(np.ascontiguousarray(E_c.r.l, np.float64)), _dp(np.ascontiguousarray(E_c.r.h, np.float64)),
                    _dp(np.ascontiguousarray(E_c.i.l, np.float64)), _dp(np.ascontiguousarray(E_c.i.h, np.float64)), S, E_buf.ctypes.data)
    return P_buf, E_buf


def _pack_c_bank(P_c, E_c, H_c, HE_c, K: int, S: int, lib: ctypes.CDLL):
    P_buf = np.empty((S, K, MAT3_DOUBLES), np.float64)
    E_buf = np.empty((S, MAT3_DOUBLES), np.float64)
    H_buf = np.empty((1, K, MAT3_DOUBLES), np.float64)
    HE_buf = np.empty((1, MAT3_DOUBLES), np.float64)
    lib.pack_bank_P(_dp(np.ascontiguousarray(P_c.r.l, np.float64)), _dp(np.ascontiguousarray(P_c.r.h, np.float64)),
                    _dp(np.ascontiguousarray(P_c.i.l, np.float64)), _dp(np.ascontiguousarray(P_c.i.h, np.float64)), K, S, P_buf.ctypes.data)
    lib.pack_bank_E(_dp(np.ascontiguousarray(E_c.r.l, np.float64)), _dp(np.ascontiguousarray(E_c.r.h, np.float64)),
                    _dp(np.ascontiguousarray(E_c.i.l, np.float64)), _dp(np.ascontiguousarray(E_c.i.h, np.float64)), S, E_buf.ctypes.data)
    lib.pack_bank_P(_dp(np.ascontiguousarray(H_c.r.l.reshape(K, 1, 3, 3), np.float64)), _dp(np.ascontiguousarray(H_c.r.h.reshape(K, 1, 3, 3), np.float64)),
                    _dp(np.ascontiguousarray(H_c.i.l.reshape(K, 1, 3, 3), np.float64)), _dp(np.ascontiguousarray(H_c.i.h.reshape(K, 1, 3, 3), np.float64)), K, 1, H_buf.ctypes.data)
    lib.pack_bank_E(_dp(np.ascontiguousarray(HE_c.r.l.reshape(1, 3, 3), np.float64)), _dp(np.ascontiguousarray(HE_c.r.h.reshape(1, 3, 3), np.float64)),
                    _dp(np.ascontiguousarray(HE_c.i.l.reshape(1, 3, 3), np.float64)), _dp(np.ascontiguousarray(HE_c.i.h.reshape(1, 3, 3), np.float64)), 1, HE_buf.ctypes.data)
    return P_buf, E_buf, H_buf, HE_buf


# ---------------------------------------------------------------------------
# Exact Coxeter order-pattern & coherence helpers
# ---------------------------------------------------------------------------

def _box_order_pattern(box_spec: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    enc = _W["enc_angles"]
    tail30_lo = Q(791, 200)
    ords: list[int | None] = []
    for ax in range(3):
        e = box_spec["box"][ax]
        lo, hi = Q(e[0]), Q(e[1])
        if len(e) == 3 and e[2] == "const":
            matches = [m for m, (ml, mh) in enc.items() if lo <= ml and mh <= hi]
            _require(len(matches) == 1, f"ambiguous/missing const order on ax={ax}: {matches}")
            ords.append(matches[0])
        else:
            _require(len(e) == 2 and tail30_lo <= lo < hi <= Q(4), f"invalid generic box axis {ax}: {e}")
            ords.append(None)
    return (ords[0], ords[1], ords[2])


def _get_pat_info(pat: tuple[int | None, int | None, int | None]):
    cache = _W["pat_cache"]
    info = cache.get(pat)
    if info is None:
        ts = _W["tits_stars"]
        w_grp = ts.Cox(*pat)
        kn_ids = frozenset(i for i in range(2205) if w_grp.in_k(ts._SHORT_WORDS[i]))
        knl = frozenset(i // 15 for i in kn_ids)
        lbl_stars = {
            lidx: (None if lidx in knl else frozenset(w_grp.star_scan(ts._LABEL_WORDS[lidx]).keys()))
            for lidx in range(147)
        }
        star_of_pat = [
            None if lbl_stars[i // 15] is None else frozenset((nu, a_s + (i % 15 - 7)) for nu, a_s in lbl_stars[i // 15])
            for i in range(2205)
        ]
        ck_pat = [None if i in kn_ids else w_grp.coset_key(ts._SHORT_WORDS[i]) for i in range(2205)]
        ck_to_word: dict[str, str] = {}
        for i in range(2205):
            ck_v = ck_pat[i]
            if ck_v is not None and ck_v not in ck_to_word:
                ck_to_word[ck_v] = ts._SHORT_WORDS[i]
        info = (w_grp, kn_ids, knl, star_of_pat, ck_pat, ck_to_word)
        cache[pat] = info
    return info


def _get_ext_cks(pat: tuple[int | None, int | None, int | None], ext_words: list[str] | None) -> frozenset[str]:
    if not ext_words:
        return frozenset()
    key = (pat, tuple(ext_words))
    cache = _W["ext_ck_cache"]
    res = cache.get(key)
    if res is None:
        w_grp = _get_pat_info(pat)[0]
        res = frozenset(w_grp.coset_key(ew) for ew in ext_words)
        cache[key] = res
    return res


def _is_coherent_words(
    pat: tuple[int | None, int | None, int | None],
    w_grp,
    u_w: str,
    v_w: str,
    ext_key: tuple[str, ...],
    ext_cks: frozenset[str],
) -> bool:
    cache = _W["coh_word_cache"]
    ckey = (pat, ext_key, u_w, v_w)
    hit = cache.get(ckey)
    if hit is not None:
        return hit
    ts = _W["tits_stars"]
    prod = ts.fred(ts.inv(u_w) + v_w)
    ans = False
    if w_grp.in_k(prod) or w_grp.star_scan(prod):
        ans = True
    elif ext_cks:
        for sg, blk in ((+1, "SRC"), (-1, "CRS")):
            cur = w_grp.nf(prod)
            t = 0
            while t <= 20:
                if not (sg == -1 and t == 0):
                    if w_grp.coset_key(cur) in ext_cks:
                        ans = True
                        break
                row = w_grp.row_scan(cur)
                if all(w_grp.lstable(cc, sg) for _, _, cc in row):
                    break
                t += 1
                cur = w_grp.nf(blk + cur)
            if ans:
                break
    if len(cache) > 200000:
        cache.clear()
    cache[ckey] = ans
    return ans


def _source_word_any(sid: int, ext_words: list[str] | None) -> str:
    ts = _W["tits_stars"]
    if 0 <= sid < 2205:
        return ts._SHORT_WORDS[sid]
    _require(ext_words is not None and sid >= 4000, f"invalid source id {sid}")
    c_i, rem_s = divmod(sid - 4000, 15)
    _require(0 <= c_i < len(ext_words), f"ext source id out of range {sid}")
    return ts.fred(ts.b_word(rem_s - 7) + ext_words[c_i])


def _is_coherent_ids(
    pat: tuple[int | None, int | None, int | None],
    w_grp,
    u_id: int,
    s_id: int,
    star_of_pat,
    ext_words: list[str] | None,
    ext_key: tuple[str, ...],
    ext_cks: frozenset[str],
) -> bool:
    if u_id < 2205 and s_id < 2205:
        su = star_of_pat[u_id]
        ss = star_of_pat[s_id]
        if su is not None and ss is not None and (su & ss):
            return True
    return _is_coherent_words(
        pat, w_grp,
        _source_word_any(u_id, ext_words),
        _source_word_any(s_id, ext_words),
        ext_key, ext_cks,
    )


# ---------------------------------------------------------------------------
# Unified CBV1 Verifiers: Block 1 (tree_pairs), Block 2 (pair_cells), Block 3 (multi_cells), Path, Polar
# ---------------------------------------------------------------------------

def _verify_block1_tree_pairs(
    model: _FreshModel, P_root: np.ndarray, E_root: np.ndarray, H_root: np.ndarray, HE_root: np.ndarray,
    src_map_root: np.ndarray, used_sources: np.ndarray,
    basic_hdr: dict[str, Any], paths_dict: list[tuple], b1_raw: bytes,
) -> dict[str, Any]:
    lib = _W["lib"]
    keys = _W["keys"]
    cinfo = model.cinfo
    d = model.d
    N = model.degree
    K = model.ctx.K

    k_sha, b_sha = basic_hdr["canonical_keys_sha256"], basic_hdr["bindings_sha256"]
    _require((k_sha, b_sha) == _W["key_digest"], "canonical key digest mismatch")
    _require(keys[basic_hdr["unresolved"]].tolist() == basic_hdr["unresolved_keys"], "unresolved keys mismatch")

    all_ids, all_meth, all_wa, all_wb, all_gm = _unpack_tree_pairs(b1_raw, int(basic_hdr["total_rows"]), lib)
    count = int(basic_hdr["canonical_pairs"])
    unresolved = basic_hdr["unresolved"]
    paths = [paths_dict[pid] for pid in basic_hdr["tree_paths"]]
    path_set = set(paths)
    _require(len(path_set) == len(paths) and () in path_set, "duplicate paths or missing root")

    by_parent: dict[tuple, list[tuple]] = {}
    for p in paths:
        _require(all(0 <= a < d and s in (0, 1) for a, s in p), "bad tree path step")
        if p:
            _require(p[:-1] in path_set, "orphan path")
            by_parent.setdefault(p[:-1], []).append(p)
    children = {p: sorted(by_parent.get(p, ())) for p in paths}
    for p, kids in children.items():
        if kids:
            _require(len(kids) == 2 and kids[0][-1][0] == kids[1][-1][0] and {c[-1][1] for c in kids} == {0, 1}, "bad siblings")
    order: list[tuple] = []
    def dfs(p):
        order.append(p)
        for ch in children[p]:
            dfs(ch)
    dfs(())
    _require(order == paths, "basic tree not in DFS order")

    bypath: dict[tuple, list[tuple[slice, Any]]] = {}
    pos = 0
    for nrows, pid, orig_node_idx in basic_hdr["batches"]:
        sl = slice(pos, pos + nrows)
        pos += nrows
        bypath.setdefault(paths_dict[pid], []).append((sl, orig_node_idx))
    _require(pos == len(all_ids), "batch slice census")

    depth = max(map(len, paths))
    denom = 1 << depth
    mass = np.zeros(count, dtype=np.int64)
    accepted_by_path: dict[tuple, np.ndarray] = {}
    for p in paths:
        bs = bypath.get(p, [])
        if bs:
            acc = np.concatenate([all_ids[sl] for sl, _ in bs])
            _require(len(np.unique(acc)) == len(acc), "duplicate accepted row")
            mass[acc] += 1 << (depth - len(p))
            accepted_by_path[p] = acc
        else:
            accepted_by_path[p] = np.empty(0, dtype=np.int64)

    # Exact ancestor-descendant exclusion along the DFS tree (sibling subtrees are already disjoint)
    seen_branch = np.zeros(count, dtype=np.uint8)
    def _dfs_disjoint(p: tuple) -> None:
        acc = accepted_by_path[p]
        if len(acc):
            _require(not bool(np.any(seen_branch[acc])), "Block 1 ancestor-descendant overlap")
            seen_branch[acc] = 1
        for ch in children[p]:
            _dfs_disjoint(ch)
        if len(acc):
            seen_branch[acc] = 0
    _dfs_disjoint(())

    _require(len(set(unresolved)) == len(unresolved) and all(0 <= int(u) < count for u in unresolved), "invalid unresolved list")
    un = np.zeros(count, dtype=bool)
    if unresolved:
        un[unresolved] = True
    _require(bool(np.all(mass[~un] == denom)) and bool(np.all(mass[un] < denom)), "basic exact dyadic cover mass failed")

    sub_sources: dict[tuple, np.ndarray] = {}
    for p in reversed(paths):
        parts = []
        if len(accepted_by_path[p]):
            parts.append(np.unique(keys[accepted_by_path[p]]))
        for ch in children[p]:
            if len(sub_sources[ch]):
                parts.append(sub_sources[ch])
        sub_sources[p] = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)

    lin_idx = cinfo["lin_idx"]
    deg_ge2 = cinfo["deg_ge2"]
    is_even = cinfo["is_even"]
    exp_flat = cinfo["exp_flat"]
    uw_lo = cinfo["uw_lo"]
    uw_hi = cinfo["uw_hi"]
    restrict_tabs = cinfo["restrict"]
    max_src = int(len(src_map_root))

    pending = {(): (P_root, E_root, H_root, used_sources, src_map_root)}
    verified_rows = 0
    min_det = ctypes.c_double(math.inf)

    for node_index, path in enumerate(paths):
        P_cur, E_cur, H_cur, src_ids, src_map = pending.pop(path)
        S_cur = len(src_ids)
        batches = bypath.pop(path, [])
        if batches:
            has_fast = any(bool(np.any(all_meth[sl] == 0)) for sl, _ in batches)
            if has_fast:
                L_cur = np.empty((S_cur, d + 1, MAT3_DOUBLES), np.float64)
                N_cur = np.empty((S_cur, MAT3_DOUBLES), np.float64)
                HL_cur = np.empty((1, d + 1, MAT3_DOUBLES), np.float64)
                HN_cur = np.empty((1, MAT3_DOUBLES), np.float64)
                lib.bank_build_LN(P_cur.ctypes.data, E_cur.ctypes.data, S_cur, K, d, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), L_cur.ctypes.data, N_cur.ctypes.data)
                lib.bank_build_LN(H_cur.ctypes.data, HE_root.ctypes.data, 1, K, d, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), HL_cur.ctypes.data, HN_cur.ctypes.data)
            else:
                L_cur = N_cur = HL_cur = HN_cur = np.empty(1, np.float64)

            for sl, orig_node_idx in batches:
                if orig_node_idx is not None:
                    _require(orig_node_idx == node_index, "node_index mismatch")
                ids = all_ids[sl]
                n = len(ids)
                pairs = keys[ids]
                pa = np.ascontiguousarray(src_map[pairs[:, 0]], np.int32)
                pb = np.ascontiguousarray(src_map[pairs[:, 1]], np.int32)
                n_fail = lib.verify_basic_batch(
                    P_cur.ctypes.data, E_cur.ctypes.data, L_cur.ctypes.data, N_cur.ctypes.data,
                    H_cur.ctypes.data, HE_root.ctypes.data, HL_cur.ctypes.data, HN_cur.ctypes.data,
                    K, d, N, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), _i32p(exp_flat), _dp(uw_lo), _dp(uw_hi),
                    n, _i32p(pa), _i32p(pb), _u8p(np.ascontiguousarray(all_meth[sl], np.uint8)),
                    _dp(np.ascontiguousarray(all_wa[sl], np.float64)), _dp(np.ascontiguousarray(all_wb[sl], np.float64)),
                    _dp(np.ascontiguousarray(all_gm[sl], np.float64)), ctypes.byref(min_det),
                )
                _require(n_fail == 0, f"Block 1 failed on {n_fail} rows at node {node_index}")
                verified_rows += n

        for child in children[path]:
            keep_src = sub_sources[child]
            S_sub = len(keep_src)
            if S_sub == 0:
                pending[child] = (np.empty((0, K, MAT3_DOUBLES), np.float64), np.empty((0, MAT3_DOUBLES), np.float64), H_cur, keep_src, src_map)
                continue
            loc_idx = src_map[keep_src]
            P_sub = np.ascontiguousarray(P_cur[loc_idx])
            E_sub = np.ascontiguousarray(E_cur[loc_idx])
            sub_map = np.full(max_src, -1, np.int32)
            sub_map[keep_src] = np.arange(S_sub, dtype=np.int32)
            ax, side = child[-1]
            sk, dk, wl, wh = restrict_tabs[(ax, side)]
            P_ch = np.empty((S_sub, K, MAT3_DOUBLES), np.float64)
            H_ch = np.empty((1, K, MAT3_DOUBLES), np.float64)
            lib.bank_restrict_sparse(P_sub.ctypes.data, S_sub, K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), P_ch.ctypes.data)
            lib.bank_restrict_sparse(H_cur.ctypes.data, 1, K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), H_ch.ctypes.data)
            pending[child] = (P_ch, E_sub, H_ch, keep_src, sub_map)

    _require(not pending and not bypath and verified_rows == len(all_ids), "incomplete Block 1 replay")
    return {"rows": verified_rows, "min_det": min_det.value, "unresolved": [int(u) for u in unresolved]}


def _zmax_upper(dlo: Q, dhi: Q) -> Q:
    _require(Q(791, 200) <= dlo <= dhi <= 4, "generic tail chart angle bound")
    slo = (4 - dhi) / dhi
    shi = (4 - dlo) / dlo
    Dh = sum(math.comb(13, 2 * i) * (shi if i % 2 == 0 else slo) ** i * ((-1) ** i) for i in range(7))
    Nl = sum(math.comb(13, 2 * i + 1) * (slo if i % 2 == 0 else shi) ** i * ((-1) ** i) for i in range(7))
    _require(Nl > 0 and Dh > 0, "tail coordinate bound")
    return Dh / Nl


def _verify_block2_pair_cells(
    model: _FreshModel, hdr: dict[str, Any], paths_dict: list[tuple], b2,
    P_full: np.ndarray, E_full: np.ndarray, H_root: np.ndarray, HE_root: np.ndarray,
    id_to_loc: dict[int, int], L_time,
    pat_info, ext_words: list[str] | None,
) -> dict[str, Any]:
    """ONE unified C11 verifier for ALL Block 2 2-term float64 cells (ext N.3t, tail_short, tail_tail, time, ext T/C/M)."""
    lib = _W["lib"]
    cinfo = model.cinfo
    d = model.d
    N = model.degree
    K = model.ctx.K
    lin_idx = cinfo["lin_idx"]
    deg_ge2 = cinfo["deg_ge2"]
    is_even = cinfo["is_even"]
    exp_flat = cinfo["exp_flat"]
    uw_lo = cinfo["uw_lo"]
    uw_hi = cinfo["uw_hi"]
    restrict_tabs = cinfo["restrict"]

    p2_tag, p2_pid, p2_rid, p2_a, p2_b, p2_wa, p2_wb, p2_gm = b2

    # 1. Independently validate tail_short & tail_tail catalogues + excused + vacuity!
    var_axes = [e for e, c in enumerate(model.consts) if not c]
    tail_orig_map: dict[int, np.ndarray] = {}
    tail_pairs_map: dict[int, np.ndarray] = {}
    vac_mass: dict[int, dict[int, Q]] = {TAG_TAIL_SHORT: {}, TAG_TAIL_TAIL: {}}

    for tag_v, kind_s, key_s, base_orig in (
        (TAG_TAIL_SHORT, "short", "tail_short", _W["t_short_orig"]),
        (TAG_TAIL_TAIL, "tail", "tail_tail", _W["t_tail_orig"]),
    ):
        tmeta = hdr[key_s]
        has = [model.zeta(nu) is not None for nu in range(3)]
        orig = base_orig[np.array([
            has[(int(r[0]) // 15) // 2] and (kind_s == "short" or has[(int(r[1]) // 15) // 2])
            for r in base_orig
        ], dtype=bool)]
        if kind_s == "short":
            exc_k = tmeta.get("excused_k_names", [])
            exc_own = tmeta.get("excused_exact_own_star", [])
            if exc_k:
                for sid in sorted({int(e["short"]) for e in exc_k}):
                    loc = id_to_loc[sid]
                    Ps = P_full[loc]
                    Es = E_full[loc]
                    for m_idx in range(9):
                        _require(float(np.max(Ps[:, m_idx * 4 + 0])) <= 1e-10 and float(np.min(Ps[:, m_idx * 4 + 1])) >= -1e-10, "excused k_name")
                        _require(float(Es[m_idx * 4 + 0]) <= 1e-10 and float(Es[m_idx * 4 + 1]) >= -1e-10, "excused k_name rem")
                exck_p = {(int(e["tail"]), int(e["short"])) for e in exc_k}
                orig = orig[np.array([(int(a), int(b)) not in exck_p for a, b in orig], dtype=bool)]
            if exc_own:
                dihed = ({'S', 'R'}, {'R', 'C'}, {'C', 'S'})
                for e in exc_own:
                    nu = int(e["nu"])
                    _require((int(e["tail"]) // 15) // 2 == nu and set(e["d"]) <= dihed[nu], "bad excused own_star")
                exco_p = {(int(e["tail"]), int(e["short"])) for e in exc_own}
                orig = orig[np.array([(int(a), int(b)) not in exco_p for a, b in orig], dtype=bool)]
        pairs = orig.copy()
        for row in pairs:
            j = int(row[1] % 15) - 7
            row -= (j // 2)
        _require(len(pairs) == int(tmeta["pairs"]), f"{key_s} pair count mismatch")
        if len(pairs):
            _require(tmeta["tail_intervals"] == model.zeta_strings(), f"{key_s} zeta mismatch")
            _require(
                _sha256_bytes(pairs.astype("<i8").tobytes()) == tmeta["pairs_sha256"]
                and _sha256_bytes(orig.astype("<i8").tobytes()) == tmeta["original_pairs_sha256"],
                f"{key_s} pairs/orig sha256 mismatch",
            )
        tail_orig_map[tag_v] = orig
        tail_pairs_map[tag_v] = pairs

        for pid, row_id, reasons in tmeta.get("vacuous", []):
            path_t = paths_dict[pid]
            row_id = int(row_id)
            _require(bool(reasons), "empty vacuous reason")
            iv_map = {e: [model.box[e][0], model.box[e][1]] for e in var_axes}
            zf = [[Q(0), Q(1)], [Q(0), Q(1)]]
            for ax, side in path_t:
                t_iv = iv_map[var_axes[ax]] if ax < d else zf[ax - d]
                mid = (t_iv[0] + t_iv[1]) / 2
                if side == 0:
                    t_iv[1] = mid
                else:
                    t_iv[0] = mid
            o_row = orig[row_id]
            for chart_k, _zstr in reasons:
                nu = (int(o_row[int(chart_k)]) // 15) // 2
                e_box = {0: 2, 1: 0, 2: 1}[nu]
                _require(e_box in iv_map, "vacuous on const axis")
                Z = _zmax_upper(iv_map[e_box][0], iv_map[e_box][1])
                zlo, zhi = model.zeta(nu)  # type: ignore[misc]
                a_z = zlo + (zhi - zlo) * zf[int(chart_k)][0]
                b_z = zlo + (zhi - zlo) * zf[int(chart_k)][1]
                _require(a_z > Z or b_z < -Z, f"{key_s} vacuity unproved")
            vac_mass[tag_v][row_id] = vac_mass[tag_v].get(row_id, Q(0)) + Q(1, 1 << len(path_t))

    # 2. Build auxiliary forms (3000: 4J-L, 3001: 4J+L, 3002: 2J+H*mu) + cached tail Bernstein banks
    mu = 40 / (model.kap * _W["iv"].I(15).sqrt())
    P_aux, E_aux = _pack_forms_to_c([4 * model.J - L_time, 4 * model.J + L_time, 2 * model.J + model.H * mu], K, lib)

    def get_plain_PE(sid: int) -> tuple[np.ndarray, np.ndarray]:
        if 3000 <= sid <= 3002:
            i = sid - 3000
            return P_aux[i:i + 1], E_aux[i:i + 1]
        loc = id_to_loc[sid]
        return P_full[loc:loc + 1], E_full[loc:loc + 1]

    tb_c_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    def get_tail_PE(tid: int) -> tuple[np.ndarray, np.ndarray]:
        if tid not in tb_c_cache:
            tb_c_cache[tid] = _pack_forms_to_c(model.get_tail_bernstein(tid), K, lib)
        return tb_c_cache[tid]

    # 3. Verify exact unit cover mass, subcell interior disjointness, and obligation completeness for Block 2!
    _, _kn_ids, knl, _, _, _ = pat_info
    ext_meta = hdr.get("ext")
    if not ext_words:
        _require(
            ext_meta is None or all(int(ext_meta.get(k, 0)) == 0 for k in ("n3_count", "t_count", "c_count", "m_count")),
            "unexpected ext metadata without ext_words",
        )
    expected_counts = {
        TAG_TAIL_SHORT: int(hdr["tail_short"]["pairs"]),
        TAG_TAIL_TAIL: int(hdr["tail_tail"]["pairs"]),
        TAG_TIME: len(hdr["time_rows"]),
        TAG_EXT_N3: int(ext_meta["n3_count"]) if (ext_words and ext_meta) else 0,
        TAG_EXT_T: int(ext_meta["t_count"]) if (ext_words and ext_meta) else 0,
        TAG_EXT_C: int(ext_meta["c_count"]) if (ext_words and ext_meta) else 0,
        TAG_EXT_M: int(ext_meta["m_count"]) if (ext_words and ext_meta) else 0,
    }
    masses: dict[int, list[Q]] = {t: [Q(0)] * cnt for t, cnt in expected_counts.items()}
    b2_paths_by_key: dict[tuple[int, int], list[tuple]] = {}
    for tag_v, key_s in ((TAG_TAIL_SHORT, "tail_short"), (TAG_TAIL_TAIL, "tail_tail")):
        for pid, row_id, _ in hdr[key_s].get("vacuous", []):
            rid = int(row_id)
            _require(0 <= rid < expected_counts[tag_v], f"Block 2 vacuous rid out of range tag={tag_v}")
            b2_paths_by_key.setdefault((tag_v, rid), []).append(paths_dict[int(pid)])
        for rid, vm in vac_mass[tag_v].items():
            masses[tag_v][rid] += vm

    # Group Block 2 rows by (tag, pid) while verifying per-rid target consistency and obligation sets!
    groups: dict[tuple[int, int], list[int]] = {}
    rid_pair_seen: dict[tuple[int, int], tuple[int, int]] = {}
    got_time: set[tuple[int, int]] = set()
    got_ext_m: set[tuple[int, int]] = set()
    got_ext_c: set[tuple[int, int]] = set()
    got_ext_t: set[tuple[int, int]] = set()
    n3_pairs: set[tuple[int, int]] = set()

    for idx in range(len(p2_tag)):
        t_v = int(p2_tag[idx])
        _require(t_v in expected_counts, f"Block 2 unexpected tag={t_v}")
        if not ext_words:
            _require(t_v not in (TAG_EXT_N3, TAG_EXT_T, TAG_EXT_C, TAG_EXT_M), f"Block 2 ext tag={t_v} without ext_words")
        pid = int(p2_pid[idx])
        rid = int(p2_rid[idx])
        _require(0 <= rid < expected_counts[t_v], f"Block 2 rid out of range tag={t_v} rid={rid}")
        a_v = int(p2_a[idx])
        b_v = int(p2_b[idx])
        key_tr = (t_v, rid)
        prev_ab = rid_pair_seen.get(key_tr)
        if prev_ab is None:
            rid_pair_seen[key_tr] = (a_v, b_v)
        else:
            _require(prev_ab == (a_v, b_v), f"Block 2 inconsistent target on tag={t_v} rid={rid}")
        pt_v = paths_dict[pid]
        b2_paths_by_key.setdefault(key_tr, []).append(pt_v)
        masses[t_v][rid] += Q(1, 1 << len(pt_v))
        # Cross-check tail_short/tail_tail src_a, src_b match reconstructed pairs[rid]
        if t_v in (TAG_TAIL_SHORT, TAG_TAIL_TAIL):
            pr = tail_pairs_map[t_v][rid]
            _require(a_v == int(pr[0]) and b_v == int(pr[1]), "tail pair id tamper")
        elif t_v == TAG_TIME:
            _require(a_v in (3000, 3001), f"Block 2 TIME bad src_a={a_v}")
            got_time.add((a_v, b_v))
        elif t_v == TAG_EXT_M:
            got_ext_m.add((a_v, b_v))
        elif t_v == TAG_EXT_C:
            got_ext_c.add((a_v, b_v))
        elif t_v == TAG_EXT_T:
            got_ext_t.add((a_v, b_v))
        elif t_v == TAG_EXT_N3:
            n3_pairs.add((a_v, b_v))
        groups.setdefault((t_v, pid), []).append(idx)

    for (t_v, rid), plist in b2_paths_by_key.items():
        _require_disjoint_dyadic_paths(plist, f"Block 2 subcell overlap tag={t_v} rid={rid}")
    for t_v, mlist in masses.items():
        _require(all(m == 1 for m in mlist), f"Block 2 cover mass != 1 for tag={t_v}")

    # Reconstruct and enforce exact obligation sets for TAG_TIME and TAG_EXT_{M,C,T}!
    active_t_charts = [nu * 2 + e for nu in range(3) if model.zeta(nu) is not None for e in range(2)]
    exp_time: set[tuple[int, int]] = set()
    for lidx in range(147):
        if lidx not in knl:
            exp_time.add((3000, lidx * 15 + 7))
            exp_time.add((3001, lidx * 15 + 7))
    for no in active_t_charts:
        exp_time.add((3000, 2205 + 5 * no))
        exp_time.add((3001, 2205 + 5 * no))
    _require(got_time == exp_time, f"Block 2 TAG_TIME obligation mismatch (got {len(got_time)}, expected {len(exp_time)})")

    if ext_words:
        n_ext = len(ext_words)
        exp_m = {(4000 + 15 * c + 7, 3002) for c in range(n_ext)}
        exp_c = {(s_id, 4000 + 15 * c + 7) for c in range(n_ext) for s_id in (3000, 3001)}
        exp_t = {(no * 15 + 7, 4000 + 15 * c + j) for no in active_t_charts for c in range(n_ext) for j in range(15)}
        _require(got_ext_m == exp_m, f"Block 2 TAG_EXT_M obligation mismatch ({len(got_ext_m)} vs {len(exp_m)})")
        _require(got_ext_c == exp_c, f"Block 2 TAG_EXT_C obligation mismatch ({len(got_ext_c)} vs {len(exp_c)})")
        _require(got_ext_t == exp_t, f"Block 2 TAG_EXT_T obligation mismatch ({len(got_ext_t)} vs {len(exp_t)})")

    # 4. Run ONE unified C11 verify_basic_batch loop across all (tag, pid) groups!
    controls_checked = 0
    min_det = ctypes.c_double(math.inf)
    dummy = np.empty(1, np.float64)

    for (t_v, pid), idxs in groups.items():
        path_t = paths_dict[pid]
        idx_arr = np.asarray(idxs, dtype=np.int64)
        a_arr = p2_a[idx_arr]
        b_arr = p2_b[idx_arr]
        wa_arr = p2_wa[idx_arr]
        wb_arr = p2_wb[idx_arr]
        gm_arr = p2_gm[idx_arr]
        _require(bool(np.all(wa_arr > 0) and np.all(wb_arr > 0) and np.all(gm_arr >= 0)), f"Block 2 signs tag={t_v}")

        # Split path into box steps (ax < d) and zeta steps (ax >= d)
        box_steps = [(ax, sd) for ax, sd in path_t if ax < d]
        z0_steps = [sd for ax, sd in path_t if ax == d]
        z1_steps = [sd for ax, sd in path_t if ax == d + 1]

        Hc = H_root
        for ax, sd in box_steps:
            sk, dk, wl, wh = restrict_tabs[(ax, sd)]
            Hn = np.empty_like(Hc)
            lib.bank_restrict_sparse(Hc.ctypes.data, 1, K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), Hn.ctypes.data)
            Hc = Hn

        if t_v in (TAG_EXT_N3, TAG_EXT_C, TAG_EXT_M):
            used = sorted(set(a_arr.tolist()) | set(b_arr.tolist()))
            umap = {sid: i for i, sid in enumerate(used)}
            Ps = np.concatenate([get_plain_PE(s)[0] for s in used], axis=0)
            Es = np.concatenate([get_plain_PE(s)[1] for s in used], axis=0)
            for ax, sd in box_steps:
                sk, dk, wl, wh = restrict_tabs[(ax, sd)]
                Pn = np.empty_like(Ps)
                lib.bank_restrict_sparse(Ps.ctypes.data, len(used), K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), Pn.ctypes.data)
                Ps = Pn
            pa = np.array([umap[int(x)] for x in a_arr], np.int32)
            pb = np.array([umap[int(x)] for x in b_arr], np.int32)
            n_c = len(idxs)
            n_fail = lib.verify_basic_batch(
                Ps.ctypes.data, Es.ctypes.data, dummy.ctypes.data, dummy.ctypes.data,
                Hc.ctypes.data, HE_root.ctypes.data, dummy.ctypes.data, dummy.ctypes.data,
                K, d, N, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), _i32p(exp_flat), _dp(uw_lo), _dp(uw_hi),
                n_c, _i32p(pa), _i32p(pb), _u8p(np.full(n_c, 11, np.uint8)),
                _dp(np.ascontiguousarray(wa_arr)), _dp(np.ascontiguousarray(wb_arr)), _dp(np.ascontiguousarray(gm_arr)),
                ctypes.byref(min_det),
            )
            _require(n_fail == 0, f"Block 2 tag={t_v} failed {n_fail}/{n_c} at {path_t}")
            controls_checked += n_c

        elif t_v == TAG_TIME:
            # src_a in {3000, 3001}; src_b < 2205 (short, 1 ctrl) or >= 2205 (tail base 2205+5*no, 5 ctrls)
            plain_ids = sorted(set(a_arr.tolist()) | {int(x) for x in b_arr if x < 2205})
            tail_nos = sorted({(int(x) - 2205) // 5 for x in b_arr if x >= 2205})
            pmap = {sid: i for i, sid in enumerate(plain_ids)}
            P_parts = [get_plain_PE(s)[0] for s in plain_ids]
            E_parts = [get_plain_PE(s)[1] for s in plain_ids]
            t_off = len(plain_ids)
            tmap = {}
            for no in tail_nos:
                tmap[no] = t_off
                t_off += 5
                tp_b, te_b = get_tail_PE(15 * no + 7)
                P_parts.append(tp_b)
                E_parts.append(te_b)
            Ps = np.concatenate(P_parts, axis=0)
            Es = np.concatenate(E_parts, axis=0)
            for ax, sd in box_steps:
                sk, dk, wl, wh = restrict_tabs[(ax, sd)]
                Pn = np.empty_like(Ps)
                lib.bank_restrict_sparse(Ps.ctypes.data, len(Ps), K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), Pn.ctypes.data)
                Ps = Pn
            pa_l, pb_l, wa_l, wb_l, gm_l = [], [], [], [], []
            for a_v, b_v, wa_v, wb_v, gm_v in zip(a_arr, b_arr, wa_arr, wb_arr, gm_arr):
                if b_v < 2205:
                    pa_l.append(pmap[int(a_v)])
                    pb_l.append(pmap[int(b_v)])
                    wa_l.append(wa_v)
                    wb_l.append(wb_v)
                    gm_l.append(gm_v)
                else:
                    base_loc = tmap[(int(b_v) - 2205) // 5]
                    for j in range(5):
                        pa_l.append(pmap[int(a_v)])
                        pb_l.append(base_loc + j)
                        wa_l.append(wa_v)
                        wb_l.append(wb_v)
                        gm_l.append(gm_v)
            n_c = len(pa_l)
            n_fail = lib.verify_basic_batch(
                Ps.ctypes.data, Es.ctypes.data, dummy.ctypes.data, dummy.ctypes.data,
                Hc.ctypes.data, HE_root.ctypes.data, dummy.ctypes.data, dummy.ctypes.data,
                K, d, N, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), _i32p(exp_flat), _dp(uw_lo), _dp(uw_hi),
                n_c, _i32p(np.array(pa_l, np.int32)), _i32p(np.array(pb_l, np.int32)), _u8p(np.full(n_c, 11, np.uint8)),
                _dp(np.array(wa_l)), _dp(np.array(wb_l)), _dp(np.array(gm_l)), ctypes.byref(min_det),
            )
            _require(n_fail == 0, f"Block 2 TIME failed {n_fail}/{n_c} at {path_t}")
            controls_checked += n_c

        elif t_v in (TAG_TAIL_SHORT, TAG_EXT_T):
            need_t0 = sorted(set(a_arr.tolist()))
            lt0 = {tid: g for g, tid in enumerate(need_t0)}
            Pt0 = np.concatenate([get_tail_PE(t)[0] for t in need_t0], axis=0)
            Et0 = np.concatenate([get_tail_PE(t)[1] for t in need_t0], axis=0)
            need_b = sorted(set(b_arr.tolist()))
            lb = {sid: i for i, sid in enumerate(need_b)}
            Pb = np.concatenate([get_plain_PE(s)[0] for s in need_b], axis=0)
            Eb = np.concatenate([get_plain_PE(s)[1] for s in need_b], axis=0)
            for ax, sd in box_steps:
                sk, dk, wl, wh = restrict_tabs[(ax, sd)]
                P0n = np.empty_like(Pt0)
                Pbn = np.empty_like(Pb)
                lib.bank_restrict_sparse(Pt0.ctypes.data, len(Pt0), K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), P0n.ctypes.data)
                lib.bank_restrict_sparse(Pb.ctypes.data, len(Pb), K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), Pbn.ctypes.data)
                Pt0, Pb = P0n, Pbn
            for sd in z0_steps:
                P0n = np.empty_like(Pt0)
                E0n = np.empty_like(Et0)
                lib.bank_split_z(Pt0.ctypes.data, Et0.ctypes.data, len(need_t0), K, sd, P0n.ctypes.data, E0n.ctypes.data)
                Pt0, Et0 = P0n, E0n
            P_comb = np.concatenate([Pt0, Pb], axis=0)
            E_comb = np.concatenate([Et0, Eb], axis=0)
            off_b = len(Pt0)
            aa = np.array([[5 * lt0[int(a)] + j for j in range(5)] for a in a_arr], np.int32).ravel()
            bb = np.repeat(np.array([off_b + lb[int(b)] for b in b_arr], np.int32), 5)
            n_c = len(aa)
            meth_v = 10 if t_v == TAG_TAIL_SHORT else 11
            if meth_v == 10:
                S_c = len(P_comb)
                L_c = np.empty((S_c, d + 1, MAT3_DOUBLES), np.float64)
                N_c = np.empty((S_c, MAT3_DOUBLES), np.float64)
                HL_c = np.empty((1, d + 1, MAT3_DOUBLES), np.float64)
                HN_c = np.empty((1, MAT3_DOUBLES), np.float64)
                lib.bank_build_LN(P_comb.ctypes.data, E_comb.ctypes.data, S_c, K, d, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), L_c.ctypes.data, N_c.ctypes.data)
                lib.bank_build_LN(Hc.ctypes.data, HE_root.ctypes.data, 1, K, d, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), HL_c.ctypes.data, HN_c.ctypes.data)
            else:
                L_c = N_c = HL_c = HN_c = dummy
            n_fail = lib.verify_basic_batch(
                P_comb.ctypes.data, E_comb.ctypes.data, L_c.ctypes.data, N_c.ctypes.data,
                Hc.ctypes.data, HE_root.ctypes.data, HL_c.ctypes.data, HN_c.ctypes.data,
                K, d, N, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), _i32p(exp_flat), _dp(uw_lo), _dp(uw_hi),
                n_c, _i32p(aa), _i32p(bb), _u8p(np.full(n_c, meth_v, np.uint8)),
                _dp(np.repeat(wa_arr, 5)), _dp(np.repeat(wb_arr, 5)), _dp(np.repeat(gm_arr, 5)),
                ctypes.byref(min_det),
            )
            _require(n_fail == 0, f"Block 2 tag={t_v} failed {n_fail}/{n_c} at {path_t}")
            controls_checked += n_c

        elif t_v == TAG_TAIL_TAIL:
            need_t0 = sorted(set(a_arr.tolist()))
            lt0 = {tid: g for g, tid in enumerate(need_t0)}
            need_t1 = sorted(set(b_arr.tolist()))
            lt1 = {tid: g for g, tid in enumerate(need_t1)}
            Pt0 = np.concatenate([get_tail_PE(t)[0] for t in need_t0], axis=0)
            Et0 = np.concatenate([get_tail_PE(t)[1] for t in need_t0], axis=0)
            Pt1 = np.concatenate([get_tail_PE(t)[0] for t in need_t1], axis=0)
            Et1 = np.concatenate([get_tail_PE(t)[1] for t in need_t1], axis=0)
            for ax, sd in box_steps:
                sk, dk, wl, wh = restrict_tabs[(ax, sd)]
                P0n = np.empty_like(Pt0)
                P1n = np.empty_like(Pt1)
                lib.bank_restrict_sparse(Pt0.ctypes.data, len(Pt0), K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), P0n.ctypes.data)
                lib.bank_restrict_sparse(Pt1.ctypes.data, len(Pt1), K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), P1n.ctypes.data)
                Pt0, Pt1 = P0n, P1n
            for sd in z0_steps:
                P0n = np.empty_like(Pt0)
                E0n = np.empty_like(Et0)
                lib.bank_split_z(Pt0.ctypes.data, Et0.ctypes.data, len(need_t0), K, sd, P0n.ctypes.data, E0n.ctypes.data)
                Pt0, Et0 = P0n, E0n
            for sd in z1_steps:
                P1n = np.empty_like(Pt1)
                E1n = np.empty_like(Et1)
                lib.bank_split_z(Pt1.ctypes.data, Et1.ctypes.data, len(need_t1), K, sd, P1n.ctypes.data, E1n.ctypes.data)
                Pt1, Et1 = P1n, E1n
            P_comb = np.concatenate([Pt0, Pt1], axis=0)
            E_comb = np.concatenate([Et0, Et1], axis=0)
            off_t1 = len(Pt0)
            S_c = len(P_comb)
            L_c = np.empty((S_c, d + 1, MAT3_DOUBLES), np.float64)
            N_c = np.empty((S_c, MAT3_DOUBLES), np.float64)
            HL_c = np.empty((1, d + 1, MAT3_DOUBLES), np.float64)
            HN_c = np.empty((1, MAT3_DOUBLES), np.float64)
            lib.bank_build_LN(P_comb.ctypes.data, E_comb.ctypes.data, S_c, K, d, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), L_c.ctypes.data, N_c.ctypes.data)
            lib.bank_build_LN(Hc.ctypes.data, HE_root.ctypes.data, 1, K, d, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), HL_c.ctypes.data, HN_c.ctypes.data)
            aa = np.repeat(np.array([[5 * lt0[int(a)] + j for j in range(5)] for a in a_arr], np.int32), 5, axis=1).ravel()
            bb = np.tile(np.array([[off_t1 + 5 * lt1[int(b)] + j for j in range(5)] for b in b_arr], np.int32), (1, 5)).ravel()
            n_c = len(aa)
            n_fail = lib.verify_basic_batch(
                P_comb.ctypes.data, E_comb.ctypes.data, L_c.ctypes.data, N_c.ctypes.data,
                Hc.ctypes.data, HE_root.ctypes.data, HL_c.ctypes.data, HN_c.ctypes.data,
                K, d, N, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), _i32p(exp_flat), _dp(uw_lo), _dp(uw_hi),
                n_c, _i32p(aa), _i32p(bb), _u8p(np.full(n_c, 10, np.uint8)),
                _dp(np.repeat(wa_arr, 25)), _dp(np.repeat(wb_arr, 25)), _dp(np.repeat(gm_arr, 25)),
                ctypes.byref(min_det),
            )
            _require(n_fail == 0, f"Block 2 TAIL_TAIL failed {n_fail}/{n_c} at {path_t}")
            controls_checked += n_c

    return {"controls": controls_checked, "min_det": min_det.value, "n3_pairs": n3_pairs}


def _verify_block3_multi_cells(
    model: _FreshModel, hdr: dict[str, Any], paths_dict: list[tuple], b3,
    P_full: np.ndarray, E_full: np.ndarray, H_root: np.ndarray, HE_root: np.ndarray,
    id_to_loc: dict[int, int],
    pat: tuple[int | None, int | None, int | None], pat_info,
    ext_words: list[str] | None, ext_cks: frozenset[str],
) -> dict[str, Any]:
    """ONE unified C11 verifier for ALL Block 3 m-term signed cells (support18 + ext N.sup)."""
    lib = _W["lib"]
    cinfo = model.cinfo
    d = model.d
    N = model.degree
    K = model.ctx.K
    lin_idx = cinfo["lin_idx"]
    deg_ge2 = cinfo["deg_ge2"]
    is_even = cinfo["is_even"]
    exp_flat = cinfo["exp_flat"]
    uw_lo = cinfo["uw_lo"]
    uw_hi = cinfo["uw_hi"]
    restrict_tabs = cinfo["restrict"]
    w_grp, _kn_ids, _knl, star_of_pat, _, _ = pat_info
    ext_key = tuple(ext_words) if ext_words else ()

    m3_tag, m3_kind, m3_pid, m3_rid, m3_nt, m3_nm, m3_gm, m3_ids, m3_w = b3
    sup_cnt = int(hdr["support_count"])
    ns_cnt = int(hdr["ext"]["ns_count"]) if (ext_words and hdr.get("ext")) else 0
    if not ext_words:
        _require(hdr.get("ext") is None or int(hdr["ext"].get("ns_count", 0)) == 0, "unexpected ns_count without ext_words")
    masses = {TAG_SUPPORT: [Q(0)] * sup_cnt, TAG_EXT_NSUP: [Q(0)] * ns_cnt}
    b3_paths_by_key: dict[tuple[int, int], list[tuple]] = {}
    b3_target_by_key: dict[tuple[int, int], tuple[str, tuple[int, ...]]] = {}
    sup_oriented: set[tuple[int, int]] = set()
    h_triples: set[tuple[int, int, int]] = set()
    nsup_oriented: set[tuple[int, int]] = set()

    H_cache: dict[tuple, np.ndarray] = {(): H_root}
    def get_H(pt: tuple) -> np.ndarray:
        if pt not in H_cache:
            par = get_H(pt[:-1])
            ax, sd = pt[-1]
            sk, dk, wl, wh = restrict_tabs[(ax, sd)]
            out = np.empty((1, K, MAT3_DOUBLES), np.float64)
            lib.bank_restrict_sparse(par.ctypes.data, 1, K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), out.ctypes.data)
            H_cache[pt] = out
        return H_cache[pt]

    P_cache: dict[tuple[int, tuple], np.ndarray] = {}
    def get_P_src(loc: int, pt: tuple) -> np.ndarray:
        if not pt:
            return P_full[loc:loc + 1]
        key = (loc, pt)
        val = P_cache.get(key)
        if val is not None:
            return val
        par = get_P_src(loc, pt[:-1])
        ax, sd = pt[-1]
        sk, dk, wl, wh = restrict_tabs[(ax, sd)]
        out = np.empty((1, K, MAT3_DOUBLES), np.float64)
        lib.bank_restrict_sparse(par.ctypes.data, 1, K, len(sk), _i32p(sk), _i32p(dk), _dp(wl), _dp(wh), out.ctypes.data)
        if len(P_cache) < 8192:
            P_cache[key] = out
        return out

    off = 0
    worst = math.inf
    for i in range(len(m3_tag)):
        t_v = int(m3_tag[i])
        k_ch = chr(int(m3_kind[i]))
        pt = paths_dict[int(m3_pid[i])]
        rid = int(m3_rid[i])
        nt = int(m3_nt[i])
        nm = int(m3_nm[i])
        gm = float(m3_gm[i])
        ids = m3_ids[off:off + nm].tolist()
        w_vec = np.ascontiguousarray(m3_w[off:off + nm], np.float64)
        off += nm

        _require(t_v in masses, f"Block 3 unexpected tag={t_v}")
        if not ext_words:
            _require(t_v != TAG_EXT_NSUP, "Block 3 TAG_EXT_NSUP without ext_words")
        _require(0 <= rid < len(masses[t_v]), f"Block 3 rid out of range tag={t_v} rid={rid}")
        _require(k_ch in ("S", "R", "H"), f"Block 3 unsupported kind={k_ch}")
        if t_v == TAG_EXT_NSUP:
            _require(k_ch == "R", f"Block 3 TAG_EXT_NSUP must have kind R, got {k_ch}")
        _require(nt == (3 if k_ch == "H" else 2) and nm >= nt, f"Block 3 bad nt/nm={nt}/{nm} kind={k_ch}")

        key_tr = (t_v, rid)
        target_sig = (k_ch, tuple(ids[:nt]))
        prev_sig = b3_target_by_key.get(key_tr)
        if prev_sig is None:
            b3_target_by_key[key_tr] = target_sig
        else:
            _require(prev_sig == target_sig, f"Block 3 inconsistent target on tag={t_v} rid={rid}")
        b3_paths_by_key.setdefault(key_tr, []).append(pt)
        masses[t_v][rid] += Q(1, 1 << len(pt))

        _require(gm >= 0.0 and math.isfinite(gm), "Block 3 bad gamma")
        _require(bool(np.all(np.isfinite(w_vec))), "Block 3 nonfinite weight")
        _require(float(w_vec[:nt].min()) > 0.0 and (nm == nt or float(w_vec[nt:].max()) <= 0.0), f"Block 3 signs kind={k_ch}")

        # Complete W(p,q,n) support-coherence enforcement for ALL kinds and ALL boxes (with and without ext_words)
        if k_ch == "S":
            u_id, h_id = ids[0], ids[1]
            for s_id in ids[nt:]:
                _require(
                    _is_coherent_ids(pat, w_grp, u_id, s_id, star_of_pat, ext_words, ext_key, ext_cks)
                    and _is_coherent_ids(pat, w_grp, h_id, s_id, star_of_pat, ext_words, ext_key, ext_cks),
                    f"Block 3 support S coherence failed ids={ids} s={s_id}",
                )
            sup_oriented.add((u_id, h_id))
            sup_oriented.add((h_id, u_id))
        elif k_ch == "R":
            u_id, h_id = ids[0], ids[1]
            for s_id in ids[nt:]:
                _require(
                    _is_coherent_ids(pat, w_grp, u_id, s_id, star_of_pat, ext_words, ext_key, ext_cks),
                    f"Block 3 support R coherence failed tag={t_v} ids={ids} s={s_id}",
                )
            if t_v == TAG_SUPPORT:
                sup_oriented.add((u_id, h_id))
            else:
                nsup_oriented.add((u_id, h_id))
        elif k_ch == "H":
            for j_s in range(nt, nm):
                s_id = ids[j_s]
                _require(
                    _is_coherent_ids(pat, w_grp, ids[0], s_id, star_of_pat, ext_words, ext_key, ext_cks),
                    f"Block 3 support H coherence failed ids={ids} s={s_id}",
                )
                if float(w_vec[j_s]) < -1e-12:
                    for u_id in ids[1:nt]:
                        _require(
                            _is_coherent_ids(pat, w_grp, u_id, s_id, star_of_pat, ext_words, ext_key, ext_cks),
                            f"Block 3 support H active-weight coherence failed ids={ids} u={u_id} s={s_id}",
                        )
            h_triples.add((ids[0], ids[1], ids[2]))

        locs = [id_to_loc[x] for x in ids]
        E_sub = np.ascontiguousarray(E_full[locs])
        P_cell = np.empty((nm, K, MAT3_DOUBLES), np.float64)
        for j, loc in enumerate(locs):
            P_cell[j:j + 1] = get_P_src(loc, pt)
        H_cell = get_H(pt)
        md = ctypes.c_double(0.0)
        mu_out = ctypes.c_int32(0)
        ok = lib.verify_multi_term_residual(
            P_cell.ctypes.data, E_sub.ctypes.data, H_cell.ctypes.data, HE_root.ctypes.data,
            K, d, N, _i64p(lin_idx), _u8p(deg_ge2), _u8p(is_even), _i32p(exp_flat), _dp(uw_lo), _dp(uw_hi),
            nm, _i32p(np.arange(nm, dtype=np.int32)), _dp(w_vec), gm, ctypes.byref(md), ctypes.byref(mu_out),
        )
        _require(ok == 1 and md.value > 0.0 and math.isfinite(md.value), f"Block 3 failed tag={t_v} kind={k_ch} ids={ids} path={pt}")
        if md.value < worst:
            worst = md.value

    _require(off == len(m3_ids), "Block 3 term slice census")
    for (t_v, rid), plist in b3_paths_by_key.items():
        _require_disjoint_dyadic_paths(plist, f"Block 3 subcell overlap tag={t_v} rid={rid}")
    for t_v, mlist in masses.items():
        _require(all(m == 1 for m in mlist), f"Block 3 cover mass != 1 for tag={t_v}")
    return {
        "cells": len(m3_tag),
        "min_det": worst,
        "sup_oriented": sup_oriented,
        "h_triples": h_triples,
        "nsup_oriented": nsup_oriented,
    }


def _c_scalar_pos(f, cinfo: dict[str, Any], lib: ctypes.CDLL) -> float:
    fl = np.ascontiguousarray(f.lo, np.float64)
    fh = np.ascontiguousarray(f.hi, np.float64)
    md = ctypes.c_double(0.0)
    meth = ctypes.c_int32(0)
    ok = lib.verify_scalar_positive(
        _dp(fl), _dp(fh), float(f.rem.l), float(f.rem.h), f.ctx.K, f.ctx.d, f.ctx.N,
        _u8p(cinfo["is_even"]), _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
        ctypes.byref(md), ctypes.byref(meth),
    )
    _require(ok == 1 and md.value > 0.0 and math.isfinite(md.value), f"C scalar positivity failed ({md.value})")
    return md.value


def _path_controls_batch(model: _FreshModel, forms, sgen: int, split_T: Q) -> float:
    te = _W["tm_engine"]
    TM = te.TM
    CT = te.CT
    lib = _W["lib"]
    cinfo = model.cinfo
    iv = _W["iv"]
    I = iv.I
    if sgen not in model.path_weights_cache:
        q = CT(model.ctx, np.array([1.0, 0.0, 0.0])) - model.gens[sgen][:, 0]
        diag = [q[i].r * q[i].r + q[i].i * q[i].i for i in range(3)]
        off = [q[i].bar() * q[j] for i, j in ((0, 1), (0, 2), (1, 2))]
        model.path_weights_cache[sgen] = (q, diag, off)
    q, diag, off = model.path_weights_cache[sgen]
    a = sum((forms[..., i, i].r * diag[i] for i in range(3)), TM(model.ctx, 0))
    a = a + 2 * sum(((forms[..., i, j] * w).r for (i, j), w in zip(((0, 1), (0, 2), (1, 2)), off)), TM(model.ctx, 0))
    b = 2 * sum(((q[i].bar() * forms[..., i, 0]).r for i in range(3)), TM(model.ctx, 0))
    c = forms[..., 0, 0].r
    cs = [a, a + (split_T / 2) * b, a + split_T * b + (split_T * split_T) * c]
    exps = model.ctx.exponents
    n_items = forms.r.shape[0]
    worst = math.inf
    for f in cs:
        lo = I(f.lo[0], f.hi[0]) + f.rem
        for k_e, p_e in enumerate(exps):
            if k_e == 0:
                continue
            cc = I(f.lo[k_e], f.hi[k_e])
            lo = lo + (cc * I(0, 1) if all(n_v % 2 == 0 for n_v in p_e) else cc * I(-1, 1))
        lows = np.atleast_1d(lo.l)
        _require(len(lows) == n_items and bool(np.all(np.isfinite(lows))), "path scalar_bounds nonfinite")
        for idx in np.flatnonzero(~(lows > 0.0)):
            lows[idx] = _c_scalar_pos(f[int(idx)], cinfo, lib)
        m_v = float(np.min(lows))
        _require(m_v > 0.0 and math.isfinite(m_v), "path control nonpositive")
        if m_v < worst:
            worst = m_v
    return worst


def _verify_box_paths(model: _FreshModel, path_spec: dict[str, Any], ext_words: list[str] | None, L_time) -> dict[str, Any]:
    """Deterministic C11 verification of ALL scalar path controls (39 geometric + short + tail + ext)."""
    lib = _W["lib"]
    cinfo = model.cinfo
    tmg = _W["tm_geometry"]
    cat = _W["catalogue"]
    te = _W["tm_engine"]
    labels = _W["short_labels"]
    to_model = te.to_model

    split_T = tuple(Q(x) for x in path_spec["split_T"])
    mu = 40 / (model.kap * _W["iv"].I(15).sqrt())
    geo_min = math.inf
    for s in range(3):
        Ts = split_T[s]
        _require(Q(0) < Ts < Q(5), f"bad split_T[{s}]={Ts}")
        for form_m, lo_t, hi_t in (
            (-model.H, Q(0), Q(5)),
            (4 * model.J - L_time, Q(0), Ts),
            (4 * model.J + L_time, Q(0), Ts),
            (-(model.J + model.H * mu / 2), Ts, Q(5)),
        ):
            for f_sc in tmg.path_bernstein(model, form_m, s, lo_t, hi_t):
                geo_min = min(geo_min, _c_scalar_pos(f_sc, cinfo, lib))
        own_id = labels.index((s, 0, 1)) * 15 + 7
        geo_min = min(geo_min, _c_scalar_pos(model.short_form(own_id)[0, 0].r, cinfo, lib))

    # Re-derive canonical own_aliases directly from Coxeter words!
    own_derived = []
    for s in range(3):
        for i in range(2205):
            nu, kv, ev = labels[i // 15]
            if cat.coset(cat.red(cat.bw(i % 15 - 7) + cat.baseword(nu, kv, ev))) == cat.coset("SRC"[s]):
                own_derived.append([s, i])
    _require(own_derived == path_spec["own_aliases"] and len(own_derived) == 10, "own_aliases mismatch")

    skip_by_s: list[set[int]] = [set() for _ in range(3)]
    for s, i in path_spec["own_aliases"]:
        skip_by_s[int(s)].add(int(i))
    for entry in path_spec.get("own_aliases_exact", []):
        skip_by_s[int(entry[0])].add(int(entry[1]))
    for entry in path_spec.get("k_names", []):
        skip_by_s[int(entry[0])].add(int(entry[1]))

    P_2205, E_2205, _, _ = model.build_sources(list(range(2205)))
    path_min = geo_min
    total_rows = 0
    for s in range(3):
        ids = [i for i in range(2205) if i not in skip_by_s[s]]
        for st in range(0, len(ids), 96):
            batch = ids[st:st + 96]
            F_b = to_model(model.ctx, P_2205[:, batch], E_2205[batch])
            path_min = min(path_min, _path_controls_batch(model, F_b, s, split_T[s]))
            total_rows += len(batch)

    active_tails = [i for i in range(90) if model.zeta(i // 30) is not None]
    for s in range(3):
        for tidx in active_tails:
            F_t = te.stack_t(model.get_tail_bernstein(tidx))
            path_min = min(path_min, _path_controls_batch(model, F_t, s, split_T[s]))
            total_rows += 1

    if ext_words:
        new_ids = [4000 + i for i in range(15 * len(ext_words))]
        P_new, E_new, _, _ = model.build_sources(new_ids, ext_words)
        F_new = to_model(model.ctx, P_new, E_new)
        for s in range(3):
            path_min = min(path_min, _path_controls_batch(model, F_new, s, split_T[s]))
            total_rows += len(new_ids)

    return {"rows": total_rows, "min": path_min}


def _verify_polar_stage(box_spec: dict[str, Any], polar_spec: dict[str, Any]) -> dict[str, Any]:
    p_val = int(polar_spec["p"])
    classes = list(polar_spec["classes"])
    ext_words = box_spec.get("ext_words") or []
    _require(set(ext_words).issubset(set(classes)), "polar classes do not cover box ext_words")
    b_box = (Q(box_spec["box"][1][0]), Q(box_spec["box"][1][1]))
    c_box = (Q(box_spec["box"][2][0]), Q(box_spec["box"][2][1]))
    actual = _W["polar_sums"].verify_polar_sums(p_val, classes=classes, b_box=b_box, c_box=c_box)
    _require(
        actual["status"] == "POLAR_POSITIVE_SUMS_VERIFIED"
        and actual["classes"] == classes
        and Q(actual["eigenvalue_lower_bound"]) > Q(1, 1 << 34)
        and actual["eigenvalue_lower_bound"] == polar_spec["eigenvalue_lower_bound"],
        "polar positive-sum verification bound mismatch",
    )
    return {"boxes": actual["boxes"], "bisections": actual["adaptive_bisections"]}


# ---------------------------------------------------------------------------
# Unified single-box verifier (`cusp-box-v1`)
# ---------------------------------------------------------------------------

def _verify_one_box(task: tuple[str, str, set[str]]) -> dict[str, Any]:
    family, case_id, stages = task
    t0 = time.monotonic()
    lib = _W["lib"]
    dctx = _W["dctx"]
    con = _get_con(family)
    row = con.execute("SELECT box_spec, pos_certs, polar_json FROM cusp_box_v1 WHERE case_id=?", (case_id,)).fetchone()
    _require(row is not None, f"missing box {family}/{case_id}")
    box_spec = json.loads(row[0])
    pos_certs_z = row[1]
    polar_text = row[2]
    ext_words = box_spec.get("ext_words")

    model = _FreshModel(family, box_spec)
    _require(box_spec["exponents"] == np.asarray(model.ctx.exponents, np.int64).tolist(), "exponents mismatch")
    K = model.ctx.K

    hdr, paths_dict, b1_raw, b2, b3 = _unpack_cbv1(pos_certs_z, dctx)

    # Build ALL needed sources (0..2204 + optional ext 4000+) ONCE
    needed_ids = list(range(2205)) + ([4000 + i for i in range(15 * len(ext_words))] if ext_words else [])
    id_to_loc = {sid: loc for loc, sid in enumerate(needed_ids)}
    P_c, E_c, H_c, HE_c = model.build_sources(needed_ids, ext_words)
    P_full, E_full, H_root, HE_root = _pack_c_bank(P_c, E_c, H_c, HE_c, K, len(needed_ids), lib)

    L_time, t_branch = _W["tm_geometry"].time_form(model)
    _require(all(v > 0 and math.isfinite(v) for v in t_branch.values()), "time_form branch failed")

    out: dict[str, Any] = {"case": f"{family}/{case_id}", "status": "PASS", "d": model.d, "K": K}
    pat = _box_order_pattern(box_spec)
    pat_info = _get_pat_info(pat)
    w_grp, kn_ids, _knl, star_of_pat, ck_pat, ck_to_word = pat_info
    ext_key = tuple(ext_words) if ext_words else ()
    ext_cks = _get_ext_cks(pat, ext_words)

    b1_res = b2_res = b3_res = None
    if "basic" in stages:
        used_basic = np.unique(_W["keys"])
        max_src = int(used_basic.max()) + 1
        b_locs = np.array([id_to_loc[int(s)] for s in used_basic], np.int64)
        src_map = np.full(max_src, -1, np.int32)
        src_map[used_basic] = np.arange(len(used_basic), dtype=np.int32)
        b1_res = _verify_block1_tree_pairs(
            model, np.ascontiguousarray(P_full[b_locs]), np.ascontiguousarray(E_full[b_locs]),
            H_root, HE_root, src_map, used_basic, hdr["basic"], paths_dict, b1_raw,
        )
        out["tree_pairs"] = b1_res["rows"]
        out["tree_min"] = b1_res["min_det"]

    if "pairs" in stages:
        b2_res = _verify_block2_pair_cells(
            model, hdr, paths_dict, b2, P_full, E_full, H_root, HE_root, id_to_loc, L_time,
            pat_info, ext_words,
        )
        out["pair_controls"] = b2_res["controls"]
        out["pair_min"] = b2_res["min_det"]

    if "multi" in stages:
        b3_res = _verify_block3_multi_cells(
            model, hdr, paths_dict, b3, P_full, E_full, H_root, HE_root, id_to_loc,
            pat, pat_info, ext_words, ext_cks,
        )
        out["multi_cells"] = b3_res["cells"]
        out["multi_min"] = b3_res["min_det"]

    # Cross-block obligation completeness handoff (Blocks 1 -> 3 and ext Blocks 2+3)
    if b1_res is not None and b3_res is not None:
        keys = _W["keys"]
        aliases = _W["aliases"]
        sup_oriented = b3_res["sup_oriented"]
        for uid in b1_res["unresolved"]:
            a_u, b_u = int(keys[uid][0]), int(keys[uid][1])
            if a_u in kn_ids or b_u in kn_ids:
                continue
            if _is_coherent_ids(pat, w_grp, a_u, b_u, star_of_pat, ext_words, ext_key, ext_cks):
                continue
            _require(
                (a_u, b_u) in sup_oriented and (b_u, a_u) in sup_oriented,
                f"Block 1->3 unresolved handoff missing in {family}/{case_id}: ({a_u}, {b_u})",
            )
        for a_h, b_h in _W["hard_pairs_ab"]:
            if a_h in kn_ids or b_h in kn_ids:
                continue
            if _is_coherent_ids(pat, w_grp, a_h, b_h, star_of_pat, ext_words, ext_key, ext_cks):
                continue
            j_h = (b_h % 15) - 7
            covered_h = any(
                (aliases[a_h - sh], aliases[b_h - sh]) in sup_oriented
                for sh in range(max(-7, j_h - 7), min(7, j_h + 7) + 1)
            )
            _require(covered_h, f"hard_pairs obligation missing in Block 3 for {family}/{case_id}: ({a_h}, {b_h})")
        if family in ("p18_29", "p30_inf"):
            _require(
                H_EXPECTED_6.issubset(b3_res["h_triples"]),
                f"missing reflection-triple H obligation(s) in {family}/{case_id}",
            )

    if b2_res is not None and b3_res is not None and ext_words:
        ts = _W["tits_stars"]
        fwd_es: set[tuple[int, str]] = set()
        rev_es: set[tuple[int, str]] = set()
        fwd_ee: set[tuple[int, int, int]] = set()

        def _reg_ext_pair(a_e: int, b_e: int, both: bool) -> None:
            if a_e >= 4000 and b_e < 2205:
                c_i, ra = divmod(a_e - 4000, 15)
                ja = ra - 7
                jb = (b_e % 15) - 7
                sh = jb - ja
                ck_b = ck_pat[(b_e // 15) * 15 + (7 + sh)] if -7 <= sh <= 7 else w_grp.coset_key(ts.fred(ts.b_word(-ja) + ts._SHORT_WORDS[b_e]))
                if ck_b is not None:
                    fwd_es.add((c_i, ck_b))
                    if both:
                        rev_es.add((c_i, ck_b))
            elif a_e < 2205 and b_e >= 4000:
                c_i, rb = divmod(b_e - 4000, 15)
                jb = rb - 7
                ja = (a_e % 15) - 7
                sh = ja - jb
                ck_a = ck_pat[(a_e // 15) * 15 + (7 + sh)] if -7 <= sh <= 7 else w_grp.coset_key(ts.fred(ts.b_word(-jb) + ts._SHORT_WORDS[a_e]))
                if ck_a is not None:
                    rev_es.add((c_i, ck_a))
                    if both:
                        fwd_es.add((c_i, ck_a))
            elif a_e >= 4000 and b_e >= 4000:
                c1, r1 = divmod(a_e - 4000, 15)
                c2, r2 = divmod(b_e - 4000, 15)
                rel = (r2 - 7) - (r1 - 7)
                fwd_ee.add((c1, c2, rel))
                if both:
                    fwd_ee.add((c2, c1, -rel))

        for a_e, b_e in b2_res["n3_pairs"]:
            _reg_ext_pair(a_e, b_e, both=True)
        for a_e, b_e in b3_res["nsup_oriented"]:
            _reg_ext_pair(a_e, b_e, both=False)

        for c_i, ew in enumerate(ext_words):
            for ck_s, sw in ck_to_word.items():
                if (c_i, ck_s) not in fwd_es or (c_i, ck_s) not in rev_es:
                    _require(
                        _is_coherent_words(pat, w_grp, ew, sw, ext_key, ext_cks),
                        f"missing noncoherent ext-short pair in {family}/{case_id}: c={c_i} ck={ck_s}",
                    )
            for c2, ew2 in enumerate(ext_words):
                for rel_j in range(-7, 8):
                    if c2 == c_i and rel_j == 0:
                        continue
                    if (c_i, c2, rel_j) not in fwd_ee or (c2, c_i, -rel_j) not in fwd_ee:
                        _require(
                            _is_coherent_words(pat, w_grp, ew, ts.fred(ts.b_word(rel_j) + ew2), ext_key, ext_cks),
                            f"missing noncoherent ext-ext pair in {family}/{case_id}: ({c_i}, {c2}, {rel_j})",
                        )

    if "path" in stages:
        pr = _verify_box_paths(model, box_spec["path_spec"], ext_words, L_time)
        out["path_rows"] = pr["rows"]
        out["path_min"] = pr["min"]

    if "polar" in stages and polar_text is not None:
        pol = _verify_polar_stage(box_spec, json.loads(polar_text))
        out["polar_boxes"] = pol["boxes"]

    out["total_sec"] = round(time.monotonic() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# Exact rational global domain-tiling & integer-triple coverage audit
# ---------------------------------------------------------------------------

EXPECTED_FAMILY_COUNTS = {
    "p10": 18,
    "p11": 93,
    "p12": 139,
    "p13": 153,
    "p14": 172,
    "p15": 136,
    "p16_17": 225,
    "p18_29": 454,
    "p30_inf": 80,
}


def _verify_domain_coverage(certs_dir: Path) -> dict[str, Any]:
    """Prove in exact 256-bit outward dyadic arithmetic that all 1,470 cusp boxes cover
    the entire cusp-collar regime for every ordered integer triple (p, q, n) with p >= 10
    and q >= Q_min(p), with zero gaps, and that every box's tail-chart intervals zeta[nu]
    strictly enclose tan(pi/m)/tan(13*pi/m) for its dihedral pair orders.
    """
    t0 = time.monotonic()
    S = 1 << 256

    def d_floor(q: Q) -> Q:
        return Q(q.numerator * S // q.denominator, S)

    def d_ceil(q: Q) -> Q:
        return Q(-((-q.numerator * S) // q.denominator), S)

    def atan_inv_bounds(k: int, terms: int) -> tuple[Q, Q]:
        lo = hi = 0
        k2 = k * k
        pk = k
        for j in range(terms):
            denom = (2 * j + 1) * pk
            q_lo = S // denom
            q_hi = -((-S) // denom)
            if j % 2 == 0:
                lo += q_lo
                hi += q_hi
            else:
                lo -= q_hi
                hi -= q_lo
            pk *= k2
        next_hi = -((-S) // ((2 * terms + 1) * pk))
        return Q(lo, S), Q(hi + next_hi, S)

    a5_lo, a5_hi = atan_inv_bounds(5, 60)
    a239_lo, a239_hi = atan_inv_bounds(239, 24)
    pi_lo = 16 * a5_lo - 4 * a239_hi
    pi_hi = 16 * a5_hi - 4 * a239_lo
    _require(pi_lo < pi_hi and pi_hi - pi_lo < Q(1, 1 << 240), "256-bit pi enclosure failed")

    def sin_cos_bounds(x_lo: Q, x_hi: Q) -> tuple[tuple[Q, Q], tuple[Q, Q]]:
        _require(Q(0) <= x_lo <= x_hi <= Q(1), "sin_cos_bounds argument outside [0, 1]")

        def eval_sc(x: Q) -> tuple[tuple[Q, Q], tuple[Q, Q]]:
            _require(S % x.denominator == 0, "non-dyadic argument in eval_sc")
            xv = x.numerator * (S // x.denominator)
            x2_lo = (xv * xv) >> 256
            x2_hi = x2_lo + 1
            slo = shi = 0
            tlo = thi = xv
            fac = 1
            clo = chi = S
            cl_t = ch_t = S
            cfac = 1
            for j in range(20):
                q_lo = tlo // fac
                q_hi = -((-thi) // fac)
                cq_lo = cl_t // cfac
                cq_hi = -((-ch_t) // cfac)
                if j % 2 == 0:
                    slo += q_lo
                    shi += q_hi
                    if j > 0:
                        clo += cq_lo
                        chi += cq_hi
                else:
                    slo -= q_hi
                    shi -= q_lo
                    clo -= cq_hi
                    chi -= cq_lo
                tlo = (tlo * x2_lo) >> 256
                thi = -((-thi * x2_hi) >> 256)
                fac *= (2 * j + 2) * (2 * j + 3)
                cl_t = (cl_t * x2_lo) >> 256
                ch_t = -((-ch_t * x2_hi) >> 256)
                cfac *= (2 * j + 1) * (2 * j + 2)
            rem_s = -((-thi) // fac)
            rem_c = -((-ch_t) // cfac)
            return (Q(slo, S), Q(shi + rem_s, S)), (Q(clo, S), Q(chi + rem_c, S))

        s_l, c_l = eval_sc(x_lo)
        s_h, c_h = eval_sc(x_hi)
        _require(c_h[0] > 0, "cos lower bound nonpositive")
        return (s_l[0], s_h[1]), (c_h[0], c_l[1])

    def angle_enc(m: int) -> tuple[Q, Q]:
        xl = d_floor(pi_lo / m)
        xh = d_ceil(pi_hi / m)
        (sl, sh), _ = sin_cos_bounds(xl, xh)
        return (d_floor(4 - 4 * sh * sh), d_ceil(4 - 4 * sl * sl))

    def zmax_upper(m: int) -> Q:
        if m == 26:
            return Q(0)
        x1_l = d_floor(pi_lo / m)
        x1_h = d_ceil(pi_hi / m)
        x2_l = d_floor(pi_lo * (m - 26) / (2 * m))
        x2_h = d_ceil(pi_hi * (m - 26) / (2 * m))
        (_, s1_h), (c1_l, _) = sin_cos_bounds(x1_l, x1_h)
        (_, s2_h), (c2_l, _) = sin_cos_bounds(x2_l, x2_h)
        return d_ceil((s1_h * s2_h) / (c1_l * c2_l))

    tail30_lo = Q(791, 200)
    _require(angle_enc(30)[0] >= tail30_lo, "4cos^2(pi/30) not inside [791/200, 4]")

    enc_cache = {m: angle_enc(m) for m in range(10, 30)}
    zmax_cache = {m: zmax_upper(m) for m in range(26, 30)}

    fam_boxes: dict[str, list[tuple[tuple[Q, Q], ...]]] = {}
    total_boxes = 0
    zeta_checked = 0
    for fam in FAMILIES:
        con = sqlite3.connect(f"file:{certs_dir / f'{fam}.sqlite'}?mode=ro", uri=True)
        rows = con.execute("SELECT case_id, box_spec FROM cusp_box_v1 ORDER BY case_id").fetchall()
        con.close()
        _require(len(rows) == EXPECTED_FAMILY_COUNTS[fam], f"census mismatch for {fam}: got {len(rows)}")
        bxs: list[tuple[tuple[Q, Q], ...]] = []
        k_hi_fam = FAMILY_DOMAIN[fam][1]
        for cid, bs_str in rows:
            spec = json.loads(bs_str)
            raw_box = spec["box"]
            zeta = spec["zeta"]
            _require(len(raw_box) == 4 and len(zeta) == 3, f"malformed box/zeta in {fam}/{cid}")
            ords: list[int | str] = []
            for ax in range(3):
                e = raw_box[ax]
                lo, hi = Q(e[0]), Q(e[1])
                if len(e) == 3 and e[2] == "const":
                    matches = [m for m, (ml, mh) in enc_cache.items() if lo <= ml and mh <= hi]
                    _require(len(matches) == 1, f"ambiguous/missing const order in {fam}/{cid} ax={ax}: {matches}")
                    ords.append(matches[0])
                elif len(e) == 2 and tail30_lo <= lo < hi <= Q(4):
                    ords.append("G")
                else:
                    _require(False, f"invalid angle range in {fam}/{cid} ax={ax}: {e}")
            ke = raw_box[3]
            _require(len(ke) == 2 and Q(1) <= Q(ke[0]) < Q(ke[1]) <= k_hi_fam, f"kappa range in {fam}/{cid}: {ke}")
            for nu, m_ord in ((0, ords[2]), (1, ords[0]), (2, ords[1])):
                zz = zeta[nu]
                if m_ord == "G":
                    _require(zz == ["-1/13", "1/13"], f"generic zeta mismatch in {fam}/{cid} nu={nu}: {zz}")
                elif int(m_ord) < 26:
                    _require(zz is None, f"unexpected zeta for m={m_ord} in {fam}/{cid} nu={nu}: {zz}")
                else:
                    _require(isinstance(zz, list) and len(zz) == 2, f"malformed finite tail zeta in {fam}/{cid} nu={nu}")
                    zlo, zhi = Q(zz[0]), Q(zz[1])
                    _require(
                        zlo == -zhi and zmax_cache[int(m_ord)] <= zhi < Q(1, 13) and zhi > 0,
                        f"finite tail zeta bound failed in {fam}/{cid} nu={nu} m={m_ord}: {zz}",
                    )
                zeta_checked += 1
            bxs.append(tuple((Q(e[0]), Q(e[1])) for e in raw_box))
        fam_boxes[fam] = bxs
        total_boxes += len(bxs)
    _require(total_boxes == 1470 and zeta_checked == 4410, f"expected 1470 boxes / 4410 zeta slots, got {total_boxes}/{zeta_checked}")

    # 1. Generic tail p, q, n >= 30: exact 4D ordered cover of {791/200 <= a <= b <= c <= 4} x [1, 11/10]
    gboxes = fam_boxes["p30_inf"]
    as_g = sorted({tail30_lo, Q(4)} | {v for bx in gboxes for v in bx[0] if tail30_lo < v < Q(4)})
    bs_g = sorted({tail30_lo, Q(4)} | {v for bx in gboxes for v in bx[1] if tail30_lo < v < Q(4)})
    cs_g = sorted({tail30_lo, Q(4)} | {v for bx in gboxes for v in bx[2] if tail30_lo < v < Q(4)})
    ks_g = sorted({Q(1), Q(11, 10)} | {v for bx in gboxes for v in bx[3] if Q(1) < v < Q(11, 10)})
    tail30_cells = 0
    for ai in range(len(as_g) - 1):
        a0, a1 = as_g[ai], as_g[ai + 1]
        for bi in range(len(bs_g) - 1):
            b0, b1 = bs_g[bi], bs_g[bi + 1]
            if a0 >= b1:
                continue
            for ci in range(len(cs_g) - 1):
                c0, c1 = cs_g[ci], cs_g[ci + 1]
                if b0 >= c1:
                    continue
                for ki in range(len(ks_g) - 1):
                    k0, k1 = ks_g[ki], ks_g[ki + 1]
                    covered = any(
                        bx[0][0] <= a0 and a1 <= bx[0][1]
                        and bx[1][0] <= b0 and b1 <= bx[1][1]
                        and bx[2][0] <= c0 and c1 <= bx[2][1]
                        and bx[3][0] <= k0 and k1 <= bx[3][1]
                        for bx in gboxes
                    )
                    _require(covered, f"p30_inf gap at {(a0, a1, b0, b1, c0, c1, k0, k1)}")
                    tail30_cells += 1

    # 2. All ordered triples with 10 <= p <= 29, q >= Q_min(p), n >= q
    qmin = {10: 26, 11: 18, 12: 15, 13: 14}
    kmax = {
        10: Q(253, 250), 11: Q(511, 500), 12: Q(257, 250), 13: Q(129, 125),
        14: Q(29, 25), 15: Q(28, 25), 16: Q(11, 10), 17: Q(11, 10),
    }
    fam_of_p = {10: "p10", 11: "p11", 12: "p12", 13: "p13", 14: "p14", 15: "p15", 16: "p16_17", 17: "p16_17"}
    for p_v in range(18, 30):
        kmax[p_v] = Q(11, 10)
        fam_of_p[p_v] = "p18_29"

    def covers_k_union(segs: list[tuple[Q, Q]], lo: Q, hi: Q) -> bool:
        cur = lo
        for s_lo, s_hi in sorted(segs):
            if s_lo > cur:
                return False
            if s_hi > cur:
                cur = s_hi
            if cur >= hi:
                return True
        return cur >= hi

    def covers_rect_k(
        boxes: list[tuple[tuple[Q, Q], ...]],
        a_enc: tuple[Q, Q],
        b_box: tuple[Q, Q],
        c_box: tuple[Q, Q],
        k_lo: Q,
        k_hi: Q,
    ) -> bool:
        sub = [bx for bx in boxes if bx[0][0] <= a_enc[0] and a_enc[1] <= bx[0][1]]
        bs = sorted({b_box[0], b_box[1]} | {v for bx in sub for v in bx[1] if b_box[0] < v < b_box[1]})
        cs = sorted({c_box[0], c_box[1]} | {v for bx in sub for v in bx[2] if c_box[0] < v < c_box[1]})
        ks = sorted({k_lo, k_hi} | {v for bx in sub for v in bx[3] if k_lo < v < k_hi})
        for bi in range(len(bs) - 1):
            b0, b1 = bs[bi], bs[bi + 1]
            for ci in range(len(cs) - 1):
                c0, c1 = cs[ci], cs[ci + 1]
                if b_box == c_box and b0 >= c1:
                    continue
                for ki in range(len(ks) - 1):
                    k0, k1 = ks[ki], ks[ki + 1]
                    if not any(
                        bx[1][0] <= b0 and b1 <= bx[1][1]
                        and bx[2][0] <= c0 and c1 <= bx[2][1]
                        and bx[3][0] <= k0 and k1 <= bx[3][1]
                        for bx in sub
                    ):
                        return False
        return True

    tail30 = (tail30_lo, Q(4))
    n_1d = n_2d = n_3d = 0
    for p_v in range(10, 30):
        bxs = fam_boxes[fam_of_p[p_v]]
        ap = enc_cache[p_v]
        q0 = qmin.get(p_v, p_v)
        kh = kmax[p_v]
        _require(covers_rect_k(bxs, ap, tail30, tail30, Q(1), kh), f"3D tail gap for p={p_v}")
        n_3d += 1
        for q_v in range(q0, 30):
            aq = enc_cache[q_v]
            _require(covers_rect_k(bxs, ap, aq, tail30, Q(1), kh), f"2D tail gap for (p,q)=({p_v},{q_v})")
            n_2d += 1
            for n_v in range(q_v, 30):
                an = enc_cache[n_v]
                ks = [
                    bx[3]
                    for bx in bxs
                    if bx[0][0] <= ap[0] and ap[1] <= bx[0][1]
                    and bx[1][0] <= aq[0] and aq[1] <= bx[1][1]
                    and bx[2][0] <= an[0] and an[1] <= bx[2][1]
                ]
                _require(covers_k_union(ks, Q(1), kh), f"1D triple gap for ({p_v},{q_v},{n_v})")
                n_1d += 1

    dt = round(time.monotonic() - t0, 2)
    print(
        f"[coverage] PASS all 1,470 boxes tile cusp regime & 4,410 zeta charts "
        f"(p30_inf={tail30_cells} 4D cells, 1D={n_1d}, 2D={n_2d}, 3D={n_3d}, zero gaps) in {dt:.2f}s",
        flush=True,
    )
    return {
        "status": "PASS",
        "total_boxes": total_boxes,
        "zeta_charts_verified": zeta_checked,
        "p30_inf_ordered_cells": tail30_cells,
        "triples_1d": n_1d,
        "strips_2d": n_2d,
        "corners_3d": n_3d,
        "seconds": dt,
    }


# ---------------------------------------------------------------------------
# Global peripheral-collar, overlap & fixed-domain polar checks (`--globals`)
# ---------------------------------------------------------------------------

def _verify_globals(certs_dir: Path, smoke: bool = False, jobs: int = 4) -> dict[str, Any]:
    t0 = time.monotonic()
    checked = []
    with tempfile.TemporaryDirectory(prefix="cusp-globals-") as td:
        for p in (10, 11, 12, 13, 14, 15, 16, 18):
            r = subprocess.run(
                [sys.executable, "-I", "-B", str(GLOBALS_DIR / "overlap.py"), "--domain", str(p), "--output", f"{td}/overlap{p}.json"],
                cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            _require(r.returncode == 0, f"overlap D_{p} failed: {r.stdout[-400:]}")
            checked.append(f"overlap_{p}")
        collar_ps = (10,) if smoke else (10, 11, 12, 13, 14, 15, 16, 18)
        for p in collar_ps:
            r = subprocess.run(
                [sys.executable, "-I", "-B", str(GLOBALS_DIR / "peripheral_collar.py"), "--domain", str(p), "--output", f"{td}/collar_{p}.json"],
                cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            _require(r.returncode == 0, f"peripheral_collar D_{p} failed: {r.stdout[-400:]}")
            checked.append(f"collar_{p}")
        if smoke:
            ps_mod = _W["polar_sums"]
            pc_mod = ps_mod.pc
            for p in (14, 15, 16):
                pc_mod.configure(p)
                sp = ps_mod.FIXED_SPECS[p]
                box = [(pc_mod.ALO, sp["a_high"]), (pc_mod.ALO, pc_mod.AHI), (pc_mod.ALO, pc_mod.AHI), (pc_mod.KLO, pc_mod.KHI)]
                a, b, c, k, u = pc_mod.spectral(box)[:5]
                out_v, tr_v = ps_mod.body(a, b, c, k, u, pc_mod.C, pc_mod.I(1), sp["words"], pc_mod.require)
                _require(len(out_v) == 5 * len(sp["words"]) and len(tr_v) == 3, f"polar_sums smoke D_{p}")
                checked.append(f"polar_fixed_smoke_{p}")
        else:
            for p in (14, 15, 16):
                r = subprocess.run(
                    [sys.executable, "-I", "-B", str(GLOBALS_DIR / "polar_sums.py"), "--domain", str(p), "--output", f"{td}/polar_{p}.json"],
                    cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                _require(r.returncode == 0, f"polar_sums D_{p} failed: {r.stdout[-400:]}")
                checked.append(f"polar_fixed_{p}")
        prose_cmd = [sys.executable, "-I", "-B", str(GLOBALS_DIR / "outer_prose.py"), "--output", f"{td}/outer_prose.json"]
        prose_cmd.extend(["--domain", "14"] if smoke else ["--all"])
        r = subprocess.run(prose_cmd, cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        _require(r.returncode == 0, f"outer_prose failed: {r.stdout[-400:]}")
        checked.append("outer_prose_14" if smoke else "outer_prose_14_18")
        tits_cmd = [
            sys.executable, "-I", "-B", str(GLOBALS_DIR / "tits_stars.py"),
            "--certs-dir", str(certs_dir),
            "--jobs", str(jobs),
            "--output", f"{td}/tits_stars.json",
            "--smoke" if smoke else "--all",
        ]
        r = subprocess.run(tits_cmd, cwd=td, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        _require(r.returncode == 0, f"tits_stars failed: {r.stdout[-400:]}")
        checked.append("tits_stars_smoke" if smoke else "tits_stars_all")
    dt = round(time.monotonic() - t0, 2)
    print(f"[globals] PASS {len(checked)} checks ({', '.join(checked)}) in {dt:.1f}s", flush=True)
    return {"status": "PASS", "checks": checked, "seconds": dt}


def _self_test(certs_dir: Path) -> None:
    _init_worker(str(certs_dir))
    lib = _W["lib"]
    _require(lib.test_up_dn_exact() == 1, "self-test: dn/up failed")
    _require(lib.test_f16_exact() == 1, "self-test: f16 failed")
    cinfo = _W["ctx_cache"][(1, 12)]
    K, d, N = 13, 1, 12
    P = np.zeros((2, K, MAT3_DOUBLES), np.float64)
    E = np.zeros((2, MAT3_DOUBLES), np.float64)
    H = np.zeros((1, K, MAT3_DOUBLES), np.float64)
    HE = np.zeros((1, MAT3_DOUBLES), np.float64)
    for m_diag in (0, 4, 8):
        P[0, 0, m_diag * 4 + 0] = P[0, 0, m_diag * 4 + 1] = 2.0
        P[1, 0, m_diag * 4 + 0] = P[1, 0, m_diag * 4 + 1] = 1.0
    md = ctypes.c_double(0.0)
    meth = ctypes.c_int32(0)
    ok = lib.verify_multi_term_residual(
        P.ctypes.data, E.ctypes.data, H.ctypes.data, HE.ctypes.data, K, d, N,
        _i64p(cinfo["lin_idx"]), _u8p(cinfo["deg_ge2"]), _u8p(cinfo["is_even"]),
        _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
        2, _i32p(np.array([0, 1], np.int32)), _dp(np.array([1.0, -0.5])), 0.0, ctypes.byref(md), ctypes.byref(meth),
    )
    _require(ok == 1 and 0.99 < md.value < 1.01, "self-test multi positive")
    ok2 = lib.verify_multi_term_residual(
        P.ctypes.data, E.ctypes.data, H.ctypes.data, HE.ctypes.data, K, d, N,
        _i64p(cinfo["lin_idx"]), _u8p(cinfo["deg_ge2"]), _u8p(cinfo["is_even"]),
        _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
        2, _i32p(np.array([0, 1], np.int32)), _dp(np.array([0.2, -1.0])), 0.0, ctypes.byref(md), ctypes.byref(meth),
    )
    _require(ok2 == 0, "self-test multi negative reject")
    fl = np.zeros(K, np.float64)
    fh = np.zeros(K, np.float64)
    fl[0] = fh[0] = fl[2] = fh[2] = 1.0
    _require(lib.verify_scalar_positive(_dp(fl), _dp(fh), 0.0, 0.0, K, d, N, _u8p(cinfo["is_even"]),
                                        _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
                                        ctypes.byref(md), ctypes.byref(meth)) == 1, "self-test scalar pos")
    fl[0] = fh[0] = -0.5
    fl[2] = fh[2] = 0.0
    _require(lib.verify_scalar_positive(_dp(fl), _dp(fh), 0.0, 0.0, K, d, N, _u8p(cinfo["is_even"]),
                                        _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
                                        ctypes.byref(md), ctypes.byref(meth)) == 0, "self-test scalar neg reject")
    # NaN-rejection self-tests (scalar fast path, scalar Bernstein fallback, and multi-term Hermitian check)
    fl_nan = np.zeros(K, np.float64)
    fh_nan = np.zeros(K, np.float64)
    fl_nan[0] = fh_nan[0] = 2.0
    fl_nan[1] = fh_nan[1] = math.nan
    _require(lib.verify_scalar_positive(_dp(fl_nan), _dp(fh_nan), 0.0, 0.0, K, d, N, _u8p(cinfo["is_even"]),
                                        _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
                                        ctypes.byref(md), ctypes.byref(meth)) == 0, "self-test scalar NaN coeff reject")
    fl_ok = np.zeros(K, np.float64)
    fh_ok = np.zeros(K, np.float64)
    fl_ok[0] = fh_ok[0] = 2.0
    _require(lib.verify_scalar_positive(_dp(fl_ok), _dp(fh_ok), 0.0, math.nan, K, d, N, _u8p(cinfo["is_even"]),
                                        _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
                                        ctypes.byref(md), ctypes.byref(meth)) == 0, "self-test scalar NaN rem reject")
    P_nan = P.copy()
    P_nan[0, 0, 1] = math.nan
    _require(lib.verify_multi_term_residual(
        P_nan.ctypes.data, E.ctypes.data, H.ctypes.data, HE.ctypes.data, K, d, N,
        _i64p(cinfo["lin_idx"]), _u8p(cinfo["deg_ge2"]), _u8p(cinfo["is_even"]),
        _i32p(cinfo["exp_flat"]), _dp(cinfo["uw_lo"]), _dp(cinfo["uw_hi"]),
        2, _i32p(np.array([0, 1], np.int32)), _dp(np.array([1.0, -0.5])), 0.0, ctypes.byref(md), ctypes.byref(meth),
    ) == 0, "self-test multi NaN reject")
    # C11 de Casteljau halving self-test (bank_split_z on degree-4 polynomial f(t) = t^4 -> controls [0,0,0,0,1])
    Pz_in = np.zeros((5, 1, MAT3_DOUBLES), np.float64)
    Ez_in = np.zeros((5, MAT3_DOUBLES), np.float64)
    Pz_in[4, 0, 0] = Pz_in[4, 0, 1] = 1.0
    Pz_l = np.empty_like(Pz_in)
    Ez_l = np.empty_like(Ez_in)
    Pz_r = np.empty_like(Pz_in)
    Ez_r = np.empty_like(Ez_in)
    lib.bank_split_z(Pz_in.ctypes.data, Ez_in.ctypes.data, 1, 1, 0, Pz_l.ctypes.data, Ez_l.ctypes.data)
    lib.bank_split_z(Pz_in.ctypes.data, Ez_in.ctypes.data, 1, 1, 1, Pz_r.ctypes.data, Ez_r.ctypes.data)
    # Left half [0,1/2]: controls [0, 0, 0, 0, 1/16]; right half [1/2,1]: [1/16, 1/8, 1/4, 1/2, 1]
    for j_c, exp_l in enumerate((0.0, 0.0, 0.0, 0.0, 1.0 / 16.0)):
        _require(Pz_l[j_c, 0, 0] <= exp_l <= Pz_l[j_c, 0, 1] and (Pz_l[j_c, 0, 1] - Pz_l[j_c, 0, 0]) < 1e-12, "self-test bank_split_z left")
    for j_c, exp_r in enumerate((1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0)):
        _require(Pz_r[j_c, 0, 0] <= exp_r <= Pz_r[j_c, 0, 1] and (Pz_r[j_c, 0, 1] - Pz_r[j_c, 0, 0]) < 1e-12, "self-test bank_split_z right")
    # Dyadic subcell disjointness self-test (accept genuine partition; reject duplicate, cross-order, and ancestor overlap)
    _require_disjoint_dyadic_paths([((0, 0),), ((0, 1), (1, 0)), ((0, 1), (1, 1))], "self-test valid partition")
    for bad_paths in (
        [((0, 0),), ((0, 0),)],
        [((0, 0), (1, 0)), ((1, 0), (0, 0))],
        [((0, 0),), ((0, 0), (1, 1))],
    ):
        rejected = False
        try:
            _require_disjoint_dyadic_paths(bad_paths, "expected overlap")
        except RuntimeError:
            rejected = True
        _require(rejected, f"self-test failed to reject overlapping subcells {bad_paths}")
    # Symbolic FLINT verification of all 63 entries of engine/centered_base.json directly from S, R, C, H
    cb_rep = _W["catalogue"].verify_centered_base()
    _require(cb_rep == {"matrices": 7, "entries": 63}, "self-test centered_base symbolic check")
    print(
        "[self-test] Pillar 2 C11 cusp_core + symbolic centered_base (63/63) PASS "
        "(dn/up, f16, multi-term, scalar, NaN-reject, de Casteljau, disjointness)",
        flush=True,
    )


def _enumerate_boxes(certs_dir: Path, families: tuple[str, ...]) -> list[tuple[str, str]]:
    out = []
    for fam in families:
        con = sqlite3.connect(f"file:{certs_dir / f'{fam}.sqlite'}?mode=ro", uri=True)
        for (cid,) in con.execute("SELECT case_id FROM cusp_box_v1 ORDER BY case_id"):
            out.append((fam, cid))
        con.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--certs-dir", type=Path, default=DEFAULT_CERTS_DIR)
    ap.add_argument("--case", action="append")
    ap.add_argument("--family", action="append")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--globals", action="store_true", help="Also verify global peripheral-collar, overlap, and fixed-domain polar checks")
    ap.add_argument("--coverage", action="store_true", help="Verify exact 256-bit global box-tiling coverage of all 1,470 boxes")
    ap.add_argument("--stages", default="basic,pairs,multi,path,polar")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    certs_dir = args.certs_dir.resolve()
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    _self_test(certs_dir)

    cov_rep = _verify_domain_coverage(certs_dir) if (args.all or args.smoke or args.globals or args.coverage) else None
    glob_rep = _verify_globals(certs_dir, smoke=args.smoke, jobs=args.jobs) if args.globals else None

    targets: list[tuple[str, str]] = []
    if args.all:
        targets = _enumerate_boxes(certs_dir, FAMILIES)
    else:
        if args.smoke:
            targets.extend(tuple(c.split("/", 1)) for c in SMOKE_CASES)  # type: ignore[misc]
        if args.family:
            targets.extend(_enumerate_boxes(certs_dir, tuple(args.family)))
        if args.case:
            targets.extend(tuple(c.split("/", 1)) for c in args.case)  # type: ignore[misc]

    seen = set()
    uniq = []
    for t in targets:
        if t not in seen:
            seen.add(t)
            uniq.append(t)

    t0 = time.monotonic()
    results = []
    if uniq:
        tasks = [(fam, cid, stages) for fam, cid in uniq]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.jobs, len(tasks)), initializer=_init_worker, initargs=(str(certs_dir),)) as pool:
            for idx, res in enumerate(pool.imap_unordered(_verify_one_box, tasks, chunksize=1), 1):
                results.append(res)
                if len(tasks) <= 20 or idx % 50 == 0 or idx == len(tasks):
                    print(
                        f"[{time.monotonic()-t0:6.1f}s] {idx:4d}/{len(tasks)} PASS {res['case']:12s} "
                        f"(d={res['d']} tree={res.get('tree_pairs',0):9,d} pairs={res.get('pair_controls',0):7,d} "
                        f"multi={res.get('multi_cells',0):5d} path={res.get('path_rows',0):5d} "
                        f"polar={res.get('polar_boxes','-')} tot={res['total_sec']:.1f}s)",
                        flush=True,
                    )

    results.sort(key=lambda r: r["case"])
    elapsed = round(time.monotonic() - t0, 2)
    report = {
        "schema": "cusp-box-v1",
        "status": "ALL_CUSP_BOXES_VERIFIED",
        "stages": sorted(stages),
        "coverage": cov_rep,
        "globals": glob_rep,
        "cases_verified": len(results),
        "total_tree_pairs": sum(r.get("tree_pairs", 0) for r in results),
        "total_pair_controls": sum(r.get("pair_controls", 0) for r in results),
        "total_multi_cells": sum(r.get("multi_cells", 0) for r in results),
        "total_path_rows": sum(r.get("path_rows", 0) for r in results),
        "wall_seconds": elapsed,
        "cases": results,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        f"\nALL PASS (cusp-box-v1): {len(results)} boxes | tree={report['total_tree_pairs']:,} | "
        f"pairs={report['total_pair_controls']:,} | multi={report['total_multi_cells']:,} | "
        f"path={report['total_path_rows']:,} in {elapsed:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
