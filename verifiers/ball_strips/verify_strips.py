#!/usr/bin/env python3
"""Pillar 3: Unified FLINT/arb ball-arithmetic verifier for all finite-order strip,
cusp, branch, infinite-column family, and type-map certificates (`p in {10, 11, 12, 13}`).

Reads directly from the unified `ball_strip_v1` table in `certificates/strip_certs.sqlite`.

Schema `ball_strip_v1` (434 records):
  - strip  : 116 Type A strip certificates
  - cusp   : 313 Type B cusp certificates (parameterized `taylor_order` 20 or 30; + 313 `branch` checks)
  - family :   5 infinite-order family certificates (`p in {10, 11, 12, 13}`)
  + 200-bit/300-bit FLINT/arb `type_map` & closed-interval `coverage` proof (`NA` table).

Usage:
    python3 -I -B verifiers/ball_strips/verify_strips.py --smoke --jobs 6
    python3 -I -B verifiers/ball_strips/verify_strips.py --all --jobs 8
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sqlite3
import struct
import sys
import time
from fractions import Fraction as Fr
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
DEFAULT_DB = HERE.parents[1] / "certificates" / "strip_certs.sqlite"

if not __debug__:
    raise RuntimeError("Mathematical assertions must remain enabled (do not run with -O)")


def _require(ok: bool, msg: str = "verification check failed") -> None:
    if not ok:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Unified in-RAM unpacker for `ball_strip_v1`
# ---------------------------------------------------------------------------

def _read_arr(raw: bytes, off: int, count: int, dtype_str: str) -> tuple[np.ndarray, int]:
    nbytes = count * np.dtype(dtype_str).itemsize
    arr = np.frombuffer(raw, dtype=dtype_str, count=count, offset=off)
    return arr, off + nbytes


def _unpack_ball_strip_v1(
    kind: str, taylor_order: int, meta_json: str,
    exact_z: bytes, pairs_z: bytes, tails_z: bytes | None, bulk_z: bytes | None,
    dctx: zstd.ZstdDecompressor,
) -> dict[str, Any]:
    meta = json.loads(meta_json)
    _require(int(meta["ORD"]) == taylor_order, "taylor_order mismatch")

    # 1. exact (N_ex, 3) int32
    ex_raw = dctx.decompress(exact_z)
    (n_ex,) = struct.unpack_from("<I", ex_raw, 0)
    exact_arr, off = _read_arr(ex_raw, 4, n_ex * 3, "<i4")
    _require(off == len(ex_raw), "exact trailing bytes")
    exact_arr = exact_arr.reshape(n_ex, 3)

    # 2. pairs BS1P (ix, iy, al, mu, tcnt, tw, tc)
    p_raw = dctx.decompress(pairs_z)
    _require(p_raw[:4] == b"BS1P", "bad BS1P magic")
    n_p, n_t = struct.unpack_from("<II", p_raw, 4)
    off = 12
    ix, off = _read_arr(p_raw, off, n_p, "<i4")
    iy, off = _read_arr(p_raw, off, n_p, "<i4")
    al, off = _read_arr(p_raw, off, n_p, "<f8")
    mu, off = _read_arr(p_raw, off, n_p, "<f8")
    tcnt, off = _read_arr(p_raw, off, n_p, "<u2")
    tw, off = _read_arr(p_raw, off, n_t, "<i4")
    tc, off = _read_arr(p_raw, off, n_t, "<f8")
    _require(off == len(p_raw), "BS1P trailing bytes")
    tptr = np.empty(n_p + 1, dtype=np.int64)
    tptr[0] = 0
    if n_p:
        np.cumsum(tcnt, out=tptr[1:])
    _require(int(tptr[-1]) == n_t, "BS1P tptr census")

    # 3. optional tails BS1T
    t1 = t1m = t2 = t2m = None
    if tails_z is not None:
        t_raw = dctx.decompress(tails_z)
        _require(t_raw[:4] == b"BS1T", "bad BS1T magic")
        n1, n2 = struct.unpack_from("<II", t_raw, 4)
        off = 12
        t1_a, off = _read_arr(t_raw, off, n1 * 2, "<i4")
        t1m_a, off = _read_arr(t_raw, off, n1 * 2, "<f8")
        t2_a, off = _read_arr(t_raw, off, n2 * 3, "<i4")
        t2m_a, off = _read_arr(t_raw, off, n2 * 2, "<f8")
        _require(off == len(t_raw), "BS1T trailing bytes")
        t1 = t1_a.reshape(n1, 2)
        t1m = t1m_a.reshape(n1, 2)
        t2 = t2_a.reshape(n2, 3)
        t2m = t2m_a.reshape(n2, 2)

    # 4. optional bulk BS1B
    bk = bq = bm = None
    if bulk_z is not None:
        b_raw = dctx.decompress(bulk_z)
        _require(b_raw[:4] == b"BS1B", "bad BS1B magic")
        (nb,) = struct.unpack_from("<I", b_raw, 4)
        off = 8
        bk_a, off = _read_arr(b_raw, off, nb * 4, "<i8")
        bq_a, off = _read_arr(b_raw, off, nb * 4, "<i8")
        bm_a, off = _read_arr(b_raw, off, nb * 3, "<f8")
        _require(off == len(b_raw), "BS1B trailing bytes")
        bk = bk_a.reshape(nb, 4)
        bq = bq_a.reshape(nb, 4)
        bm = bm_a.reshape(nb, 3)

    ct: dict[str, Any] = dict(meta)
    ct["exact"] = [tuple(int(v) for v in row) for row in exact_arr]
    ct["failed"] = []

    if kind == "strip":
        ct["RHO_FACTOR"] = Fr(meta["RHO_FACTOR"])
        pieces = []
        k = 0
        for lo, hi, cnt in meta["pieces"]:
            kern = []
            for j in range(k, k + cnt):
                tg = [(int(tw[t_]), float(tc[t_])) for t_ in range(int(tptr[j]), int(tptr[j + 1]))]
                kern.append((int(ix[j]), int(iy[j]), (float(al[j]), float(mu[j]), tg)))
            k += cnt
            pieces.append(dict(lo=Fr(lo), hi=Fr(hi), kern=kern))
        _require(k == n_p, "strip piece census")
        ct["pieces"] = pieces

    elif kind == "cusp":
        _require(t1 is not None and t1m is not None and t2 is not None and t2m is not None)
        ct["RHO_FACTOR"] = Fr(meta["RHO_FACTOR"])
        ct["phibox"] = (Fr(meta["phibox"][0]), Fr(meta["phibox"][1]))
        pieces = []
        k = k1 = k2 = 0
        for lo, hi, cnt, c1, c2 in meta["pieces"]:
            kern = []
            for j in range(k, k + cnt):
                tg = [(int(tw[t_]), float(tc[t_])) for t_ in range(int(tptr[j]), int(tptr[j + 1]))]
                kern.append((int(ix[j]), int(iy[j]), (float(al[j]), float(mu[j]), tg)))
            k += cnt
            l1 = [(int(t1[j, 0]), int(t1[j, 1]), (float(t1m[j, 0]), float(t1m[j, 1]))) for j in range(k1, k1 + c1)]
            k1 += c1
            l2 = [(int(t2[j, 0]), int(t2[j, 1]), int(t2[j, 2]), (float(t2m[j, 0]), float(t2m[j, 1]))) for j in range(k2, k2 + c2)]
            k2 += c2
            pieces.append(dict(lo=Fr(lo), hi=Fr(hi), kern=kern, t1=l1, t2=l2))
        _require(k == n_p and k1 == len(t1) and k2 == len(t2), "cusp piece census")
        ct["pieces"] = pieces

    elif kind == "family":
        _require(t1 is not None and t1m is not None and t2 is not None and t2m is not None)
        _require(bk is not None and bq is not None and bm is not None)
        for key in ("gc", "dg", "rhi"):
            ct[key] = Fr(meta[key])
        ct["phibox"] = (Fr(meta["phibox"][0]), Fr(meta["phibox"][1]))
        pieces = []
        k = k1 = k2 = k3 = 0
        for lo, hi, cnt, c1, c2, c3 in meta["pieces"]:
            kern = []
            for j in range(k, k + cnt):
                tg = [(int(tw[t_]), float(tc[t_])) for t_ in range(int(tptr[j]), int(tptr[j + 1]))]
                kern.append((int(ix[j]), int(iy[j]), (float(al[j]), float(mu[j]), tg)))
            k += cnt
            l1 = [(int(t1[j, 0]), int(t1[j, 1]), (float(t1m[j, 0]), float(t1m[j, 1]))) for j in range(k1, k1 + c1)]
            k1 += c1
            l2 = [(int(t2[j, 0]), int(t2[j, 1]), int(t2[j, 2]), (float(t2m[j, 0]), float(t2m[j, 1]))) for j in range(k2, k2 + c2)]
            k2 += c2
            lb = []
            for j in range(k3, k3 + c3):
                bkind = ("T", int(bk[j, 1])) if bk[j, 0] == 0 else ("B", int(bk[j, 1]))
                x1 = Fr(int(bq[j, 0]), int(bq[j, 1]))
                x2 = Fr(int(bq[j, 2]), int(bq[j, 3]))
                cert = (
                    (float(bm[j, 0]), float(bm[j, 1]))
                    if bk[j, 3] < 0
                    else (float(bm[j, 0]), float(bm[j, 1]), int(bk[j, 3]), float(bm[j, 2]))
                )
                lb.append((bkind, int(bk[j, 2]), x1, x2, cert))
            k3 += c3
            pieces.append(dict(lo=Fr(lo), hi=Fr(hi), kern=kern, t1=l1, t2=l2, bulk=lb))
        _require(k == n_p and k1 == len(t1) and k2 == len(t2) and k3 == len(bk), "family piece census")
        ct["pieces"] = pieces

    else:
        raise ValueError(f"unknown ball_strip_v1 kind {kind}")
    return ct


# ---------------------------------------------------------------------------
# Unified worker pool (ZERO subprocesses, ZERO temp files, ZERO monkey-patches)
# ---------------------------------------------------------------------------

_W_CON: sqlite3.Connection | None = None
_W_DCTX: zstd.ZstdDecompressor | None = None


def _init_worker(db_str: str) -> None:
    global _W_CON, _W_DCTX
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    _W_CON = sqlite3.connect(f"file:{db_str}?mode=ro", uri=True)
    _W_DCTX = zstd.ZstdDecompressor()


def _run_one(task: tuple[str, str]) -> dict[str, Any]:
    """Run one check: (check_kind, cert_id)."""
    check_kind, cert_id = task
    _require(_W_CON is not None and _W_DCTX is not None)
    t0 = time.monotonic()
    row = _W_CON.execute(
        "SELECT kind, taylor_order, meta_json, exact_zstd, pairs_zstd, tails_zstd, bulk_zstd "
        "FROM ball_strip_v1 WHERE cert_id=?",
        (cert_id,),
    ).fetchone()
    _require(row is not None, f"missing cert {cert_id}")
    kind, order, meta_json, ex_z, pr_z, tl_z, bk_z = row

    if check_kind == "branch":
        import replay_branch
        rep = replay_branch.verify_meta(json.loads(meta_json), log=lambda _s: None)
    else:
        ct = _unpack_ball_strip_v1(kind, order, meta_json, ex_z, pr_z, tl_z, bk_z, _W_DCTX)
        if check_kind == "strip":
            import replay_strip
            rep = replay_strip.verify_dict(ct, log=lambda _s: None)
        elif check_kind == "cusp":
            import replay_cusp
            rep = replay_cusp.verify_dict(ct, log=lambda _s: None)
        elif check_kind == "family":
            import replay_family
            rep = replay_family.verify_dict(ct, log=lambda _s: None)
        else:
            raise ValueError(f"unknown check_kind {check_kind}")

    return {
        "kind": check_kind,
        "cert_id": cert_id,
        "order": order,
        "status": "PASS",
        "seconds": round(time.monotonic() - t0, 2),
        "triple": rep.get("triple") if isinstance(rep, dict) else None,
    }


# ---------------------------------------------------------------------------
# Self-contained FLINT/arb Type Map & Closed-Interval Coverage (p = 10..13)
# ---------------------------------------------------------------------------

PD = {
    10: dict(alo=Fr(14819, 4096), ahi=Fr(14820, 4096),
             beta0=Fr(143, 2048), g1=Fr(1523, 1024), g2=Fr(-197, 1024), beta1=Fr(455, 2048)),
    11: dict(alo=Fr(15083, 4096), ahi=Fr(15084, 4096),
             beta0=Fr(73, 512), g1=Fr(1537, 1024), g2=Fr(-167, 1024), beta1=None),
    12: dict(alo=Fr(15286, 4096), ahi=Fr(15287, 4096),
             beta0=Fr(203, 1024), g1=Fr(773, 512), g2=Fr(7, 128), beta1=None),
    13: dict(alo=Fr(15445, 4096), ahi=Fr(15446, 4096),
             beta0=None, g1=None, g2=None, beta1=None),
}

NA = {
    10: {10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 16, 16: 17, 17: 19, 18: 21, 19: 24,
         20: 27, 21: 31, 22: 36, 23: 44, 24: 59, 25: 113},
    11: {11: 12, 12: 14, 13: 16, 14: 19, 15: 23, 16: 31, 17: 49},
    12: {12: 17, 13: 22, 14: 33},
    13: {13: 40},
}


def verify_type_map_and_coverage() -> dict[str, Any]:
    """200-bit/300-bit FLINT arb verification of Type A/Type B map & closed-interval coverage for p=10..13."""
    import sympy as sp
    from flint import arb, fmpq, ctx as flint_ctx

    t0 = time.monotonic()
    a_, b_, c_, Y_ = sp.symbols("a b c Y")
    L_ = c_ + a_ * b_ - 4 - Y_
    P_ = a_ * b_ * c_
    sg_ = a_ + b_ + c_ - 3
    n2_ = P_ - sg_ * L_ + sg_ ** 2
    re3_ = (L_ ** 3 - 3 * P_ * L_) / 2 - 3 * sg_ * (L_ ** 2 / 2 - P_) + 3 * sg_ ** 2 * L_ / 2 - sg_ ** 3
    fB = sp.expand(n2_ ** 2 - 8 * re3_ + 18 * n2_ - 27)
    co = [sp.Poly(cf, a_, b_, c_) for cf in sp.Poly(fB, Y_).all_coeffs()]
    _require(len(co) == 4 and co[0].as_expr() == 4, "f_B cubic leading coefficient")
    gens = co[3].gens
    dc0_dc = sp.Poly(sp.diff(co[3].as_expr(), gens[2]), *gens)
    dc0_db = sp.Poly(sp.diff(co[3].as_expr(), gens[1]), *gens)

    def _ev(poly, a_v, bb_v, cc_v):
        tot = arb(0)
        for (i, j, k), cf in poly.terms():
            tot += arb(fmpq(int(cf.p), int(cf.q))) * a_v ** i * bb_v ** j * cc_v ** k
        return tot

    def _ang(m):
        return 4 * (arb.pi() / m).cos() ** 2

    flint_ctx.prec = 200
    tm_boxes = tm_typeB_small = tm_typeB_region = 0
    for p, tab in NA.items():
        a = _ang(p)
        Q_max = max(tab)
        for q, N_val in tab.items():
            _require(N_val >= q, "NA table order")
            bb = _ang(q)
            _require(bool(_ev(co[3], a, bb, _ang(N_val)) > 0), f"type A at first order {p},{q},{N_val}")
            stack = [(_ang(N_val), arb(4))]
            while stack:
                l, h = stack.pop()
                cc = l.union(h)
                if bool(_ev(dc0_dc, a, bb, cc) > 0) and bool(_ev(co[2], a, bb, cc) > 0) and bool(_ev(co[1], a, bb, cc) > 0):
                    tm_boxes += 1
                    continue
                _require(bool((h - l).mid() > arb(2) ** (-40)), f"type A failed {p},{q}")
                m = (l + h) / 2
                stack += [(l, m), (m, h)]
            for nn in range(q, N_val):
                cc = _ang(nn)
                c0 = _ev(co[3], a, bb, cc)
                _require(bool(c0 < 0), f"type B c0 < 0 failed {p},{q},{nn}")
                tm_typeB_small += 1
        blo = _ang(Q_max + 1)
        stack = [(blo, arb(4), blo, arb(4))]
        while stack:
            bl, bh, cl, ch = stack.pop()
            if bool(ch < bl):
                continue
            bI, cI = bl.union(bh), cl.union(ch)
            bm, cm = (bl + bh) / 2, (cl + ch) / 2
            val = _ev(co[3], a, bm, cm) + _ev(dc0_db, a, bI, cI) * (bI - bm) + _ev(dc0_dc, a, bI, cI) * (cI - cm)
            if bool(val < 0):
                tm_typeB_region += 1
                continue
            _require(bool((bh - bl).mid() > arb(2) ** (-40)), f"type B region {p}")
            stack += [(bl, bm, cl, cm), (bl, bm, cm, ch), (bm, bh, cl, cm), (bm, bh, cm, ch)]

    flint_ctx.prec = 300
    def sin2(m):
        return 4 * (arb.pi() / m).sin() ** 2
    def fr(v):
        return arb(fmpq(v.numerator, v.denominator))

    def in_minus(p, q, n):
        dd = PD[p]
        if dd["beta0"] is None:
            return False
        be, ga = sin2(q), (sin2(n) if n else arb(0))
        if dd["beta1"] is not None:
            if bool(be > fr(dd["beta1"])):
                return True
            _require(bool(be < fr(dd["beta1"])), f"undecided beta1 {p},{q}")
        w = be - fr(dd["beta0"])
        if bool(w < 0):
            return False
        _require(bool(w > 0), f"undecided beta0 {p},{q}")
        g = w * (fr(dd["g1"]) + fr(dd["g2"]) * w)
        if bool(ga < g):
            return True
        _require(bool(ga > g), f"undecided curve {p},{q},{n}")
        return False

    cov_checked = 0
    for p, tab in NA.items():
        for q, N_val in tab.items():
            if in_minus(p, q, None):
                n = q
                while not in_minus(p, q, n):
                    n += 1
                    _require(n < 10 ** 6, "coverage search bound")
                _require(n >= N_val, "covered triple must be Type A")
            cov_checked += 1

    return {
        "status": "PASS",
        "type_A_boxes": tm_boxes,
        "type_B_small_triples": tm_typeB_small,
        "type_B_region_boxes": tm_typeB_region,
        "coverage_pairs": cov_checked,
        "seconds": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--smoke", action="store_true", help="Representative subset across strip, cusp(20&30), branch, family(p=10..13), type_map")
    ap.add_argument("--all", action="store_true", help="Verify all 434 certificates + 313 branch + type_map/coverage")
    ap.add_argument("--suites", default="strip,cusp,branch,family,type_map")
    ap.add_argument("--cert", action="append", help="Specific cert_id(s) to verify")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    db_path = args.db.resolve()
    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    if not args.smoke and not args.all and not args.cert:
        args.all = True

    t0 = time.monotonic()
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = con.execute("SELECT cert_id, kind, p, taylor_order FROM ball_strip_v1 ORDER BY cert_id").fetchall()
    con.close()

    by_kind: dict[str, list[tuple[str, int, int]]] = {"strip": [], "cusp": [], "family": []}
    kind_of: dict[str, str] = {}
    for cid, k, p_v, ord_v in rows:
        by_kind[k].append((cid, p_v, ord_v))
        kind_of[cid] = k
    _require(len(by_kind["strip"]) == 116 and len(by_kind["cusp"]) == 313 and len(by_kind["family"]) == 5,
             "ball_strip_v1 census mismatch")

    tasks: list[tuple[str, str]] = []
    if args.cert:
        for cid in args.cert:
            tasks.append((kind_of[cid], cid))
    else:
        if "strip" in suites:
            ids = [by_kind["strip"][0][0]] if args.smoke else [c for c, _, _ in by_kind["strip"]]
            tasks.extend(("strip", c) for c in ids)
        if "cusp" in suites:
            if args.smoke:
                # Include one order-20 cusp AND the order-30 cusp (cusp_10_25_112) in the SAME pool!
                c20 = next(c for c, _, o in by_kind["cusp"] if o == 20)
                c30 = next(c for c, _, o in by_kind["cusp"] if o == 30)
                ids = [c20, c30]
            else:
                ids = [c for c, _, _ in by_kind["cusp"]]
            tasks.extend(("cusp", c) for c in ids)
        if "branch" in suites:
            if args.smoke:
                c20 = next(c for c, _, o in by_kind["cusp"] if o == 20)
                c30 = next(c for c, _, o in by_kind["cusp"] if o == 30)
                ids = [c20, c30]
            else:
                ids = [c for c, _, _ in by_kind["cusp"]]
            tasks.extend(("branch", c) for c in ids)
        if "family" in suites:
            if args.smoke:
                f10 = next(c for c, p_v, _ in by_kind["family"] if p_v == 10)
                f13 = next(c for c, p_v, _ in by_kind["family"] if p_v == 13)
                ids = [f10, f13]
            else:
                ids = [c for c, _, _ in by_kind["family"]]
            tasks.extend(("family", c) for c in ids)

    # Run longest tasks first (family -> cusp -> strip -> branch) for optimal pool utilization
    prio = {"family": 0, "cusp": 1, "strip": 2, "branch": 3}
    tasks.sort(key=lambda t: (prio[t[0]], t[1]))

    counts: dict[str, int] = {}
    results: list[dict[str, Any]] = []
    if tasks:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.jobs, len(tasks)), initializer=_init_worker, initargs=(str(db_path),)) as pool:
            for idx, res in enumerate(pool.imap_unordered(_run_one, tasks, chunksize=1), 1):
                results.append(res)
                counts[res["kind"]] = counts.get(res["kind"], 0) + 1
                if len(tasks) <= 20 or idx % 50 == 0 or idx == len(tasks):
                    print(f"[{time.monotonic()-t0:6.1f}s] {idx:4d}/{len(tasks)} PASS {res['kind']:7s} {res['cert_id']} (ord={res['order']}, {res['seconds']:.2f}s)", flush=True)

    tm_rep = None
    if "type_map" in suites and not args.cert:
        tm_rep = verify_type_map_and_coverage()
        counts["type_map"] = 1
        print(f"[{time.monotonic()-t0:6.1f}s] PASS type_map & coverage (A_boxes={tm_rep['type_A_boxes']}, B_small={tm_rep['type_B_small_triples']}, B_reg={tm_rep['type_B_region_boxes']}, cov={tm_rep['coverage_pairs']}, {tm_rep['seconds']:.2f}s)", flush=True)

    elapsed = round(time.monotonic() - t0, 2)
    report = {
        "schema": "ball-strip-v1",
        "status": "ALL_BALL_STRIP_SUITES_VERIFIED",
        "smoke": args.smoke,
        "counts": counts,
        "total_checks": sum(counts.values()),
        "type_map": tm_rep,
        "wall_seconds": elapsed,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"\nALL PASS (ball-strip-v1): {report['total_checks']} checks {counts} in {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
