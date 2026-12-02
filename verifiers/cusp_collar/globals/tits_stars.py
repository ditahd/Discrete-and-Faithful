#!/usr/bin/env python3
"""Exact Tits normal-form and Coxeter star audit for the Pillar 2 cusp catalogue.

Verifies from first principles in the Coxeter triangle groups

    W(p, q, n) = <S, R, C | S^2 = R^2 = C^2 = (RC)^p = (SC)^q = (SR)^n = 1>

using Tits's word-problem theorem (braid closure + dihedral shortening) and the
right/left B-stability lemma (B = SRC):
  1. Small finite Coxeter self-test: |W(3,3,2)|=24, |W(4,3,2)|=48, |W(5,3,2)|=120, |W(2,2,7)|=28.
  2. Free-product census W(inf, inf, inf): exactly 10 own-coset short sources.
  3. For every domain p in {10..17} and every order pattern (p, q, n) with Q_min(p) <= q <= n in {Q_min(p)..29, G}:
       - Exact identity-coset short sources (30 for p <= 12, 0 for p >= 13)
       - Exact generator-coset short sources (10 free-product + order-p extras)
       - Every assigned star in engine/catalogue.py is an exact star; exact star offsets lie in {-1, 0, 1}
       - Catalogue star exactness on group elements (union over congruent names equals exact star set)
       - Tail elements at finite orders 26 <= m <= 29 have exact star set {(nu, 0)}
       - Every extended reflection word shipped in certificates/cusp_boxes/*.sqlite is a reduced
         odd-length palindrome involution outside D_0, D_1, D_2 with empty star set and 15 pairwise
         distinct B^j*rho cosets disjoint from all short-source cosets
       - Zero generic braid-length violations (gen_viol == 0)
  4. Box-level witness verification across all 1,470 shipped cusp boxes: every `own_aliases_exact`,
     `k_names`, `excused_k_names`, and `excused_exact_own_star` witness in `box_spec` / `pos_certs`
     is verified as an exact word identity in W(p, q, n).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sqlite3
import struct
import sys
import time
from fractions import Fraction as Q
from pathlib import Path
from typing import Any

import zstandard as zstd

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parent / "engine"
DEFAULT_CERTS_DIR = HERE.parents[2] / "certificates" / "cusp_boxes"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import catalogue

GEN = "SRC"
PAIRS = (("S", "R"), ("R", "C"), ("C", "S"))
DIHEDRAL_SETS = (frozenset("SR"), frozenset("RC"), frozenset("CS"))

QMIN = {10: 26, 11: 18, 12: 15, 13: 14, 14: 14, 15: 15, 16: 16, 17: 17}
FAMILY_FOR_P = {10: "p10", 11: "p11", 12: "p12", 13: "p13", 14: "p14", 15: "p15", 16: "p16_17", 17: "p16_17"}
ALL_FAMILIES = ("p10", "p11", "p12", "p13", "p14", "p15", "p16_17", "p18_29", "p30_inf")


def _require(ok: bool, msg: str = "Tits normal-form check failed") -> None:
    if not ok:
        raise RuntimeError(msg)


def fred(w: str) -> str:
    """Free reduction (delete adjacent identical generators)."""
    while True:
        v = w.replace("SS", "").replace("RR", "").replace("CC", "")
        if len(v) == len(w):
            return v
        w = v


def inv(w: str) -> str:
    return w[::-1]


def b_word(m: int) -> str:
    return "SRC" * m if m >= 0 else "CRS" * (-m)


def gword(nu: int, k: int, e: int) -> str:
    """Unreduced word of T_nu^k * r_nu^e, where T_nu = ab and r_nu = a."""
    a, b = GEN[nu], GEN[(nu + 1) % 3]
    if k >= 0:
        return fred((a + b) * k + a * e)
    return fred((b + a) * (-k) + a * e)


def alt(x: str, y: str, r: int) -> str:
    """Alternating word x y x ... of length r."""
    return ((x + y) * ((r + 1) // 2))[:r]


def norm_order(m: Any) -> int | None:
    if m in (None, "G", "g", 0, float("inf")):
        return None
    return int(m)


class Cox:
    """Exact Tits normal-form engine for the triangle Coxeter group W(p, q, n)."""

    def __init__(self, p: Any, q: Any, n: Any, generic_bound: int = 30) -> None:
        p_n = norm_order(p)
        q_n = norm_order(q)
        n_n = norm_order(n)
        self.pqn = (p_n, q_n, n_n)
        self.orders = (n_n, p_n, q_n)  # m_0 (SR), m_1 (RC), m_2 (CS)
        self.fin: list[tuple[re.Pattern[str], int, dict[int, int]]] = []
        self.gen: list[tuple[re.Pattern[str], re.Pattern[str]]] = []
        for (x, y), m in zip(PAIRS, self.orders):
            if m is None:
                self.gen.append((
                    re.compile(f"[{x}{y}]{{{generic_bound},}}"),
                    re.compile(f"[{x}{y}]{{20,}}"),
                ))
            else:
                _require(m >= 2, f"invalid Coxeter order {m}")
                self.fin.append((
                    re.compile(f"[{x}{y}]{{{m},}}"),
                    m,
                    str.maketrans(x + y, y + x),
                ))
        self.cache: dict[str, tuple[str, tuple[str, ...]]] = {}
        self.gen_viol = 0
        self.gmax = 0

    def reduce(self, w: str) -> tuple[str, tuple[str, ...]]:
        """Return (normal_form, tuple_of_all_reduced_words) via Tits's theorem."""
        w = fred(w)
        cached = self.cache.get(w)
        if cached is not None:
            return cached
        w0 = w
        fin = self.fin
        while True:
            seen = {w}
            stack = [w]
            restart = None
            while stack and restart is None:
                u = stack.pop()
                for rx, m, tr in fin:
                    for mt in rx.finditer(u):
                        a, b = mt.span()
                        r = b - a
                        if r > m:
                            r2 = r % (2 * m)
                            if r2 <= m:
                                new = alt(u[a], u[a + 1], r2)
                            else:
                                new = alt(u[a + 1], u[a], 2 * m - r2)
                            restart = fred(u[:a] + new + u[b:])
                            break
                        v = u[:a] + u[a:b].translate(tr) + u[b:]
                        if "SS" in v or "RR" in v or "CC" in v:
                            restart = fred(v)
                            break
                        if v not in seen:
                            seen.add(v)
                            stack.append(v)
                    if restart is not None:
                        break
            if restart is None:
                break
            w = restart
        cls = tuple(sorted(seen))
        res = (cls[0], cls)
        for g30, g20 in self.gen:
            for c in cls:
                if g20.search(c):
                    self.gmax = max(self.gmax, max(len(z) for z in g20.findall(c)))
                    if g30.search(c):
                        self.gen_viol += 1
        self.cache[w0] = res
        for c in cls:
            self.cache[c] = res
        return res

    def nf(self, w: str) -> str:
        return self.reduce(w)[0]

    def eq(self, u: str, v: str) -> bool:
        return self.nf(u) == self.nf(v)

    def power_of_b(self, w: str) -> int | None:
        z = self.nf(w)
        if len(z) % 3:
            return None
        m = len(z) // 3
        if z == "SRC" * m:
            return m
        if z == "CRS" * m:
            return -m
        return None

    def in_k(self, w: str) -> bool:
        return self.power_of_b(w) is not None

    def same_coset(self, u: str, v: str) -> bool:
        return self.in_k(inv(u) + v)

    def parabolics(self, w: str) -> list[int]:
        s = set(self.nf(w))
        return [mu for mu in range(3) if s <= DIHEDRAL_SETS[mu]]

    @staticmethod
    def rstable(cls: tuple[str, ...], t: int) -> bool:
        suffix = "SRC" if t > 0 else "CRS"
        return all(c.endswith(suffix) for c in cls)

    @staticmethod
    def lstable(cls: tuple[str, ...], t: int) -> bool:
        prefix = "SRC" if t > 0 else "CRS"
        return all(c.startswith(prefix) for c in cls)

    def row_scan(self, w: str, cap: int = 60) -> list[tuple[int, str, tuple[str, ...]]]:
        z, cls = self.reduce(w)
        up = []
        m, cur, cc = 0, z, cls
        while not self.rstable(cc, +1):
            m += 1
            _require(m <= cap, "row_scan cap exceeded (+)")
            cur, cc = self.reduce(cur + "SRC")
            up.append((m, cur, cc))
        down = []
        m, cur, cc = 0, z, cls
        while not self.rstable(cc, -1):
            m -= 1
            _require(-m <= cap, "row_scan cap exceeded (-)")
            cur, cc = self.reduce(cur + "CRS")
            down.append((m, cur, cc))
        return down[::-1] + [(0, z, cls)] + up

    def coset_key(self, w: str) -> str:
        return min((len(z), z) for _, z, _ in self.row_scan(w))[1]

    def star_scan(self, g: str, cap: int = 40) -> dict[tuple[int, int], tuple[int, str]]:
        g = self.nf(g)
        out: dict[tuple[int, int], tuple[int, str]] = {}
        for sg, blk in ((+1, "SRC"), (-1, "CRS")):
            cur = g
            t = 0
            while True:
                row = self.row_scan(cur)
                if not (sg == -1 and t == 0):
                    for m, d, _ in row:
                        s = set(d)
                        if len(s) <= 2:
                            _require(bool(d), "identity encountered in star_scan: element lies in K")
                            for mu in range(3):
                                if s <= DIHEDRAL_SETS[mu]:
                                    out.setdefault((mu, -sg * t), (m, d))
                if all(self.lstable(cc, sg) for _, _, cc in row):
                    break
                t += 1
                _require(t <= cap, "star_scan cap exceeded")
                cur = self.nf(blk + cur)
        return out


# ---------------------------------------------------------------------------
# Fast small-order self-test of the Tits engine
# ---------------------------------------------------------------------------

def _selftest_cox() -> None:
    expected_orders = (
        ((3, 3, 2), 24),
        ((4, 3, 2), 48),
        ((5, 3, 2), 120),
        ((2, 2, 7), 28),
    )
    for (p, q, n), size in expected_orders:
        w_grp = Cox(p, q, n)
        seen = {""}
        frontier = [""]
        while frontier:
            nxt = []
            for u in frontier:
                for s in GEN:
                    z = w_grp.nf(u + s)
                    if z not in seen:
                        seen.add(z)
                        nxt.append(z)
            frontier = nxt
        _require(len(seen) == size, f"|W({p},{q},{n})| = {len(seen)} != {size}")

    w_free = Cox(None, None, None)
    for m in range(-10, 11):
        _require(w_free.power_of_b(b_word(m) + "SS") == m, f"B^{m} power_of_b failed")
    _require(w_free.power_of_b("SR") is None and not w_free.in_k("S"), "non-K check failed")


# ---------------------------------------------------------------------------
# Short-source word list and per-pattern verification worker
# ---------------------------------------------------------------------------

_LABELS = catalogue.short_labels()
_STARS = catalogue.star_catalogue()
_SHORT_WORDS = [fred(b_word(i % 15 - 7) + gword(*_LABELS[i // 15])) for i in range(2205)]
_LABEL_WORDS = [gword(*lab) for lab in _LABELS]


def _check_one_pattern(task: tuple[int | None, int | None, int | None, tuple[str, ...]]) -> dict[str, Any]:
    p, q, n, ext_words = task
    w_grp = Cox(p, q, n)
    om = {0: n, 1: p, 2: q}

    kn = tuple(sorted((i, m) for i in range(2205) if (m := w_grp.power_of_b(_SHORT_WORDS[i])) is not None))
    own = tuple(
        sorted(
            (g, i, m)
            for g in range(3)
            for i in range(2205)
            if (m := w_grp.power_of_b(fred(GEN[g] + _SHORT_WORDS[i]))) is not None
        )
    )
    _require(all(w_grp.eq(_SHORT_WORDS[i], b_word(m)) for i, m in kn), f"K identity failed on {(p, q, n)}")
    _require(all(w_grp.eq(_SHORT_WORDS[i], GEN[g] + b_word(m)) for g, i, m in own), f"own identity failed on {(p, q, n)}")

    knl = {i // 15 for i, _ in kn}
    exact: dict[tuple[int, int, int], set[tuple[int, int]]] = {}
    for idx, lab in enumerate(_LABELS):
        if idx in knl:
            continue
        ex = set(w_grp.star_scan(_LABEL_WORDS[idx]))
        asg = set(_STARS[lab])
        _require(asg <= ex, f"assigned star not exact for {lab} on {(p, q, n)}")
        _require(all(abs(off) <= 1 for _, off in ex), f"exact star offset > 1 for {lab} on {(p, q, n)}")
        exact[lab] = ex

    for lab, ex in exact.items():
        m_ord = om[lab[0]]
        if m_ord is not None:
            names = [x for x in _LABELS if x[0] == lab[0] and x[2] == lab[2] and (x[1] - lab[1]) % m_ord == 0]
        else:
            names = [lab]
        union_st = set().union(*(_STARS[x] for x in names))
        _require(union_st == ex, f"catalogue star union mismatch for {lab} on {(p, q, n)}")

    ntail = 0
    for nu in range(3):
        m_ord = om[nu]
        if m_ord is not None and m_ord >= 26:
            for kk in range(13, m_ord // 2 + 1):
                for sg in (1, -1):
                    for e_val in (0, 1):
                        _require(
                            set(w_grp.star_scan(gword(nu, sg * kk, e_val))) == {(nu, 0)},
                            f"tail star mismatch nu={nu} k={sg * kk} e={e_val} on {(p, q, n)}",
                        )
                        ntail += 1

    keys: dict[str, list[int]] = {}
    for i in range(2205):
        if i // 15 not in knl:
            keys.setdefault(w_grp.coset_key(_SHORT_WORDS[i]), []).append(i)

    nk: dict[str, list[tuple[str, int]]] = {}
    for w in ext_words:
        good = (
            w_grp.nf(w + w) == ""
            and len(w_grp.parabolics(w)) == 0
            and w == w[::-1]
            and len(w) % 2 == 1
            and w_grp.nf(w) == w
            and not w_grp.star_scan(w)
        )
        _require(good, f"invalid extended reflection {w} on {(p, q, n)}")
        for j in range(-7, 8):
            nk.setdefault(w_grp.coset_key(fred(b_word(j) + w)), []).append((w, j))
    _require(
        len(nk) == 15 * len(ext_words) and not any(kk in keys for kk in nk),
        f"extended reflection coset collision on {(p, q, n)}",
    )
    _require(w_grp.gen_viol == 0, f"generic braid-length violation ({w_grp.gen_viol}) on {(p, q, n)}")

    return {
        "pat": (p, q, n),
        "kn": kn,
        "own": own,
        "ntail": ntail,
        "n_cosets": len(keys),
        "max_alias": max(len(v) for v in keys.values()),
    }


def _collect_family_ext_words(certs_dir: Path, p_val: int) -> tuple[str, ...]:
    fam = FAMILY_FOR_P[p_val]
    con = sqlite3.connect(f"file:{certs_dir / f'{fam}.sqlite'}?mode=ro", uri=True)
    words: set[str] = set()
    for (bs_str,) in con.execute("SELECT box_spec FROM cusp_box_v1"):
        for w in (json.loads(bs_str).get("ext_words") or []):
            words.add(str(w))
    con.close()
    return tuple(sorted(words, key=lambda w: (len(w), w)))


def verify_domain(p_val: int, certs_dir: Path, jobs: int = 4) -> dict[str, Any]:
    """Verify Tits normal forms, exact stars, and extended reflections for all patterns of domain p."""
    t0 = time.monotonic()
    q0 = QMIN[p_val]
    orders: list[int | None] = list(range(q0, 30)) + [None]
    pats = [(p_val, q, n) for iq, q in enumerate(orders) for n in orders[iq:]]
    ext_words = _collect_family_ext_words(certs_dir, p_val)

    w_free = Cox(None, None, None)
    free_own = sorted((g, i) for g in range(3) for i in range(2205) if w_free.same_coset(_SHORT_WORDS[i], GEN[g]))
    _require(len(free_own) == 10, f"expected 10 free-product own-coset sources, got {len(free_own)}")

    tasks = [(p, q, n, ext_words) for (p, q, n) in pats]
    if jobs > 1 and len(tasks) > 4:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(jobs, len(tasks))) as pool:
            results = list(pool.map(_check_one_pattern, tasks, chunksize=4))
    else:
        results = [_check_one_pattern(t) for t in tasks]

    kn_all = {r["kn"] for r in results}
    own_all = {r["own"] for r in results}
    _require(len(kn_all) == 1, f"inconsistent K-coset list across patterns of p={p_val}")
    _require(len(own_all) == 1, f"inconsistent own-coset list across patterns of p={p_val}")

    kn0 = next(iter(kn_all))
    own0 = next(iter(own_all))
    expected_kn_len = 30 if p_val <= 12 else 0
    expected_kn_labs = {(1, p_val, 0), (1, -p_val, 0)} if p_val <= 12 else set()
    _require(
        len(kn0) == expected_kn_len
        and {_LABELS[i // 15] for i, _ in kn0} == expected_kn_labs
        and all(m == i % 15 - 7 for i, m in kn0),
        f"unexpected K-coset census at p={p_val}",
    )
    _require(
        {(g, i) for g, i, _ in own0} >= set(free_own)
        and all(_LABELS[i // 15][0] == 1 for g, i, _ in own0 if (g, i) not in free_own),
        f"unexpected own-coset names at p={p_val}",
    )

    dt = round(time.monotonic() - t0, 2)
    return {
        "p": p_val,
        "patterns": len(pats),
        "ext_words": len(ext_words),
        "k_names": len(kn0),
        "own_names": len(own0),
        "tail_elements_checked": sum(r["ntail"] for r in results),
        "coset_count_range": [min(r["n_cosets"] for r in results), max(r["n_cosets"] for r in results)],
        "seconds": dt,
    }


# ---------------------------------------------------------------------------
# Box-level exact Coxeter verification of all excused / alias metadata
# ---------------------------------------------------------------------------

def _exact_angle_enclosures() -> dict[int, tuple[Q, Q]]:
    """Exact 256-bit outward enclosures for 4*cos^2(pi/m), m in 10..29."""
    scale = 1 << 256

    def atan_inv(k: int, terms: int) -> tuple[Q, Q]:
        lo = hi = 0
        k2 = k * k
        pk = k
        for j in range(terms):
            denom = (2 * j + 1) * pk
            ql = scale // denom
            qh = -((-scale) // denom)
            if j % 2 == 0:
                lo += ql
                hi += qh
            else:
                lo -= qh
                hi -= ql
            pk *= k2
        rem = -((-scale) // ((2 * terms + 1) * pk))
        return Q(lo, scale), Q(hi + rem, scale)

    a5_l, a5_h = atan_inv(5, 60)
    a239_l, a239_h = atan_inv(239, 24)
    pi_l = 16 * a5_l - 4 * a239_h
    pi_h = 16 * a5_h - 4 * a239_l

    def d_floor(q: Q) -> Q:
        return Q(q.numerator * scale // q.denominator, scale)

    def d_ceil(q: Q) -> Q:
        return Q(-((-q.numerator * scale) // q.denominator), scale)

    def sin_enc(x_l: Q, x_h: Q) -> tuple[Q, Q]:
        def eval_s(x: Q) -> tuple[Q, Q]:
            xv = x.numerator * (scale // x.denominator)
            x2_l = (xv * xv) >> 256
            x2_h = x2_l + 1
            sl = sh = 0
            tl = th = xv
            fac = 1
            for j in range(20):
                ql = tl // fac
                qh = -((-th) // fac)
                if j % 2 == 0:
                    sl += ql
                    sh += qh
                else:
                    sl -= qh
                    sh -= ql
                tl = (tl * x2_l) >> 256
                th = -((-th * x2_h) >> 256)
                fac *= (2 * j + 2) * (2 * j + 3)
            rem = -((-th) // fac)
            return Q(sl, scale), Q(sh + rem, scale)

        return eval_s(x_l)[0], eval_s(x_h)[1]

    out: dict[int, tuple[Q, Q]] = {}
    for m in range(10, 30):
        sl, sh = sin_enc(d_floor(pi_l / m), d_ceil(pi_h / m))
        out[m] = (d_floor(4 - 4 * sh * sh), d_ceil(4 - 4 * sl * sl))
    return out


def verify_all_box_witnesses(certs_dir: Path) -> dict[str, Any]:
    """Verify every skipped/excused Coxeter witness across all 1,470 shipped cusp boxes."""
    t0 = time.monotonic()
    enc = _exact_angle_enclosures()
    tail30_lo = Q(791, 200)
    dctx = zstd.ZstdDecompressor()
    cox_cache: dict[tuple[int | None, int | None, int | None], Cox] = {}

    def get_cox(pat: tuple[int | None, int | None, int | None]) -> Cox:
        w = cox_cache.get(pat)
        if w is None:
            w = Cox(*pat)
            cox_cache[pat] = w
        return w

    boxes_checked = 0
    own_ex_checked = 0
    k_names_checked = 0
    exc_k_checked = 0
    exc_own_checked = 0

    for fam in ALL_FAMILIES:
        con = sqlite3.connect(f"file:{certs_dir / f'{fam}.sqlite'}?mode=ro", uri=True)
        for cid, bs_str, blob in con.execute("SELECT case_id, box_spec, pos_certs FROM cusp_box_v1 ORDER BY case_id"):
            spec = json.loads(bs_str)
            raw_box = spec["box"]
            ords: list[int | None] = []
            for ax in range(3):
                e = raw_box[ax]
                lo, hi = Q(e[0]), Q(e[1])
                if len(e) == 3 and e[2] == "const":
                    ms = [m for m, (ml, mh) in enc.items() if lo <= ml and mh <= hi]
                    _require(len(ms) == 1, f"order match failed in {fam}/{cid} ax={ax}")
                    ords.append(ms[0])
                else:
                    _require(len(e) == 2 and tail30_lo <= lo < hi <= Q(4), f"generic range failed in {fam}/{cid}")
                    ords.append(None)
            pat = (ords[0], ords[1], ords[2])
            ps = spec["path_spec"]
            own_ex = ps.get("own_aliases_exact", [])
            kn_ex = ps.get("k_names", [])

            raw = dctx.decompress(blob)
            _require(len(raw) >= 20 and raw[:4] == b"CBV1", f"CBV1 magic in {fam}/{cid}")
            hl = struct.unpack_from("<I", raw, 4)[0]
            hdr = json.loads(raw[20:20 + hl].decode("utf-8"))
            ts = hdr["tail_short"]
            exc_k = ts.get("excused_k_names", [])
            exc_own = ts.get("excused_exact_own_star", [])

            if own_ex or kn_ex or exc_k or exc_own:
                w_grp = get_cox(pat)
                for s_gen, i_src, m_exp in own_ex:
                    _require(
                        w_grp.eq(_SHORT_WORDS[int(i_src)], GEN[int(s_gen)] + b_word(int(m_exp))),
                        f"own_aliases_exact failed in {fam}/{cid}: {(s_gen, i_src, m_exp)}",
                    )
                    own_ex_checked += 1
                for _s_gen, i_src, m_exp in kn_ex:
                    _require(
                        w_grp.eq(_SHORT_WORDS[int(i_src)], b_word(int(m_exp))),
                        f"k_names failed in {fam}/{cid}: {(i_src, m_exp)}",
                    )
                    k_names_checked += 1
                for entry in exc_k:
                    i_src = int(entry["short"])
                    m_exp = int(entry["m"])
                    _require(
                        w_grp.eq(_SHORT_WORDS[i_src], b_word(m_exp)),
                        f"excused_k_names failed in {fam}/{cid}: {entry}",
                    )
                    exc_k_checked += 1
                for entry in exc_own:
                    nu = int(entry["nu"])
                    i_src = int(entry["short"])
                    t_src = int(entry["tail"])
                    m_exp = int(entry["m"])
                    d_word = str(entry["d"])
                    _require(
                        (t_src // 15) // 2 == nu and bool(d_word) and set(d_word) <= DIHEDRAL_SETS[nu],
                        f"excused_exact_own_star dihedral check failed in {fam}/{cid}: {entry}",
                    )
                    _require(
                        w_grp.eq(_SHORT_WORDS[i_src], d_word + b_word(-m_exp)),
                        f"excused_exact_own_star identity failed in {fam}/{cid}: {entry}",
                    )
                    exc_own_checked += 1
            boxes_checked += 1
        con.close()

    _require(boxes_checked == 1470, f"expected 1470 boxes, checked {boxes_checked}")
    for pat, w_grp in cox_cache.items():
        _require(w_grp.gen_viol == 0, f"gen_viol > 0 for cached pattern {pat}")

    dt = round(time.monotonic() - t0, 2)
    return {
        "boxes_checked": boxes_checked,
        "own_aliases_exact": own_ex_checked,
        "k_names": k_names_checked,
        "excused_k_names": exc_k_checked,
        "excused_exact_own_star": exc_own_checked,
        "seconds": dt,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--certs-dir", type=Path, default=DEFAULT_CERTS_DIR)
    ap.add_argument("--domain", type=int, choices=sorted(QMIN), action="append")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    certs_dir = args.certs_dir.resolve()
    _selftest_cox()

    if args.all:
        domains = list(sorted(QMIN))
    elif args.smoke:
        domains = [10, 14]
    elif args.domain:
        domains = args.domain
    else:
        domains = [10, 11, 12, 13]

    # Always verify the free-product base pattern W(inf, inf, inf)
    free_res = _check_one_pattern((None, None, None, ()))
    _require(len(free_res["kn"]) == 0 and len(free_res["own"]) == 10, "free-product census failed")

    dom_reports = []
    for p_val in domains:
        rep = verify_domain(p_val, certs_dir, jobs=args.jobs)
        dom_reports.append(rep)
        print(
            f"[tits_stars] PASS D_{p_val}: {rep['patterns']} patterns, {rep['ext_words']} ext_words, "
            f"k_names={rep['k_names']}, own={rep['own_names']}, tails={rep['tail_elements_checked']} "
            f"in {rep['seconds']:.1f}s",
            flush=True,
        )

    box_rep = verify_all_box_witnesses(certs_dir)
    print(
        f"[tits_stars] PASS all {box_rep['boxes_checked']} box witnesses "
        f"(own_exact={box_rep['own_aliases_exact']}, k_names={box_rep['k_names']}, "
        f"exc_k={box_rep['excused_k_names']}, exc_own={box_rep['excused_exact_own_star']}) "
        f"in {box_rep['seconds']:.1f}s",
        flush=True,
    )

    dt = round(time.monotonic() - t0, 2)
    report = {
        "status": "TITS_STARS_VERIFIED",
        "free_product_cosets": free_res["n_cosets"],
        "domains": dom_reports,
        "box_witnesses": box_rep,
        "wall_seconds": dt,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
