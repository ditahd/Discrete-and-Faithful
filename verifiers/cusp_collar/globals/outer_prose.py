#!/usr/bin/env python3
"""Exact verification of the supplementary outer-region prose premises on D_14, D_15, D_16, D_18.

For each symmetric outer-region domain

    D_p :  p <= q <= n,   a, b, c in [LO, 4),   Y >= Y_low(a, b, c),   Y <= Y_F,   L^2 <= 4 a b c,

every mathematical premise used alongside the 39 Pillar 1 scalar Bernstein obligations is verified
from first principles in exact rational arithmetic, exact SymPy polynomial identities, exact
multivariate Bernstein certificates, and 256-bit certified ball arithmetic (python-flint `arb`):
  1. Order bounds: Dalzell's proof pi < 22/7, 5th-order Taylor upper bound P(x) >= sin(x), exact
     rational proof 4*sin^2(pi/m) < 4 - LO for all m >= p, and independent 256-bit arb check
     4*sin^2(pi/p) < 4 - LO < 4*sin^2(pi/(p-1)).
  2. Range of Y_low on the closed unordered cube [LO, 4]^3 and the ordered simplex (min > 0).
  3. Center-form positivity (Delta > 0 on the unordered cube; det H_23 = a(4-a) > 0).
  4. Short-chain and mixed-table sign bounds (lambda_G, lambda_P, 2 - lambda > 0).
  5. Cross-template signs (4b - L > 0 and 4c - L > 0 on the unordered cube; >= Y_0 when ordered).
  6. Physical interval (Y_- < Y_low < Y_F everywhere on [LO, 4]^3).
  7. Loxodromy of B = S*R*C via Goldman's discriminant g(a, b, c, Y): derived directly from the
     3x3 matrices S, R, C, H (det B = 1, B^* H B = H); exact Bernstein positivity of the t^0, t^1,
     t^2 coefficients of g(a, b, c, Y_low + t) on the full unordered cube [LO, 4]^3.
  8. Ideal-corner cyclic multiplier consistency (6*Y_0 - 5 > 0).
  9. Chain-coordinate affine maps, trig recurrences, h_d(z) > 0, and 256-bit arb verification
     for all orders m = p..400.
  10. Interpolation charts (radii 2 and 3), conic identity, denominator positivity, trig cotangent
      identities, and 256-bit arb verification for all orders m = p..400.
  11. Residue covers (p..2000), index bookkeeping (p..40), and template-graph maximal cliques.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from fractions import Fraction as Fr
from itertools import product
from math import comb
from pathlib import Path
from typing import Any

import sympy as sp
from flint import arb, ctx

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import domains as DOM

ctx.prec = 256


def _require(ok: bool, msg: str = "outer prose check failed") -> None:
    if not ok:
        raise RuntimeError(msg)


def _rat(x: Any) -> sp.Rational:
    if isinstance(x, Fr):
        return sp.Rational(x.numerator, x.denominator)
    return sp.Rational(x)


def _poly_to_dict(expr: sp.Expr, gens: tuple[sp.Symbol, ...]) -> dict[tuple[int, ...], Fr]:
    poly = sp.Poly(sp.expand(expr), *gens)
    return {
        m: Fr(int(c.p), int(c.q))
        for m, c in zip(poly.monoms(), [sp.Rational(cf) for cf in poly.coeffs()])
    }


def _to_unit(
    pd: dict[tuple[int, ...], Fr],
    box: tuple[tuple[Fr, Fr], ...],
) -> dict[tuple[int, ...], Fr]:
    cur = pd
    for ax, (lo, hi) in enumerate(box):
        lo_f, hi_f = Fr(lo), Fr(hi)
        span = hi_f - lo_f
        out: dict[tuple[int, ...], Fr] = {}
        for m, cf in cur.items():
            e = m[ax]
            for k in range(e + 1):
                f = comb(e, k) * (lo_f ** (e - k)) * (span ** k)
                if f == 0:
                    continue
                mm = list(m)
                mm[ax] = k
                key = tuple(mm)
                out[key] = out.get(key, Fr(0)) + cf * f
        cur = out
    return cur


def _bernstein(pd: dict[tuple[int, ...], Fr], nv: int) -> list[Fr]:
    deg = [max((m[i] for m in pd), default=0) for i in range(nv)]
    cur = dict(pd)
    for ax in range(nv):
        n = deg[ax]
        out: dict[tuple[int, ...], Fr] = {}
        for m, cf in cur.items():
            e = m[ax]
            for j in range(e, n + 1):
                mm = list(m)
                mm[ax] = j
                key = tuple(mm)
                out[key] = out.get(key, Fr(0)) + cf * Fr(comb(j, e), comb(n, e))
        cur = out
    return [cur.get(idx, Fr(0)) for idx in product(*[range(d + 1) for d in deg])]


def _bern_min(
    expr: sp.Expr,
    gens: tuple[sp.Symbol, ...],
    box: list[tuple[Any, Any]],
    strict: bool = True,
    maxdepth: int = 12,
) -> tuple[Fr, int]:
    pd0 = _poly_to_dict(expr, gens)
    nv = len(gens)
    stack: list[tuple[tuple[tuple[Fr, Fr], ...], int]] = [
        (tuple((Fr(lo), Fr(hi)) for lo, hi in box), 0)
    ]
    best: Fr | None = None
    leaves = 0
    while stack:
        bx, dep = stack.pop()
        co = _bernstein(_to_unit(pd0, bx), nv)
        mn = min(co)
        if (mn > 0) if strict else (mn >= 0):
            best = mn if best is None else min(best, mn)
            leaves += 1
            continue
        _require(dep < maxdepth, f"Bernstein sign not certified on {bx} (min coeff {mn})")
        ax = max(range(nv), key=lambda i: bx[i][1] - bx[i][0])
        lo, hi = bx[ax]
        mid = (lo + hi) / 2
        for seg in ((lo, mid), (mid, hi)):
            nb = list(bx)
            nb[ax] = seg
            stack.append((tuple(nb), dep + 1))
    _require(best is not None, "empty Bernstein cover")
    return best, leaves


def _min_multiaffine(
    expr: sp.Expr,
    gens: tuple[sp.Symbol, ...],
    box: list[tuple[Any, Any]],
) -> sp.Rational:
    expanded = sp.expand(expr)
    _require(all(sp.degree(expanded, g) <= 1 for g in gens), "expression is not multiaffine")
    vals = [
        sp.Rational(expanded.subs(dict(zip(gens, [_rat(x) for x in vt]))))
        for vt in product(*box)
    ]
    return min(vals)


def _max_multiaffine(
    expr: sp.Expr,
    gens: tuple[sp.Symbol, ...],
    box: list[tuple[Any, Any]],
) -> sp.Rational:
    return -_min_multiaffine(-expr, gens, box)


def _build_goldman_discriminant() -> tuple[sp.Expr, tuple[sp.Symbol, ...]]:
    """Derive the Goldman discriminant g(a, b, c, Y) of B = S*R*C directly from the 3x3 matrices."""
    a, b, c, Y = sp.symbols("a b c Y", real=True)
    L = c + a * b - 4 - Y
    s_, sb_ = sp.symbols("s sb")
    D_ = a * c
    S_ = sp.Matrix([[1, -1, sb_ / D_], [0, -1, 0], [0, 0, -1]])
    R_ = sp.Matrix([[-1, 0, 0], [-c, 1, -1], [0, 0, -1]])
    C_ = sp.Matrix([[-1, 0, 0], [0, -1, 0], [s_, -a, 1]])
    H_ = sp.Matrix([[2 * D_, -D_, sb_], [-D_, 2 * a, -a], [s_, -a, 2]])
    Bm = S_ * R_ * C_
    _require(sp.simplify(Bm.det() - 1) == 0, "det(SRC) != 1")

    def conj(e: sp.Expr) -> sp.Expr:
        return e.subs({s_: sb_, sb_: s_}, simultaneous=True)

    def red_rel(e: sp.Expr) -> sp.Expr:
        num, _den = sp.fraction(sp.together(e))
        poly = sp.Poly(sp.expand(num), s_, sb_)
        out = sp.Integer(0)
        for (i, j), cf in zip(poly.monoms(), poly.coeffs()):
            k = min(i, j)
            out += cf * (a * b * c) ** k * (s_ ** (i - k)) * (sb_ ** (j - k))
        return sp.expand(out)

    resid = (Bm.T.applyfunc(conj) * H_ * Bm - H_).applyfunc(sp.together)
    _require(all(red_rel(e) == 0 for e in resid), "B^* H B != H modulo s*sb = abc")

    from sympy.polys.polyfuncs import symmetrize

    def reduce_sym(e: sp.Expr) -> sp.Expr:
        sym, remd, defs = symmetrize(sp.expand(e), [s_, sb_], formal=True)
        _require(remd == 0, "Goldman trace expression not symmetric in (s, sb)")
        return sp.expand(sym.subs({defs[0][0]: L, defs[1][0]: a * b * c}))

    tau = sp.together(Bm.trace())
    taub = conj(tau)
    n2 = tau * taub
    f_gold = sp.together(n2 ** 2 - 4 * (tau ** 3 + taub ** 3) + 18 * n2 - 27)
    num, den = sp.fraction(f_gold)
    g_y = sp.cancel(reduce_sym(num) / sp.expand(den))
    _require(sp.fraction(sp.together(g_y))[1] == 1, "Goldman discriminant not polynomial")
    g_y = sp.expand(g_y)
    _require(sp.degree(g_y, Y) == 3 and sp.Poly(g_y, Y).LC() == 4, "Goldman discriminant cubic check")

    hh = a + b + c - 3
    nu_ = a * b * c - hh * L + hh ** 2
    closed_form = nu_ ** 2 + 12 * nu_ * (L - 2 * hh) - 4 * (L - 2 * hh) ** 3 + 18 * nu_ - 27
    _require(sp.expand(g_y - closed_form) == 0, "Goldman closed-form identity failed")
    _require(sp.factor(g_y.subs({a: 4, b: 4, c: 4})) == Y ** 2 * (4 * Y - 3), "ideal Goldman factor failed")
    return g_y, (a, b, c, Y)


_GOLDMAN_CACHE: tuple[sp.Expr, tuple[sp.Symbol, ...]] | None = None


def _get_goldman() -> tuple[sp.Expr, tuple[sp.Symbol, ...]]:
    global _GOLDMAN_CACHE
    if _GOLDMAN_CACHE is None:
        _GOLDMAN_CACHE = _build_goldman_discriminant()
    return _GOLDMAN_CACHE


def _chain_check(m: int, lo_f: Fr) -> bool:
    thm = arb.pi() / m
    d_v = 4 * thm.cos() ** 2
    zs = [(thm * r_).sin() / (2 * thm.cos() * (thm * (r_ + 1)).sin()) for r_ in range(m - 1)]
    good = all(bool(zs[i] < zs[i + 1]) for i in range(m - 2))
    good &= (
        (zs[1] - 1 / d_v).contains(0)
        and (zs[2] - 1 / (d_v - 1)).contains(0)
        and (zs[m - 3] - (1 - 1 / d_v)).contains(0)
        and (zs[m - 2] - 1).contains(0)
    )
    good &= all(bool(1 / (d_v - 1) < zs[i]) and bool(zs[i] < 1 - 1 / d_v) for i in range(3, m - 3))
    good &= all((1 / (d_v * zs[i]) - zs[m - 1 - i]).contains(0) for i in range(1, m - 1))
    good &= bool(d_v > arb(lo_f.numerator) / lo_f.denominator) and bool(d_v < 4)
    for i in range(2, m - 2):
        good &= (
            bool(zs[i] < arb(1) / 2)
            or bool(zs[i] > arb(1) / 2)
            or (m % 2 == 0 and i == (m - 2) // 2)
        )
    return good


def _interp_check(p: int) -> bool:
    ph = arb.pi() / p
    aa = 4 * ph.cos() ** 2
    good = True
    for j in range(2, p // 2 + 1):
        zj = ph.tan() * (ph * j).cos() / (ph * j).sin()
        if j == 2:
            good &= (zj - (aa - 2) / aa).contains(0)
        else:
            good &= bool(zj < (aa - 2) / aa) and bool(zj > -arb(1) / (10 ** 30))
        if j == 3:
            good &= (zj - (aa - 3) / (aa - 1)).contains(0)
        if j > 3:
            good &= bool(zj < (aa - 3) / (aa - 1))
        v_v = (ph * j).sin() ** 2 / ph.sin() ** 2
        u_v = (ph * 2 * j).sin() / (ph * 2).sin()
        zeta = zj * aa / (aa - 2)
        d2 = aa * (4 - aa) + (aa - 2) ** 2 * zeta ** 2
        good &= ((v_v + u_v) / 2 - 2 * (aa + (aa - 2) * zeta) / d2).contains(0)
        good &= ((v_v - u_v) / 2 - 2 * (aa - (aa - 2) * zeta) / d2).contains(0)
    return good


def _template_check(p: int, q: int, n: int) -> bool:
    labels = (
        [("G", j, r_) for j in range(p) for r_ in range(n - 1)]
        + [("P", j, l_) for j in range(p) for l_ in range(1, q - 2)]
    )
    temps = []
    for j in range(p):
        temps.append(frozenset(("G", j, r_) for r_ in range(n - 1)))
        temps.append(
            frozenset(
                [("G", j, 0), ("G", (j - 1) % p, n - 2)]
                + [("P", j, l_) for l_ in range(1, q - 2)]
            )
        )
    memb = {x: [i for i, t_s in enumerate(temps) if x in t_s] for x in labels}
    good = all(len(temps[i] & temps[k_]) <= 1 for i in range(len(temps)) for k_ in range(i))
    adj = {x: set().union(*[temps[i] for i in memb[x]]) - {x} for x in labels}
    for x in labels:
        for y in adj[x]:
            if y <= x:
                continue
            common = adj[x] & adj[y]
            shared = set(memb[x]) & set(memb[y])
            good &= len(shared) == 1 and common == temps[next(iter(shared))] - {x, y}
    return good


def verify_domain_prose(p0: int) -> dict[str, Any]:
    """Verify all supplementary outer-region premises on symmetric domain D_{p0}."""
    _require(p0 in DOM.SYMMETRIC_DOMAINS, f"unsupported outer domain D_{p0}")
    t0 = time.monotonic()
    spec = DOM.SYMMETRIC_DOMAINS[p0]
    lo_f: Fr = spec["alo"]
    ew_f: Fr = Fr(4) - lo_f
    y0_f, ka_f, kb_f, kc_f = spec["ylow"]

    g_y, (a, b, c, Y) = _get_goldman()
    u, v, w, t = sp.symbols("u v w t", real=True)
    lo_s = _rat(lo_f)
    y0_s, ka_s, kb_s, kc_s = _rat(y0_f), _rat(ka_f), _rat(kb_f), _rat(kc_f)
    y_low = y0_s - ka_s * (4 - a) - kb_s * (4 - b) + kc_s * (4 - c)
    to_u = {a: 4 - u, b: 4 - v, c: 4 - w}
    cube = [(Fr(0), ew_f)] * 3
    L = c + a * b - 4 - Y
    delta = 2 * a + 2 * b + c - a * b - 4 + Y

    checks = 0

    # 1. Order bounds (Dalzell pi < 22/7, 5th-order Taylor sin <= P, exact rational + arb)
    xs = sp.symbols("xs", real=True)
    quo_, rem_ = sp.div(sp.Poly(sp.expand(xs ** 4 * (1 - xs) ** 4), xs), sp.Poly(1 + xs ** 2, xs))
    _require(
        rem_.as_expr() == -4
        and sp.integrate(quo_.as_expr(), (xs, 0, 1)) == sp.Rational(22, 7)
        and bool(arb.pi() < arb(22) / 7)
        and Fr(22, 7) ** 2 < 10,
        f"D_{p0}: Dalzell pi < 22/7 failed",
    )
    p_sin = xs - xs ** 3 / 6 + xs ** 5 / 120
    dif = p_sin - sp.sin(xs)
    _require(
        sp.simplify(sp.diff(dif, xs, 5) - (1 - sp.cos(xs))) == 0
        and all(sp.diff(dif, xs, k_).subs(xs, 0) == 0 for k_ in range(5))
        and sp.expand(sp.diff(p_sin, xs) - (sp.Rational(1, 2) + (1 - xs ** 2) / 2 + xs ** 4 / 24)) == 0,
        f"D_{p0}: 5th-order Taylor sin upper bound failed",
    )
    m_crude = p0
    while Fr(40, m_crude * m_crude) >= ew_f:
        xm = Fr(22, 7) / m_crude
        pm = xm - xm ** 3 / 6 + xm ** 5 / 120
        _require(0 < xm <= 1 and 4 * pm * pm < ew_f, f"D_{p0}: exact sin bound failed at m={m_crude}")
        m_crude += 1
    _require(Fr(40, m_crude * m_crude) < ew_f, f"D_{p0}: crude tail failed at m={m_crude}")

    def four_sin2(m: int) -> Any:
        return 4 * (arb.pi() / m).sin() ** 2

    ew_arb = arb(ew_f.numerator) / ew_f.denominator
    _require(
        bool(four_sin2(p0) < ew_arb) and bool(four_sin2(p0 - 1) > ew_arb),
        f"D_{p0}: arb angle threshold check failed",
    )
    checks += 4

    # 2. Range of Y_low on unordered cube and ordered simplex
    yl_u = sp.expand(y_low.subs(to_u))
    ymin = _min_multiaffine(yl_u, (u, v, w), cube)
    ymax = _max_multiaffine(yl_u, (u, v, w), cube)
    _require(ymin > 0, f"D_{p0}: Y_low min <= 0 ({ymin})")
    ord_verts = [(Fr(0), Fr(0), Fr(0)), (ew_f, Fr(0), Fr(0)), (ew_f, ew_f, Fr(0)), (ew_f, ew_f, ew_f)]
    ord_vals = [sp.Rational(yl_u.subs({u: _rat(x), v: _rat(y_), w: _rat(z_)})) for x, y_, z_ in ord_verts]
    _require(min(ord_vals) == ymin and max(ord_vals) == y0_s, f"D_{p0}: ordered Y_low bounds mismatch")
    checks += 2

    # 3. Center-form positivity: Delta > 0 and det H_{23} > 0
    _require(sp.expand(delta.subs(to_u) - (Y + 2 * u + 2 * v - w - u * v)) == 0, "Delta u,v,w identity")
    rem_delta = sp.expand((delta - (Y - y_low)).subs(to_u) - y0_s)
    _require(_min_multiaffine(rem_delta, (u, v, w), cube) >= 0, f"D_{p0}: Delta < Y_0 on unordered cube")
    _require(lo_f * (4 - lo_f) > 0, f"D_{p0}: det H_23 nonpositive")
    checks += 3

    # 4. Short-chain and mixed-table sign bounds
    lam_g = c + 1 - b
    lam_p = b + 1 - c
    for lam in (lam_g, lam_p):
        l_lo = _min_multiaffine(lam.subs(to_u), (u, v, w), cube)
        l_hi = _max_multiaffine(lam.subs(to_u), (u, v, w), cube)
        _require(l_lo > 0 and 2 - l_hi > 0, f"D_{p0}: lambda sign failed")
    _require(lo_s + 1 - 4 > 0, f"D_{p0}: LO + 1 - 4 <= 0")
    tab_short = [(1, None, 1), (sp.Rational(1, 2), 0, sp.Rational(3, 4))]
    tab_mixed = [(1, 4, sp.Rational(3, 2)), (2, 3, 2), (1, 1, 2), (2, 0, 2)]
    _require(
        all(al > 0 and la >= 0 and de > 0 for al, la, de in tab_mixed)
        and all(1 + al - la >= 0 for al, la, de in tab_short if la is not None),
        "short/mixed table signs",
    )
    checks += 4

    # 5. Cross-template signs: 4b - L > 0 and 4c - L > 0
    _require(sp.expand(4 * b - L - ((4 - a) * b + (4 - c) + Y)) == 0, "4b - L identity")
    _require(sp.expand(4 * c - L - (3 * c - a * b + 4 + Y)) == 0, "4c - L identity")
    e4b = sp.expand((4 * b - L - (Y - y_low)).subs(to_u))
    e4c = sp.expand((4 * c - L - (Y - y_low)).subs(to_u))
    _require(_min_multiaffine(e4b, (u, v, w), cube) > 0, f"D_{p0}: 4b - L not > 0 on unordered cube")
    _require(_min_multiaffine(e4c, (u, v, w), cube) > 0, f"D_{p0}: 4c - L not > 0 on unordered cube")
    sg, ta = sp.symbols("sg ta")
    for nm, ex in (("4b-L", e4b), ("4c-L", e4c)):
        q_ord = sp.expand((ex - y0_s).subs({v: u * sg, w: u * sg * ta}))
        mn_b, _ = _bern_min(q_ord, (u, sg, ta), [(Fr(0), ew_f), (Fr(0), Fr(1)), (Fr(0), Fr(1))], strict=False)
        _require(mn_b >= 0, f"D_{p0}: ordered {nm} < Y_0")
    checks += 6

    # 6. Physical interval: Y_- < Y_low < Y_F
    scale_r = 10000
    r_num = math.isqrt((lo_f.numerator * scale_r * scale_r) // lo_f.denominator)
    r_f = Fr(r_num, scale_r)
    if r_f * r_f == lo_f:
        r_f = Fr(r_num - 1, scale_r)
    ymin_f = Fr(int(ymin.p), int(ymin.q))
    ymax_f = Fr(int(ymax.p), int(ymax.q))
    _require(
        r_f * r_f < lo_f
        and lo_f - 2 > 0
        and (4 - r_f) ** 2 < 4 + ymin_f
        and (lo_f + r_f) ** 2 > 4 + ymax_f,
        f"D_{p0}: physical interval Y_- < Y_low < Y_F failed",
    )
    x_, y_ = sp.symbols("x_ y_", positive=True)
    _require(
        sp.expand(
            (y_ ** 2 + x_ ** 2 - 4 - Y) ** 2
            - 4 * x_ ** 2 * y_ ** 2
            - ((x_ - y_) ** 2 - 4 - Y) * ((x_ + y_) ** 2 - 4 - Y)
        ) == 0,
        "physical interval quadratic factorization",
    )
    checks += 2

    # 7. Loxodromy of B = SRC via Goldman discriminant g(a, b, c, Y_low + t) > 0 on unordered cube
    _require(Fr(3, 4) < y0_f, f"D_{p0}: ideal Y_B = 3/4 >= Y_0")
    gt = sp.Poly(sp.expand(g_y.subs(Y, y_low + t).subs(to_u)), t)
    gold_mins = []
    for k_deg in range(3):
        mn_g, _lv = _bern_min(gt.coeff_monomial(t ** k_deg), (u, v, w), cube, strict=True)
        _require(mn_g > 0, f"D_{p0}: Goldman coeff t^{k_deg} not > 0")
        gold_mins.append(str(mn_g))
    _require(gt.coeff_monomial(t ** 3) == 4, f"D_{p0}: Goldman leading coeff != 4")
    checks += 5

    # 8. Ideal-corner cyclic consistency
    _require(6 * y0_f - 5 > 0, f"D_{p0}: 6*Y_0 - 5 <= 0")
    checks += 1

    # 9. Chain coordinates, trig recurrences, h_d(z) > 0, and 256-bit arb check m = p0..400
    k_s, xi_s = sp.symbols("k xi")
    maps = {
        "lo": (2 + (k_s - 3) * xi_s, 2 * (k_s - 1)),
        "hi": (k_s + (k_s - 2) * xi_s, 2 * k_s),
        "nonzero": (1 + (k_s - 1) * xi_s, k_s),
        "internal": (1 + (k_s - 2) * xi_s, k_s),
    }
    ends = {
        "lo": (1 / (k_s - 1), sp.Rational(1, 2)),
        "hi": (sp.Rational(1, 2), 1 - 1 / k_s),
        "nonzero": (1 / k_s, sp.Integer(1)),
        "internal": (1 / k_s, 1 - 1 / k_s),
    }
    for nm, (ne, de) in maps.items():
        z0 = sp.simplify((ne / de).subs(xi_s, 0) - ends[nm][0])
        z1 = sp.simplify((ne / de).subs(xi_s, 1) - ends[nm][1])
        slope = sp.diff(ne, xi_s)
        _require(
            z0 == 0
            and z1 == 0
            and sp.degree(ne, xi_s) == 1
            and sp.degree(slope, k_s) == 1
            and all(sl > 0 for sl in (slope.subs(k_s, lo_s), slope.subs(k_s, 4)))
            and all(dd > 0 for dd in (de.subs(k_s, lo_s), de.subs(k_s, 4))),
            f"D_{p0}: chain map {nm} check failed",
        )
    _require(
        lo_s >= 3
        and all(sp.Rational(1) / kk < 1 / (kk - 1) <= sp.Rational(1, 2) <= 1 - 1 / kk < 1 for kk in (lo_s, sp.Integer(4)))
        and sp.simplify(1 / (k_s * (1 - 1 / k_s)) - 1 / (k_s - 1)) == 0
        and sp.simplify(1 / (k_s * (1 / (k_s - 1))) - (1 - 1 / k_s)) == 0
        and sp.simplify(1 / (k_s * (1 / k_s)) - 1) == 0,
        f"D_{p0}: chain endpoint ordering/inversion failed",
    )
    th, rr = sp.symbols("theta r")
    _require(
        sp.simplify(sp.expand_trig(2 * sp.cos(th) * sp.sin((rr + 1) * th) - sp.sin(rr * th) - sp.sin((rr + 2) * th))) == 0
        and sp.simplify(sp.expand_trig(sp.sin(rr * th) - (sp.sin((rr + 1) * th) * sp.cos(th) - sp.cos((rr + 1) * th) * sp.sin(th)))) == 0,
        "chain trig identities failed",
    )
    hd, z_s = sp.symbols("d z")
    _require(
        sp.expand((1 - hd * z_s + hd * z_s ** 2) - ((1 - hd / 4) + hd * (z_s - sp.Rational(1, 2)) ** 2)) == 0,
        "h_d(z) identity failed",
    )
    _require(all(_chain_check(m, lo_f) for m in range(p0, 401)), f"D_{p0}: arb chain_check failed")
    checks += 8

    # 10. Interpolation charts (radii 2 and 3) + 256-bit arb check m = p0..400
    zt, tt = sp.symbols("zeta tt")
    chart_specs = (
        (2, (a - 2) / a, a * (4 - a) + (a - 2) ** 2 * zt ** 2, 2 * (a + (a - 2) * zt), 2 * (a - (a - 2) * zt), a, (a - 2) ** 2),
        (3, (a - 3) / (a - 1), (4 - a) * (a - 1) ** 2 + a * (a - 3) ** 2 * zt ** 2, 2 * (a - 1) * (a - 1 + (a - 3) * zt), 2 * (a - 1) * (a - 1 - (a - 3) * zt), (a - 1) ** 2, a * (a - 3) ** 2),
    )
    tv = (4 - a) / a
    for rad, zmax, den_, un, vn, cof, sq in chart_specs:
        zz = zmax * zt
        _require(
            sp.simplify((1 + tv) * (1 + zz) / (2 * (tv + zz ** 2)) - un / den_) == 0
            and sp.simplify((1 + tv) * (1 - zz) / (2 * (tv + zz ** 2)) - vn / den_) == 0
            and sp.expand(a * un * vn - (un + vn) * (un + vn - den_)) == 0
            and sp.expand(den_ - (4 - a) * cof - sq * zt ** 2) == 0
            and _bern_min(cof, (a,), [(lo_f, Fr(4))], strict=True)[0] > 0
            and _bern_min(sq, (a,), [(lo_f, Fr(4))], strict=True)[0] > 0,
            f"D_{p0}: interpolation chart {rad} check failed",
        )
    t_sym = sp.symbols("T_")
    _require(
        sp.simplify((1 - t_sym ** 2) / 2 - t_sym * (1 - t_sym ** 2) / (2 * t_sym)) == 0
        and sp.simplify(t_sym * (1 - 3 * t_sym ** 2) / (3 * t_sym - t_sym ** 3) - (1 - 3 * t_sym ** 2) / (3 - t_sym ** 2)) == 0
        and sp.simplify(((1 - 3 * tt) / (3 - tt)).subs(tt, tv) - (a - 3) / (a - 1)) == 0
        and sp.simplify(((1 - tt) / 2).subs(tt, tv) - (a - 2) / a) == 0,
        "interpolation cotangent identities failed",
    )
    _require(all(_interp_check(m) for m in range(p0, 401)), f"D_{p0}: arb interp_check failed")
    checks += 4

    # 11. Residue covers, index bookkeeping, template-graph maximal cliques
    for p_v in range(p0, 2001):
        cent = list(range(-(p_v // 2), p_v // 2 + 1))
        same_cov = {0, 1 % p_v, (-1) % p_v} | {j % p_v for j in cent if abs(j) >= 2}
        far3 = {j for j in cent if abs(j) >= 3}
        mix_cov = {0, 2 % p_v} | {j % p_v for j in far3} | {(1 - j) % p_v for j in ([0, 2] + sorted(far3))}
        reps = list(range(2, (p_v + 1) // 2 + 1))
        rep_ok = all(
            (jc == 2) or (3 <= abs(jc) <= p_v / 2)
            for j in reps
            for jc in (j - p_v if (p_v % 2 == 1 and j == (p_v + 1) // 2) else j,)
        )
        rep_cov = {0, 1} | {j % p_v for j in reps} | {(1 - j) % p_v for j in reps}
        _require(
            same_cov == set(range(p_v))
            and mix_cov == set(range(p_v))
            and rep_ok
            and rep_cov == set(range(p_v))
            and len({j % p_v for j in (-2, -1, 0, 1, 2, 3)}) == 6,
            f"D_{p0}: residue cover check failed at p={p_v}",
        )
    for q_v in range(p0, 41):
        for n_v in range(q_v, 61):
            kn, kq = n_v // 2, q_v // 2
            _require(
                q_v - 3 >= 1
                and n_v - 2 >= 1
                and {min(r_, n_v - 2 - r_) for r_ in range(n_v - 1)} == set(range(kn))
                and {min(l_, q_v - 2 - l_) for l_ in range(1, q_v - 2)} == set(range(1, kq))
                and all(r_ < n_v - 2 for r_ in range(kn))
                and all(1 <= n_v - 1 - r_ <= n_v - 2 for r_ in range(1, n_v - 1))
                and all(1 <= q_v - 1 - l_ <= q_v - 2 for l_ in range(1, q_v - 1))
                and all(2 <= q_v - 1 - l_ <= q_v - 2 for l_ in range(1, q_v - 2)),
                f"D_{p0}: index bookkeeping failed at ({q_v},{n_v})",
            )
    _require(
        all(_template_check(p_v, 6, 7) for p_v in (3, 4, 5, p0)) and _template_check(p0, p0, p0),
        f"D_{p0}: template graph clique check failed",
    )
    checks += 3

    dt = round(time.monotonic() - t0, 2)
    return {
        "domain": p0,
        "status": "OUTER_PROSE_VERIFIED",
        "checks": checks,
        "ylow_min": str(ymin_f),
        "ylow_max": str(ymax_f),
        "goldman_min_coeffs": gold_mins,
        "seconds": dt,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", type=int, choices=sorted(DOM.SYMMETRIC_DOMAINS), action="append")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.all or not args.domain:
        doms = list(sorted(DOM.SYMMETRIC_DOMAINS))
    else:
        doms = args.domain

    results = []
    for p0 in doms:
        rep = verify_domain_prose(p0)
        results.append(rep)
        print(
            f"[outer_prose] PASS D_{p0}: {rep['checks']} checks "
            f"(Y_low in [{rep['ylow_min']}, {rep['ylow_max']}], Goldman > 0) in {rep['seconds']:.1f}s",
            flush=True,
        )

    dt = round(time.monotonic() - t0, 2)
    out = {"status": "OUTER_PROSE_ALL_VERIFIED", "domains": results, "wall_seconds": dt}
    if args.output:
        args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
