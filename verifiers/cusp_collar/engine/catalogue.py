"""Coxeter word catalogue, right-B-coset aliases, dyadic normalizers, Chebyshev tables,
and exact Horner compiler for the centered cusp-collar base model.
"""
from __future__ import annotations

from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ArithmeticError(message)


# ---------------------------------------------------------------------------
# Coxeter word reduction and short-label star catalogue
# ---------------------------------------------------------------------------


def red(w: str) -> str:
    out: list[str] = []
    for c in w:
        if out and out[-1] == c:
            out.pop()
        else:
            out.append(c)
    return "".join(out)


def bw(j: int) -> str:
    return "SRC" * j if j >= 0 else "CRS" * (-j)


def baseword(nu: int, k: int, e: int) -> str:
    a, b = "SRC"[nu], "SRC"[(nu + 1) % 3]
    return red((a + b) * k + a * e) if k >= 0 else red((b + a) * (-k) + a * e)


@lru_cache(None)
def coset(w: str) -> str:
    w = red(w)
    return min((red(w + bw(j)) for j in range(-len(w) // 3 - 2, len(w) // 3 + 3)), key=lambda z: (len(z), z))


@lru_cache(None)
def short_labels(M: int = 13) -> list[tuple[int, int, int]]:
    return [(nu, k, e) for nu in range(3) for k in range(1 - M, M) for e in range(2) if k or e]


@lru_cache(None)
def star_catalogue(M: int = 13) -> dict[tuple[int, int, int], set[tuple[int, int]]]:
    stars: dict[str, set[tuple[int, int]]] = {}
    for nu in range(3):
        for k in range(-M - 12, M + 12):
            for e in range(2):
                if not k and not e:
                    continue
                w = baseword(nu, k, e)
                for j in range(-4, 5):
                    c = coset(red(bw(j) + w))
                    stars.setdefault(c, set()).add((nu, j))
    return {lbl: stars[coset(baseword(*lbl))] for lbl in short_labels(M)}


# ---------------------------------------------------------------------------
# Right-B-coset source aliases and canonical basic pair table
# ---------------------------------------------------------------------------


def source_word(index: int) -> str:
    require(type(index) is int and 0 <= index < 2205, "alias source outside catalogue")
    labels = short_labels()
    return red(bw(index % 15 - 7) + baseword(*labels[index // 15]))


@lru_cache(None)
def alias_table() -> tuple[int, ...]:
    labels = short_labels()
    groups: dict[str, list[int]] = {}
    for i in range(2205):
        groups.setdefault(coset(source_word(i)), []).append(i)
    answer = list(range(2205))

    def complexity(i: int):
        nu, k, e = labels[i // 15]
        shift = i % 15 - 7
        return (abs(k), abs(shift), e, nu, shift, k)

    for ids in groups.values():
        rep = min(ids, key=complexity)
        for i in ids:
            answer[i] = rep
    require(all(answer[answer[i]] == answer[i] for i in range(2205)), "alias map not idempotent")
    return tuple(answer)


def representative(index: int) -> int:
    require(type(index) is int and 0 <= index < 2205, "invalid source alias index")
    return alias_table()[index]


@lru_cache(None)
def canonical_basic() -> tuple[np.ndarray, np.ndarray]:
    """Exact canonicalization of basic non-hard pairs under B-conjugation and exchange."""
    aliases = alias_table()
    labels = short_labels()
    index = {x: i for i, x in enumerate(labels)}
    stars = star_catalogue()
    pairs = [
        (g, h, j)
        for g, h, j in product(labels, labels, range(-7, 8))
        if not stars[g] & {(nu, a + j) for nu, a in stars[h]}
    ]
    hard = {(tuple(r["g"]), tuple(r["h"]), r["j"]) for r in json.loads((ROOT / "hard_pairs.json").read_text())}
    groups: dict[tuple[int, int], int] = {}
    bindings: list[tuple[int, int, int]] = []
    for row, (g, h, j) in enumerate(pairs):
        if (g, h, j) in hard:
            continue
        a = index[g] * 15 + 7
        b = index[h] * 15 + 7 + j
        choices = []
        for shift in range(max(-7, j - 7), min(7, j + 7) + 1):
            x, y = a - shift, b - shift
            require(a // 15 == x // 15 and b // 15 == y // 15, "basic frame left source label")
            key = tuple(sorted((aliases[x], aliases[y])))
            require(key[0] != key[1], "noncommon basic targets collapsed")
            cost = (max(abs(i % 15 - 7) for i in key), sum(abs(i % 15 - 7) for i in key), key)
            choices.append((cost, shift, key))
        _, shift, key = min(choices)
        cid = groups.setdefault(key, len(groups))
        bindings.append((row, cid, shift))
    keys = [None] * len(groups)
    for key, i in groups.items():
        keys[i] = key
    require(len(bindings) == 311964, "basic original row count")
    return np.array(keys, int), np.array(bindings, int)


# ---------------------------------------------------------------------------
# Positive dyadic normalizers, Chebyshev tables, and centered base compiler
# ---------------------------------------------------------------------------


@lru_cache(None)
def norms() -> tuple[np.ndarray, np.ndarray]:
    """Fixed positive dyadic divisors used to balance matrix entries."""
    data = json.loads((ROOT / "normalizers.json").read_text())
    require(set(data) == {"short", "tail"}, "normalizer family mismatch")
    out = []
    for kind, count in (("short", 2205), ("tail", 90)):
        x = np.array([float.fromhex(z) for z in data[kind]])
        require(
            x.shape == (count,)
            and bool(np.all(np.isfinite(x)))
            and bool(np.all(x >= 1))
            and bool(np.all(np.frexp(x)[0] == 0.5)),
            "invalid positive dyadic normalizers",
        )
        out.append(x)
    return tuple(out)


@lru_cache(None)
def chebyshev_tables() -> tuple[dict[int, tuple[list[Q], list[Q]]], dict[int, tuple[list[Q], list[Q]]]]:
    """Exact rational Chebyshev polynomial coefficients (UV for two-reflection words, CU for B^k)."""
    x = sp.Symbol("x")

    def coeff(poly) -> list[Q]:
        p = sp.Poly(sp.expand(poly), x)
        return [Q(str(p.nth(i))) for i in range(p.degree() + 1)]

    uv: dict[int, tuple[list[Q], list[Q]]] = {0: ([Q(0)], [Q(0)])}
    for k in range(1, 13):
        uv[k] = (coeff(sp.chebyshevu(k - 1, 1 - x / 2)), coeff(sp.cancel(2 * (1 - sp.chebyshevt(k, 1 - x / 2)) / x)))
    cu: dict[int, tuple[list[Q], list[Q]]] = {
        k: (coeff(sp.chebyshevt(k, 1 + x)), coeff(sp.chebyshevu(k - 1, 1 + x))) for k in range(1, 8)
    }
    return uv, cu


@lru_cache(None)
def compiled_centered_base() -> tuple[list[str], str]:
    """Compile exact multivariate Horner evaluator source from centered_base.json."""
    data = json.loads((ROOT / "centered_base.json").read_text())
    lines = ["def evaluate(x0,x1,x2,x3,x4,x5):", " q=lambda s:RJ(I(s))"]
    memo: dict[tuple, str] = {}

    def node(op: str, *args) -> str:
        key = (op,) + args
        if key in memo:
            return memo[key]
        if op == "const":
            z = Q(args[0])
            text = str(z.numerator) if z.denominator == 1 and abs(z.numerator) < 2**50 else "q(" + repr(str(z)) + ")"
        elif op == "add":
            text = "(" + args[0] + "+" + args[1] + ")"
        elif op == "mul":
            text = "(" + args[0] + "*" + args[1] + ")"
        elif op == "pow":
            text = "(" + args[0] + "**" + str(args[1]) + ")"
        else:
            raise ArithmeticError("invalid exact evaluation operation")
        var = "z" + str(len(memo))
        memo[key] = var
        lines.append(" " + var + "=" + text)
        return var

    @lru_cache(None)
    def horner(terms, axis: int = 0) -> str:
        if not terms:
            return node("const", "0")
        if axis == 6:
            require(len(terms) == 1, "duplicate monomial")
            return node("const", terms[0][1])
        groups: dict[int, list] = {}
        for powers, co in terms:
            exponent = powers[axis]
            new = list(powers)
            new[axis] = 0
            groups.setdefault(exponent, []).append((tuple(new), co))
        exps = sorted(groups, reverse=True)
        out = horner(tuple(groups[exps[0]]), axis + 1)
        last = exps[0]
        for exponent in exps[1:]:
            if last != exponent:
                out = node("mul", out, node("pow", "x" + str(axis), last - exponent))
            out = node("add", out, horner(tuple(groups[exponent]), axis + 1))
            last = exponent
        if last:
            out = node("mul", out, node("pow", "x" + str(axis), last))
        return out

    names: list[str] = []
    vals: list[str] = []
    for name, M in data.items():
        names.append(name)
        for row in M:
            for num, den in row:
                require(not den[1], "base denominator must be real")
                for terms in (*num, den[0]):
                    vals.append(horner(tuple((tuple(p), c) for p, c in terms)))
    lines.append(" return [" + ",".join("RJ(" + x + ")" for x in vals) + "]")
    return names, "\n".join(lines) + "\n"


def verify_centered_base() -> dict[str, int]:
    """Symbolically verify all 63 rational entries of centered_base.json directly from the
    raw complex hyperbolic reflection matrices (S_r, R_r, C_r, H_r) over Q(i*sqrt(15))
    modulo w^2 + 15 = 0, 15*ell^2 + u^2 - 4 = 0, and F_cu(a, b, c, kappa, u) = 0.
    """
    from flint import fmpq, fmpq_mpoly, fmpq_mpoly_ctx

    ctx = fmpq_mpoly_ctx.get(("A", "B", "C", "U", "K", "E"), "lex")
    A, B, C, U, K, E = ctx.gens()

    def mp(val) -> fmpq_mpoly:
        return fmpq_mpoly(val, ctx)

    Z0 = mp(0)
    E2_sub = -E - (U**2 - U) * fmpq(1, 15)
    a, b, c = A + 4, B + 4, C + 4
    u, k, ell = U - fmpq(1, 2), K + 1, E + fmpq(1, 2)
    h = a + b + c - 3
    F_cu = 2 * k * u**3 + h * u**2 + 2 * k * (h - 3) * u + h**2 - 2 * h + 4 * k**2 + 1 - a * b * c
    C2_sub = -(F_cu - C**2)
    require(max((exp[2] for exp in C2_sub.to_dict()), default=0) == 1, "F_cu not monic in C^2")

    def red_p(p: fmpq_mpoly) -> fmpq_mpoly:
        if p == 0:
            return p
        while True:
            d = p.to_dict()
            if max((exp[5] for exp in d), default=0) < 2:
                break
            hi = fmpq_mpoly({(a_, b_, c_, u_, k_, e_ - 2): v for (a_, b_, c_, u_, k_, e_), v in d.items() if e_ >= 2}, ctx)
            lo = fmpq_mpoly({exp: v for exp, v in d.items() if exp[5] < 2}, ctx)
            p = lo + hi * E2_sub
        while True:
            d = p.to_dict()
            if max((exp[2] for exp in d), default=0) < 2:
                break
            hi = fmpq_mpoly({(a_, b_, c_ - 2, u_, k_, e_): v for (a_, b_, c_, u_, k_, e_), v in d.items() if c_ >= 2}, ctx)
            lo = fmpq_mpoly({exp: v for exp, v in d.items() if exp[2] < 2}, ctx)
            p = lo + hi * C2_sub
        return p

    def c_add(x, y): return (x[0] + y[0], x[1] + y[1])
    def c_sub(x, y): return (x[0] - y[0], x[1] - y[1])
    def c_neg(x): return (-x[0], -x[1])
    def c_mul(x, y): return (x[0] * y[0] - 15 * x[1] * y[1], x[0] * y[1] + x[1] * y[0])
    def c_conj(x): return (x[0], -x[1])
    def c_r(p): return (p, Z0)
    def c_q(p, q=1): return (mp(fmpq(p, q)), Z0)
    def c_qw(r0, r1): return (mp(r0), mp(r1))
    def c_red(x): return (red_p(x[0]), red_p(x[1]))

    def m_add(X, Y): return [[c_add(X[i][j], Y[i][j]) for j in range(3)] for i in range(3)]
    def m_sub(X, Y): return [[c_sub(X[i][j], Y[i][j]) for j in range(3)] for i in range(3)]
    def m_scale(sc, X): return [[c_mul(sc, X[i][j]) for j in range(3)] for i in range(3)]
    def m_conj_t(X): return [[c_conj(X[j][i]) for j in range(3)] for i in range(3)]
    def m_red(X): return [[c_red(X[i][j]) for j in range(3)] for i in range(3)]

    def m_mul(X, Y):
        out = [[(Z0, Z0) for _ in range(3)] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                acc = (Z0, Z0)
                for m in range(3):
                    acc = c_add(acc, c_mul(X[i][m], Y[m][j]))
                out[i][j] = acc
        return out

    def m_eye(scale=None):
        z = (Z0, Z0)
        one = scale if scale is not None else c_q(1)
        return [[one if i == j else z for j in range(3)] for i in range(3)]

    # Constant cusp-centered basis matrix A_* in GL_3(Q(i*sqrt(15)))
    Astar = [
        [c_q(1), c_q(1), c_q(-1, 40)],
        [c_qw(fmpq(7, 4), fmpq(-1, 4)), c_qw(fmpq(1, 2), fmpq(1, 2)), c_qw(fmpq(-1, 80), fmpq(1, 48))],
        [c_qw(fmpq(17, 8), fmpq(-7, 8)), c_qw(fmpq(-7, 2), fmpq(1, 2)), c_qw(fmpq(53, 320), fmpq(11, 192))],
    ]

    def inv_3x3_qw(M):
        def det2(r0, r1, c0, c1):
            return c_sub(c_mul(M[r0][c0], M[r1][c1]), c_mul(M[r0][c1], M[r1][c0]))
        det = c_add(
            c_sub(c_mul(M[0][0], det2(1, 2, 1, 2)), c_mul(M[0][1], det2(1, 2, 0, 2))),
            c_mul(M[0][2], det2(1, 2, 0, 1)),
        )
        d0 = det[0].to_dict().get((0,) * 6, fmpq(0))
        d1 = det[1].to_dict().get((0,) * 6, fmpq(0))
        nrm = d0 * d0 + 15 * d1 * d1
        require(nrm != 0, "A_* singular")
        dinv = c_qw(d0 / nrm, -d1 / nrm)
        adj = [[None] * 3 for _ in range(3)]
        for i in range(3):
            rs = [r for r in range(3) if r != i]
            for j in range(3):
                cs = [c_ for c_ in range(3) if c_ != j]
                cof = det2(rs[0], rs[1], cs[0], cs[1])
                if (i + j) % 2:
                    cof = c_neg(cof)
                adj[j][i] = c_mul(cof, dinv)
        return adj

    Astar_inv = inv_3x3_qw(Astar)
    Astar_h = m_conj_t(Astar)
    require(m_mul(Astar_inv, Astar) == m_eye(), "A_* inverse check failed")

    lam = (u * fmpq(1, 2), ell * fmpq(1, 2))
    lam_b = (u * fmpq(1, 2), -ell * fmpq(1, 2))
    s = c_red(c_add(c_add(c_r(h), c_mul(c_r(2 * k), lam)), c_mul(lam_b, lam_b)))
    sb = c_conj(s)
    require(c_red(c_sub(c_mul(s, sb), c_r(a * b * c))) == (Z0, Z0), "|s|^2 = abc ideal identity failed")

    ac = a * c
    S_r_num = [[c_r(ac), c_r(-ac), sb], [c_q(0), c_r(-ac), c_q(0)], [c_q(0), c_q(0), c_r(-ac)]]
    R_r = [[c_q(-1), c_q(0), c_q(0)], [c_r(-c), c_q(1), c_q(-1)], [c_q(0), c_q(0), c_q(-1)]]
    C_r = [[c_q(-1), c_q(0), c_q(0)], [c_q(0), c_q(-1), c_q(0)], [s, c_r(-a), c_q(1)]]
    H_r = [[c_r(2 * ac), c_r(-ac), sb], [c_r(-ac), c_r(2 * a), c_r(-a)], [s, c_r(-a), c_q(2)]]

    H_sym = m_red(m_mul(m_mul(Astar_h, H_r), Astar))
    R0_num = m_red(m_mul(m_mul(Astar_inv, S_r_num), Astar))
    R1_sym = m_red(m_mul(m_mul(Astar_inv, R_r), Astar))
    R2_sym = m_red(m_mul(m_mul(Astar_inv, C_r), Astar))

    B_num = m_red(m_mul(m_mul(R0_num, R1_sym), R2_sym))
    Bi_num = m_red(m_mul(m_mul(R2_sym, R1_sym), R0_num))
    g0 = 2 * k - u**3 + 3 * u
    P_num = m_red(m_sub(m_sub(m_eye(c_r(2 * k * ac)), m_scale(lam_b, B_num)), m_scale(lam, Bi_num)))
    lam_b3 = c_red(c_mul(c_mul(lam_b, lam_b), lam_b))
    Dp_num = m_red(m_add(
        m_scale(c_r(g0), m_sub(m_scale(lam_b, B_num), m_eye(c_r(k * ac)))),
        m_scale(c_sub(c_r(k), lam_b3), P_num),
    ))
    J_num = m_red(m_scale(c_qw(fmpq(0), fmpq(8, 3)), m_mul(H_sym, Dp_num)))

    data = json.loads((ROOT / "centered_base.json").read_text())
    expected_mats = {
        "H": (H_sym, mp(1)),
        "R0": (R0_num, ac),
        "R1": (R1_sym, mp(1)),
        "R2": (R2_sym, mp(1)),
        "P": (P_num, ac * g0),
        "Dp": (Dp_num, ac * g0 * k),
        "J": (J_num, ac * g0 * k),
    }
    require(set(data.keys()) == set(expected_mats.keys()), "centered_base.json matrix key mismatch")

    def load_entry(entry):
        num, den = entry
        require(len(num) == 2 and len(den) == 2 and not den[1], "centered_base.json denominator must be real")

        def mk(terms) -> fmpq_mpoly:
            d_map = {}
            for pw, coeff in terms:
                if "/" in coeff:
                    nn, dd = coeff.split("/")
                    d_map[tuple(pw)] = fmpq(int(nn), int(dd))
                else:
                    d_map[tuple(pw)] = fmpq(int(coeff))
            return fmpq_mpoly(d_map, ctx)

        return (mk(num[0]), mk(num[1])), mk(den[0])

    entries_verified = 0
    for name, (M_num, M_den) in expected_mats.items():
        mat_data = data[name]
        require(len(mat_data) == 3 and all(len(row) == 3 for row in mat_data), f"centered_base.json {name} not 3x3")
        for i in range(3):
            for j in range(3):
                jnum, jden = load_entry(mat_data[i][j])
                require(jden != 0, f"centered_base.json {name}[{i},{j}] zero denominator")
                diff = c_red(c_sub(c_mul(M_num[i][j], c_r(jden)), c_mul(jnum, c_r(M_den))))
                require(diff == (Z0, Z0), f"centered_base.json symbolic mismatch at {name}[{i},{j}]")
                entries_verified += 1
    require(entries_verified == 63, "centered_base.json entry count mismatch")
    return {"matrices": len(expected_mats), "entries": entries_verified}
