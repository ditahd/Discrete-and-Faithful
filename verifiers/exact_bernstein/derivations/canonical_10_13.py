"""First-principles symbolic derivation engine for p in {10, 11, 12, 13} exact suites.

Derives all exact cleared primitive integer polynomial tensors directly from the Coxeter
matrices S, R, C, H (via `derivations/kernels.py`) and FLINT `fmpq_mpoly_ctx` for:
  - `canonical_10_13`     (551 obligations across p = 10, 11, 12, 13)
  - `strip_sliver_10_12`  (142 obligations across p = 10, 11, 12, mode='prop')
  - `family_sliver_10_12` (142 obligations across p = 10, 11, 12, piece='A1', mode='sliver')
  - `family_corner_13`    (60 obligations on the (13, 13, n) family chart)

Also verifies all exact structural premises:
  - `pair_alpha_checks()` (weighted pair determinant identity vs assembled 3x3 matrix)
  - `angle_checks()` (cyclotomic isolation of 4*cos^2(pi/p), residue covers, piece consistency & cover)
  - `multiplier_sign_checks()` (alpha > 0, delta > 0, lambda >= 0, inverted target >= 0)
  - `trace_identity_check()` (tr(S*R*C) = s + 3 - a - b - c)
  - `t_corner_check()` (Y-divisibility of weighted (13, 13) corner kernel WGG2_10 & forced multipliers)
"""
from __future__ import annotations

from fractions import Fraction as Fr
from math import gcd, lcm
import re
from typing import Any, Callable

from flint import Ordering, fmpq, fmpq_mpoly_ctx
import numpy as np
import sympy as sp
from sympy.polys.domains import QQ

from . import kernels as kv
from .kernels import A, D, H, R, Y, b, c, primitive_terms, require, x, y

PD: dict[int, dict[str, Any]] = {
    10: dict(
        alo=Fr(14819, 4096),
        ahi=Fr(14820, 4096),
        Q=(Fr(887, 8192), Fr(-397, 256), Fr(265, 256), Fr(155, 512), Fr(-129, 256), Fr(11, 32)),
        beta0=Fr(143, 2048),
        g1=Fr(1523, 1024),
        g2=Fr(-197, 1024),
        beta1=Fr(455, 2048),
    ),
    11: dict(
        alo=Fr(15083, 4096),
        ahi=Fr(15084, 4096),
        Q=(Fr(115, 512), Fr(-411, 256), Fr(547, 512), Fr(37, 128), Fr(-121, 256), Fr(39, 128)),
        beta0=Fr(73, 512),
        g1=Fr(1537, 1024),
        g2=Fr(-167, 1024),
        beta1=None,
    ),
    12: dict(
        alo=Fr(15286, 4096),
        ahi=Fr(15287, 4096),
        Q=(Fr(81, 256), Fr(-421, 256), Fr(139, 128), Fr(139, 512), Fr(-223, 512), Fr(71, 256)),
        beta0=Fr(203, 1024),
        g1=Fr(773, 512),
        g2=Fr(7, 128),
        beta1=None,
    ),
    13: dict(
        alo=Fr(15445, 4096),
        ahi=Fr(15446, 4096),
        Q=(Fr(3187, 8192), Fr(-857, 512), Fr(561, 512), Fr(33, 128), Fr(-209, 512), Fr(133, 512)),
        beta0=None,
        g1=None,
        g2=None,
        beta1=None,
    ),
}

CYC: dict[tuple[int, str], Any] = {
    (10, "minus"): (Fr(-1, 8), Fr(47, 8), Fr(-29, 8)),
    (10, "plus"): (Fr(9, 32), Fr(9, 32), Fr(1, 32)),
    (11, "minus"): (Fr(-37, 64), Fr(229, 32), Fr(-285, 64)),
    (11, "plus"): (Fr(13, 32), Fr(15, 64), Fr(13, 64)),
    (12, "minus"): Fr(9, 16),
    (12, "plus"): (Fr(1, 2), Fr(9, 32), Fr(7, 64)),
    (13, "plus"): (Fr(9, 16), Fr(1, 4), Fr(7, 64)),
}

GP2_CANON: dict[int, tuple[Fr, Fr]] = {
    10: (Fr(1), Fr(4)),
    11: (Fr(4, 7), Fr(13, 4)),
    12: (Fr(4, 7), Fr(10, 3)),
    13: (Fr(4, 7), Fr(17, 5)),
}

GP2_SLIVER: dict[int, tuple[Fr, Fr]] = {
    10: (Fr(1), Fr(4)),
    11: (Fr(2, 3), Fr(7, 2)),
    12: (Fr(3, 5), Fr(7, 2)),
}

HOFF = {10: Fr(15, 1024), 11: Fr(31, 1024), 12: Fr(19, 512)}
HLEFT = {10: Fr(5, 512), 11: Fr(5, 512), 12: Fr(5, 512)}
SHORT_HI = (Fr(1, 2), Fr(0), Fr(5, 8))
F13_GHI = Fr(1, 32)
F13_PIECE = dict(name="F", region="minus", excl_upper=(2,), diag=False)

FARW: dict[tuple[str, str], tuple[Fr, Fr, Fr]] = {
    ("GG", "10"): (Fr(1), Fr(1), Fr(2)),
    ("GG", "00"): (Fr(1), Fr(1, 7), Fr(11, 20)),
    ("GG", "11"): (Fr(1), Fr(1, 3), Fr(1)),
    ("GG", "01"): (Fr(1), Fr(1, 3), Fr(4, 3)),
    ("GG", "1I"): (Fr(1), Fr(9, 5), Fr(17, 10)),
    ("GG", "I0"): (Fr(1), Fr(1, 13), Fr(1, 3)),
    ("GG", "0I"): (Fr(1), Fr(2, 3), Fr(4, 3)),
    ("GG", "I1"): (Fr(1), Fr(1, 20), Fr(3, 10)),
    ("GG", "II"): (Fr(1), Fr(9, 50), Fr(1, 3)),
    ("PP", "II"): (Fr(1), Fr(1, 4), Fr(1, 2)),
    ("GP", "0I"): (Fr(1), Fr(4, 7), Fr(8, 7)),
    ("GP", "1I"): (Fr(1), Fr(6), Fr(5, 2)),
    ("GP", "II"): (Fr(1), Fr(4, 5), Fr(2, 5)),
}

SRC = fmpq_mpoly_ctx.get(["a", "b", "c", "Y", "x", "y"], Ordering.lex)
BOX = fmpq_mpoly_ctx.get(["t", "u", "v", "Y", "x", "y"], Ordering.lex)

DIAGONAL_OBLIGATIONS = re.compile(r"short[GP]first[012]")
DIAGONAL_OBLIGATIONS_AT_CORNER = re.compile(r"short[GP]first[012]|mean[GP]J")


def _fq(v: Any) -> fmpq:
    vf = Fr(v)
    return fmpq(vf.numerator, vf.denominator)


def _q(v: Any) -> Any:
    vf = Fr(v)
    return QQ(vf.numerator, vf.denominator)


def default_mult() -> dict[str, Any]:
    return {
        "GG": (Fr(1), Fr(2)),
        "PP": (Fr(1), Fr(2)),
        "GP": (Fr(1), Fr(2)),
        "short_first": (Fr(1), None, Fr(1)),
        "short_lo": (Fr(1, 2), Fr(0), Fr(3, 4)),
        "short_hi": SHORT_HI,
        "mixLL": (Fr(1), Fr(4), Fr(3, 2)),
        "mixLH": (Fr(2), Fr(3), Fr(2)),
        "mixHL": (Fr(1), Fr(1), Fr(2)),
        "mixHH": (Fr(2), Fr(0), Fr(2)),
    }


def mult_canonical(p: int, region: str) -> dict[str, Any]:
    m = default_mult()
    m["cyclic"] = CYC[(p, region)]
    m["GP2"] = GP2_CANON[p]
    return m


def mult_sliver(p: int, _region: str) -> dict[str, Any]:
    m = default_mult()
    m["cyclic"] = None
    m["GP2"] = GP2_SLIVER[p]
    return m


def mult_f13(p: int, _region: str) -> dict[str, Any]:
    m = default_mult()
    m["cyclic"] = None
    m["GP2"] = GP2_CANON[p]
    return m


def gval(p: int, beta: Fr) -> Fr:
    dd = PD[p]
    return (beta - dd["beta0"]) * (dd["g1"] + dd["g2"] * (beta - dd["beta0"]))


def pieces(p: int) -> list[dict[str, Any]]:
    dd = PD[p]
    alo = dd["alo"]
    if dd["beta0"] is None:
        return [dict(name="P1", region="plus", bL=alo, bR=Fr(4), clo="b", chi="4", excl_upper=(1, 2), diag=True)]
    b0 = dd["beta0"]
    out = [dict(name="P1", region="plus", bL=4 - b0, bR=Fr(4), clo="b", chi="4", excl_upper=(1, 2), diag=False)]
    if dd["beta1"] is not None:
        left, dg = 4 - dd["beta1"], False
    else:
        left, dg = alo, True
    out.append(dict(name="P2", region="plus", bL=left, bR=4 - b0, clo="b", chi="g", excl_upper=(), diag=dg))
    out.append(dict(name="M1", region="minus", bL=left, bR=4 - b0, clo="g", chi="4", excl_upper=(1, 2), diag=dg))
    if dd["beta1"] is not None:
        out.append(dict(name="M2", region="minus", bL=alo, bR=4 - dd["beta1"], clo="b", chi="4", excl_upper=(2,), diag=True))
    return out


def strip_pieces(p: int, mode: str) -> list[dict[str, Any]]:
    dd = PD[p]
    if mode == "prop":
        sl = strip_pieces(p, "sliver")
        out = [pc for pc in sl if pc["name"] == "A2"]
        if p == 10:
            full = strip_pieces(p, "full")
            out += [pc for pc in full if pc["name"] == "S2"]
        return out
    if mode == "full":
        out = []
        for pc in pieces(p):
            if pc["region"] == "plus":
                q = dict(pc)
                q["region"] = "minus"
                q["name"] = "S" + pc["name"][1:]
                out.append(q)
        return out
    b0 = dd["beta0"]
    left = 4 - dd["beta1"] if dd["beta1"] is not None else dd["alo"]
    return [
        dict(name="A2", region="minus", bL=left, bR=4 - b0, clo="h", chi="g", excl_upper=(), diag=dd["beta1"] is None),
        dict(name="A1", region="minus", bL=4 - b0, bR=4 - b0 + HLEFT[p], clo="h", chi="4", excl_upper=(2,), diag=False),
    ]


def use_diagonal(piece: dict[str, Any], name: str) -> bool:
    if not piece["diag"]:
        return False
    rx = DIAGONAL_OBLIGATIONS_AT_CORNER if piece["name"] == "M2" else DIAGONAL_OBLIGATIONS
    return bool(rx.fullmatch(name))


def canonical_chart(p: int, piece: dict[str, Any], diagonal: bool = False) -> tuple[Any, ...]:
    dd = PD[p]
    t, u, v, yg_v, xg, yg = BOX.gens()
    a_ = t * _fq(dd["ahi"] - dd["alo"]) + _fq(dd["alo"])
    if diagonal:
        require(piece["diag"] and piece["bL"] == dd["alo"], "diagonal chart on a non-diagonal piece")
        b_ = a_ + (a_ * (-1) + _fq(piece["bR"])) * u
    else:
        b_ = u * _fq(piece["bR"] - piece["bL"]) + _fq(piece["bL"])
    beta = b_ * (-1) + 4

    def pick(kind: str) -> Any:
        if kind == "b":
            return b_
        if kind == "4":
            return BOX.constant(4)
        w = beta + _fq(-dd["beta0"])
        return (w * (w * _fq(dd["g2"]) + _fq(dd["g1"]))) * (-1) + 4

    clo, chi = pick(piece["clo"]), pick(piece["chi"])
    c_ = clo + (chi - clo) * v
    yt = yg_v
    if piece["region"] == "plus":
        gamma = c_ * (-1) + 4
        q = dd["Q"]
        yt = yg_v + (
            beta * _fq(q[1])
            + gamma * _fq(q[2])
            + beta * beta * _fq(q[3])
            + beta * gamma * _fq(q[4])
            + gamma * gamma * _fq(q[5])
            + _fq(q[0])
        )
    return a_, b_, c_, yt, xg, yg


def sliver_chart(p: int, piece: dict[str, Any], diagonal: bool = False) -> tuple[Any, ...]:
    if "h" not in (piece["clo"], piece["chi"]):
        return canonical_chart(p, piece, diagonal)
    dd = PD[p]
    t, u, v, yg_v, xg, yg = BOX.gens()
    a_ = t * _fq(dd["ahi"] - dd["alo"]) + _fq(dd["alo"])
    if diagonal:
        require(piece["diag"] and piece["bL"] == dd["alo"], "diagonal chart on a non-diagonal piece")
        b_ = a_ + (a_ * (-1) + _fq(piece["bR"])) * u
    else:
        b_ = u * _fq(piece["bR"] - piece["bL"]) + _fq(piece["bL"])
    beta = b_ * (-1) + 4
    w = beta + _fq(-dd["beta0"])
    gpol = w * (w * _fq(dd["g2"]) + _fq(dd["g1"]))

    def pick(kind: str) -> Any:
        if kind == "b":
            return b_
        if kind == "4":
            return BOX.constant(4)
        if kind == "g":
            return gpol * (-1) + 4
        if kind == "h":
            return (gpol + _fq(HOFF[p])) * (-1) + 4
        raise ValueError(kind)

    clo, chi = pick(piece["clo"]), pick(piece["chi"])
    c_ = clo + (chi - clo) * v
    return a_, b_, c_, yg_v, xg, yg


def f13_chart(p: int, piece: dict[str, Any], diagonal: bool = False) -> tuple[Any, ...]:
    require(p == 13 and not diagonal, "chart of the family (13, 13, n) only")
    dd = PD[p]
    t, _u, v, yg_v, xg, yg = BOX.gens()
    a_ = t * _fq(dd["ahi"] - dd["alo"]) + _fq(dd["alo"])
    c_ = v * _fq(F13_GHI) + _fq(4 - F13_GHI)
    return a_, a_, c_, yg_v, xg, yg


def numerator_pair_alpha(typ1: str, typ2: str, j: int, coef: Any, alpha: Any) -> Any:
    u_vec = kv.row(typ1, x)
    vv = kv.row(typ2, y)
    v_vec = kv.mm([vv], kv.J(j))[0]
    hx = kv.htype(typ1, x)
    hy = kv.htype(typ2, y)
    q_mat = [[coef * H[i][k] - (1 + alpha) * D * int(i == k == 0) for k in range(3)] for i in range(3)]
    qa = kv.adj(q_mat)
    linear = kv.herm(qa, [z.bar() for z in u_vec]) * (hy ** 2) + alpha * kv.herm(qa, [z.bar() for z in v_vec]) * (hx ** 2)
    return kv.real(kv.det(q_mat)) * (D ** 2) * (hx ** 2) * (hy ** 2) + kv.real(linear) * D + alpha * kv.real(kv.herm(q_mat, kv.cross(u_vec, v_vec)))


def numerator_weighted(typ1: str, typ2: str, j: int, a1: Fr, b1: Fr, m1: Fr, check: bool = False) -> Any:
    a1_q, b1_q, m1_q = _q(a1), _q(b1), _q(m1)
    u_vec = kv.row(typ1, x)
    v_vec = kv.mm([kv.row(typ2, y)], kv.J(j))[0]
    hx = kv.htype(typ1, x)
    hy = kv.htype(typ2, y)
    q_mat = [
        [m1_q * D * H[i][k] - (a1_q * (hx ** 2) + b1_q * (hy ** 2)) * (D ** 2) * int(i == k == 0) for k in range(3)]
        for i in range(3)
    ]
    qa = kv.adj(q_mat)
    lin = a1_q * kv.herm(qa, [z.bar() for z in u_vec]) + b1_q * kv.herm(qa, [z.bar() for z in v_vec])
    num = kv.real(kv.det(q_mat)) + kv.real(lin) + a1_q * b1_q * kv.real(kv.herm(q_mat, kv.cross(u_vec, v_vec)))
    if check:
        mat = [[q_mat[i][k] + a1_q * (u_vec[i].bar() * u_vec[k]) + b1_q * (v_vec[i].bar() * v_vec[k]) for k in range(3)] for i in range(3)]
        require(kv.real(kv.det(mat)) == num, "weighted pair formula against assembled determinant")
    return num


def _sub_cell(num: Any, var: Any, typ: str, cs: str) -> Any:
    if cs == "0":
        return num.compose(var, 0)
    if cs == "1":
        return num.compose(var, 1)
    part_map = {"F": "first", "L": "lo", "H": "hi", "I": "internal"}
    return kv.rational_sub(num, var, (typ, part_map[cs]))


def prepared_weighted(name: str, check: bool = False) -> tuple[Any, bool]:
    typ, cell = name[1:3], name[5:]
    a1, b1, m1 = FARW[(typ, cell)]
    require(a1 > 0 and b1 > 0 and m1 > 0, "weighted multipliers must be positive")
    num = numerator_weighted(typ[0], typ[1], 2, a1, b1, m1, check=check)
    num = _sub_cell(num, x, typ[0], cell[0])
    num = _sub_cell(num, y, typ[1], cell[1])
    num, _ = kv.strip_positive_monomial(num)
    require(not any(mm[6] for mm in num), "dummy multiplier not eliminated")
    return num, False


def obligation_names(p: int) -> list[str]:
    out = ["cyclic"]
    for j in range(2, p // 2 + 1):
        out += [f"GG{j}", f"PP{j}"]
    for j in range(2, (p + 1) // 2 + 1):
        out.append(f"GP{j}")
    for typ in ("G", "P"):
        for part in ("first", "lo", "hi"):
            out += [f"short{typ}{part}{i}" for i in range(3)]
    for nm in ("LL", "LH", "HL", "HH"):
        out += [f"mix{nm}{i}" for i in range(3)]
    for typ in ("G", "P"):
        out += [f"mean{typ}B", f"mean{typ}J"]
    return out


_BUILD_CACHE: dict[tuple[Any, ...], Any] = {}


def build_obligation(p: int, region: str, name: str, mult_fn: Callable[[int, str], dict[str, Any]]) -> tuple[Any, Any, Any, bool]:
    m = mult_fn(p, region)
    if name == "cyclic":
        mc = m["cyclic"]
        if isinstance(mc, tuple):
            coef = R(_q(mc[0])) + _q(mc[1]) * (4 - b) + _q(mc[2]) * (4 - c)
        else:
            coef = _q(mc)
        num = kv.numerator_pair("G", "G", -1, coef).compose(x, 0).compose(y, 0)
        require(all(mm[4] == mm[5] == mm[6] == 0 for mm in num), "unused variable in cyclic determinant")
        return num, None, None, True
    if name[:2] in ("GG", "PP", "GP") and name[2:].isdigit():
        typ = name[:2]
        j_off = int(name[2:])
        al, de = m["GP2"] if name == "GP2" else m[typ]
        if al == 1:
            num = kv.numerator_pair(typ[0], typ[1], j_off, _q(de))
        else:
            num = numerator_pair_alpha(typ[0], typ[1], j_off, _q(de), _q(al))
        return num, None, (("P", "internal") if typ == "GP" else None), False
    if name.startswith("short"):
        typ = name[5]
        part = name[6:-1]
        i = int(name[-1])
        al, lam, de = m["short_" + part]
        lam_expr = ((c + 1 - b) if typ == "G" else (b + 1 - c)) if part == "first" else R(_q(lam))
        key = ("short", typ, part, al, de)
        if key not in _BUILD_CACHE:
            _BUILD_CACHE[key] = kv.shortnums(typ, R(_q(al)), lam_expr, R(_q(de)))
        num, den = _BUILD_CACHE[key][i]
        require(bool(den), "zero short-minor denominator")
        return num, (typ, part), None, i == 1
    if name.startswith("mix"):
        nm = name[3:5]
        i = int(name[5])
        al, lam, de = m["mix" + nm]
        key = ("mix", nm)
        if key not in _BUILD_CACHE:
            _BUILD_CACHE[key] = kv.mixednums(R(_q(al)), R(_q(lam)), R(_q(de)))
        num, den = _BUILD_CACHE[key][i]
        require(bool(den), "zero mixed-minor denominator")
        return num, ("G", "lo" if nm[0] == "L" else "hi"), ("P", "lo" if nm[1] == "L" else "hi"), i == 1
    if name.startswith("mean"):
        typ = name[4]
        which = name[5]
        key = ("mean", typ)
        if key not in _BUILD_CACHE:
            _BUILD_CACHE[key] = kv.normalize_mean(typ)
        b_pol, j_pol = _BUILD_CACHE[key]
        return (b_pol if which == "B" else j_pol), None, None, which == "B"
    raise KeyError(name)


def prepared(p: int, region: str, name: str, mult_fn: Callable[[int, str], dict[str, Any]]) -> tuple[Any, bool]:
    num, xspec, yspec, strict = build_obligation(p, region, name, mult_fn)
    num, _ = kv.strip_positive_monomial(num)
    num = kv.rational_sub(num, x, xspec)
    num = kv.rational_sub(num, y, yspec)
    num, _ = kv.strip_positive_monomial(num)
    require(not any(mm[6] for mm in num), "dummy multiplier not eliminated")
    return num, strict


def _to_slices(pol: Any) -> list[dict[str, Any]]:
    dd = pol.to_dict()
    den = 1
    for cf in dd.values():
        den = lcm(den, int(cf.q))
    degs = [0] * 6
    for mm in dd:
        for i in range(6):
            degs[i] = max(degs[i], mm[i])
    shape = (degs[0] + 1, degs[1] + 1, degs[2] + 1, degs[4] + 1, degs[5] + 1, degs[3] + 1)
    t_arr = np.zeros(shape, dtype=object)
    t_arr[...] = 0
    g = 0
    for mm, cf in dd.items():
        val = int(cf.p) * (den // int(cf.q))
        t_arr[mm[0], mm[1], mm[2], mm[4], mm[5], mm[3]] = val
        g = gcd(g, val)
    if g > 1:
        flat = t_arr.ravel()
        for i in range(flat.size):
            flat[i] //= g
    spatial_shape = [int(s) for s in t_arr.shape[:-1]]
    dy = int(t_arr.shape[-1])
    slices: list[dict[str, Any]] = []
    for k_y in range(dy):
        sub_t = t_arr[..., k_y]
        terms: list[list[int]] = []
        for idx, val in np.ndenumerate(sub_t):
            iv = int(val)
            if iv != 0:
                terms.append([int(i) for i in idx] + [iv])
        if terms:
            slices.append({"k": k_y, "shape": spatial_shape, "terms": primitive_terms(terms)})
    return slices


def _compose_slices(num: Any, p: int, piece: dict[str, Any], chart_fn: Callable[..., tuple[Any, ...]], diagonal: bool = False) -> list[dict[str, Any]]:
    src = SRC.from_dict({mm[:6]: fmpq(int(cf.numerator), int(cf.denominator)) for mm, cf in num.items()})
    return _to_slices(src.compose(*chart_fn(p, piece, diagonal), ctx=BOX))


def _q_slices(p: int, piece: dict[str, Any]) -> list[dict[str, Any]]:
    require(piece["region"] == "plus", "Q_p is used on plus pieces only")
    _a, _b, _c, yt, _xg, _yg = canonical_chart(p, piece)
    return _to_slices(yt - BOX.gens()[3])


def _cyclic_multiplier_slices(p: int, piece: dict[str, Any]) -> list[dict[str, Any]]:
    mc = CYC[(p, piece["region"])]
    _a, b_, c_, _yt, _xg, _yg = canonical_chart(p, piece)
    if isinstance(mc, tuple):
        pol = (b_ * (-1) + 4) * _fq(mc[1]) + (c_ * (-1) + 4) * _fq(mc[2]) + _fq(mc[0])
    else:
        pol = BOX.constant(_fq(mc))
    return _to_slices(pol)


# ---------------------------------------------------------------------------
# Per-suite derivation functions
# ---------------------------------------------------------------------------

def derive_canonical_p(p: int) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for piece in pieces(p):
        extra = ["cyclic_multiplier"] + (["Q_positive"] if piece["region"] == "plus" else [])
        for name in extra + obligation_names(p):
            key = f"p{p}_{piece['name']}_{name}"
            if name == "cyclic_multiplier":
                slices = _cyclic_multiplier_slices(p, piece)
                strict = True
            elif name == "Q_positive":
                slices = _q_slices(p, piece)
                strict = True
            else:
                num, strict = prepared(p, piece["region"], name, mult_canonical)
                slices = _compose_slices(num, p, piece, canonical_chart, diagonal=use_diagonal(piece, name))
            out[key] = {
                "d": 5,
                "domain": "cube",
                "ring": "Z",
                "strict": bool(strict),
                "excluded_upper": [int(ax) for ax in piece["excl_upper"]],
                "excluded_lower": [],
                "slices": slices,
            }
    return out


def derive_strip_sliver_p(p: int) -> dict[str, dict[str, Any]]:
    dd = PD[p]
    w_left = -HLEFT[p]
    require(w_left * (dd["g1"] + dd["g2"] * w_left) + HOFF[p] > 0, f"p={p}: A1 fails to reach c=4")
    out: dict[str, dict[str, Any]] = {}
    names = [nm for nm in obligation_names(p) if nm != "cyclic"]
    for piece in strip_pieces(p, "prop"):
        for name in names:
            if p == 10 and ((piece["name"] == "A2") != (name == "GP2")):
                continue
            key = f"p{p}_{piece['name']}_{name}"
            num, strict = prepared(p, "minus", name, mult_sliver)
            slices = _compose_slices(num, p, piece, sliver_chart, diagonal=use_diagonal(piece, name))
            out[key] = {
                "d": 5,
                "domain": "cube",
                "ring": "Z",
                "strict": bool(strict),
                "excluded_upper": [int(ax) for ax in piece["excl_upper"]],
                "excluded_lower": [],
                "slices": slices,
            }
    return out


def derive_family_sliver_p(p: int) -> dict[str, dict[str, Any]]:
    dd = PD[p]
    w_left = -HLEFT[p]
    require(w_left * (dd["g1"] + dd["g2"] * w_left) + HOFF[p] > 0, f"p={p}: A1 fails to reach c=4")
    out: dict[str, dict[str, Any]] = {}
    names = [nm for nm in obligation_names(p) if nm != "cyclic"]
    for piece in strip_pieces(p, "sliver"):
        if piece["name"] != "A1":
            continue
        for name in names:
            key = f"p{p}_{piece['name']}_{name}"
            num, strict = prepared(p, "minus", name, mult_sliver)
            slices = _compose_slices(num, p, piece, sliver_chart, diagonal=use_diagonal(piece, name))
            out[key] = {
                "d": 5,
                "domain": "cube",
                "ring": "Z",
                "strict": bool(strict),
                "excluded_upper": [int(ax) for ax in piece["excl_upper"]],
                "excluded_lower": [],
                "slices": slices,
            }
    return out


def derive_family_corner_13() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    std = [nm for nm in obligation_names(13) if nm not in ("cyclic", "GG2", "PP2", "GP2")]
    all_names = std + [f"W{typ}2_{cell}" for typ, cell in FARW]
    for name in all_names:
        key = f"p13_F_{name}"
        if name.startswith("W"):
            num, strict = prepared_weighted(name, check=True)
        else:
            num, strict = prepared(13, "minus", name, mult_f13)
        slices = _compose_slices(num, 13, F13_PIECE, f13_chart, diagonal=False)
        out[key] = {
            "d": 5,
            "domain": "cube",
            "ring": "Z",
            "strict": bool(strict),
            "excluded_upper": [int(ax) for ax in F13_PIECE["excl_upper"]],
            "excluded_lower": [],
            "slices": slices,
        }
    require(len(out) == 60, f"expected 60 family_corner_13 obligations, got {len(out)}")
    return out


# ---------------------------------------------------------------------------
# Exact algebraic & structural checks for p in {10..13} and F13 corner lemma
# ---------------------------------------------------------------------------

def pair_alpha_checks() -> dict[str, Any]:
    ref = kv.numerator_pair("G", "P", 2, _q(4))
    require(numerator_pair_alpha("G", "P", 2, _q(4), _q(1)) == ref * (A ** 4) * (c ** 3), "pair formula at alpha = 1")
    al, de = _q(Fr(4, 7)), _q(Fr(13, 4))
    u_vec = kv.row("G", x)
    v_vec = kv.mm([kv.row("P", y)], kv.J(2))[0]
    hx = kv.htype("G", x)
    hy = kv.htype("P", y)
    mat = [
        [
            (de * H[i][k] - (1 + al) * D * int(i == k == 0)) * (D * (hx ** 2) * (hy ** 2))
            + u_vec[i].bar() * u_vec[k] * (hy ** 2)
            + al * (v_vec[i].bar() * v_vec[k]) * (hx ** 2)
            for k in range(3)
        ]
        for i in range(3)
    ]
    lhs = kv.real(kv.det(mat))
    rhs = numerator_pair_alpha("G", "P", 2, de, al) * D * (hx ** 4) * (hy ** 4)
    require(lhs == rhs, "pair formula against assembled determinant")
    return {"status": "PASS", "checks": 2}


def _consistency_and_cover(p: int) -> None:
    dd = PD[p]
    alo, ahi = dd["alo"], dd["ahi"]
    require(Fr(3) < alo < ahi < 4, "a enclosure")
    bmax = 4 - alo
    q = dd["Q"]
    require(q[4] < 0 <= q[5] and q[2] + q[4] * bmax > 0, "Q increasing in gamma")
    if dd["beta0"] is not None:
        b0 = dd["beta0"]
        require(0 < b0 < 4 - ahi, "beta0 inside beta range")
        br = dd["beta1"] if dd["beta1"] is not None else bmax
        require(b0 < br <= bmax, "beta range of split pieces")
        if dd["beta1"] is not None:
            require(dd["beta1"] < 4 - ahi, "beta1 inside beta range")
        require(dd["g1"] > 0 and dd["g1"] + dd["g2"] * (br - b0) > 0, "g >= 0")
        require(gval(p, b0) - b0 < 0 and gval(p, br) - br <= 0, "g <= beta at ends")
        if dd["g2"] < 0:
            bs = b0 + (1 - dd["g1"]) / (2 * dd["g2"])
            if b0 < bs < br:
                require(gval(p, bs) - bs <= 0, "g <= beta at vertex")

    cols: dict[tuple[Fr, Fr], list[dict[str, Any]]] = {}
    for pc in pieces(p):
        cols.setdefault((pc["bL"], pc["bR"]), []).append(pc)
    ivs = sorted(cols)
    require(ivs[0][0] == alo and ivs[-1][1] == 4, "b-range of pieces")
    require(all(ivs[i][1] == ivs[i + 1][0] for i in range(len(ivs) - 1)), "b-intervals abut")
    for (bl, br), col in cols.items():
        require(all(pc["diag"] == (bl == alo) for pc in col), "diagonal flag")
        kinds = sorted((pc["clo"], pc["chi"], pc["region"]) for pc in col)
        if kinds == [("b", "4", "plus")]:
            require(dd["beta0"] is None or 4 - bl <= dd["beta0"], "plus column lies in beta <= beta0")
        elif kinds == [("b", "4", "minus")]:
            require(dd["beta1"] is not None and 4 - br >= dd["beta1"], "minus column lies in beta >= beta1")
        else:
            require(kinds == [("b", "g", "plus"), ("g", "4", "minus")], "split column")
            require(4 - br == dd["beta0"], "split column starts at beta0")
            require((dd["beta1"] is None and bl == alo) or 4 - bl == dd["beta1"], "split column ends at beta1/diag")


def canonical_structural_checks() -> dict[str, Any]:
    """Verify cyclotomic angle isolation, residue covers, piece partitions, multipliers, tr(SRC), and t_corner."""
    pair_alpha_checks()

    z_s, t_s = sp.symbols("z t")
    for p in (10, 11, 12, 13):
        phi = sp.Poly(sp.cyclotomic_poly(p, z_s), z_s)
        deg = phi.degree() // 2
        cs = sp.symbols(f"c0:{deg}")
        f_expr = t_s ** deg + sum(cs[i] * (t_s ** i) for i in range(deg))
        eqs = sp.Poly(sp.expand((z_s ** deg) * f_expr.subs(t_s, 2 + z_s + 1 / z_s) - phi.as_expr()), z_s).all_coeffs()
        f_poly = sp.Poly(f_expr.subs(sp.solve(eqs, cs, dict=True)[0]), t_s)
        require(sp.expand((z_s ** deg) * f_poly.as_expr().subs(t_s, 2 + z_s + 1 / z_s) - phi.as_expr()) == 0, "cyclotomic id")
        lo = sp.Rational(PD[p]["alo"].numerator, PD[p]["alo"].denominator)
        hi = sp.Rational(PD[p]["ahi"].numerator, PD[p]["ahi"].denominator)
        require(f_poly.eval(lo) != 0 and f_poly.eval(hi) != 0 and f_poly.count_roots(lo, hi) == 1 and f_poly.count_roots(hi, sp.oo) == 0, f"angle isolation p={p}")
        same = list(range(2, p // 2 + 1))
        mixed = list(range(2, (p + 1) // 2 + 1))
        require({j % p for j in same} | {(-j) % p for j in same} == set(range(p)) - {0, 1, p - 1}, "same-chain residues")
        require({j % p for j in mixed} | {(1 - j) % p for j in mixed} == set(range(p)) - {0, 1}, "mixed residues")
        _consistency_and_cover(p)

        require(4 - PD[p]["alo"] < 1, "first-point coefficients")
        for region in ("plus", "minus"):
            if (p, region) not in CYC:
                continue
            m = mult_canonical(p, region)
            for key, val in m.items():
                if key == "cyclic":
                    continue
                if len(val) == 2:
                    require(val[0] > 0 and val[1] > 0, f"far multipliers {key}")
                else:
                    al, lam, de = val
                    require(al > 0 and de > 0, f"short/mixed multipliers {key}")
                    if lam is not None:
                        require(lam >= 0, f"target coefficient {key}")
                        if key.startswith("short"):
                            require(1 + al - lam >= 0, f"inverted target coefficient {key}")

    # Trace of S*R*C identity
    bm = kv.mm(kv.mm(kv.Snum, kv.R2), kv.C)
    tr_b = sum((bm[i][i] for i in range(3)), kv.E())
    diff = tr_b - (kv.s * D + kv.E(D * (3 - A - b - c)))
    require(not (diff.a or diff.b), "trace of SRC identity")

    # F13 corner kernel Y-divisibility and forced multiplier lemma (t_corner)
    num_c, _ = prepared_weighted("WGG2_10", check=True)
    z_y0 = num_c.compose(Y, 0)
    _q_c, r_c = num_c.div(R(Y))
    require(not z_y0 and not r_c, "WGG2_10 not divisible by Y at corner")
    a0 = _q(Fr(30891, 8192))
    c0 = _q(4 - Fr(1, 50))
    for b1_p, m1_p in ((Fr(1), Fr(21, 10)), (Fr(1), Fr(19, 10)), (Fr(11, 10), Fr(2)), (Fr(9, 10), Fr(2))):
        n2 = numerator_weighted("G", "G", 2, Fr(1), b1_p, m1_p).compose(x, 1).compose(y, 0).compose(Y, 0)
        val = n2.compose(A, a0).compose(b, a0).compose(c, c0)
        require(Fr(str(val.coeff(1))) < 0, f"t_corner forced-multiplier perturbation {(b1_p, m1_p)} not negative")

    return {"status": "PASS", "orders": [10, 11, 12, 13], "t_corner": "VERIFIED"}
