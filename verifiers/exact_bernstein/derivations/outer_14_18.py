"""First-principles symbolic derivation engine for outer_14..18 and goldman_exclusion_14.

Reconstructs all 156 outer-region scalar obligations (39 per symmetric domain D_14, D_15,
D_16, D_18) and the Goldman-discriminant cusp-exclusion polynomial (-C_g / x^2 on D_14)
directly from the Coxeter matrices S, R, C, H.
"""
from __future__ import annotations

from fractions import Fraction as Fr
import math
from math import comb
from typing import Any

from flint import fmpz_mat
import numpy as np
import sympy as sp
from sympy.polys.domains import QQ

from . import kernels as kv
from .kernels import (
    A,
    R,
    b,
    c,
    far_polynomial,
    mean_polynomials,
    near_outer_obligations,
    numerator_pair,
    primitive_terms,
    rational_sub,
    require,
    strip_positive_monomial,
    y,
)

OUTER_SPECS: dict[str, tuple[Fr, tuple[Fr, Fr, Fr, Fr]]] = {
    "outer_14": (Fr(19, 5), (Fr(853, 1000), Fr(7, 6), Fr(79, 50), Fr(16, 15))),
    "outer_15": (Fr(153, 40), (Fr(43, 50), Fr(38, 25), Fr(161, 100), Fr(27, 25))),
    "outer_16": (Fr(96, 25), (Fr(69, 80), Fr(17, 10), Fr(27, 16), Fr(10, 9))),
    "outer_18": (Fr(31, 8), (Fr(43, 50), Fr(7, 4), Fr(7, 4), Fr(8, 7))),
}

AX_OUTER = (0, 1, 2, 4, 5, 6)  # a, b, c, x, y, d  (axis 3 is Y -> t)


def _qq(f: Fr) -> Any:
    return QQ(f.numerator, f.denominator)


def _affine_matrix(n: int, lo: Fr, w: Fr) -> fmpz_mat:
    q_den = math.lcm(lo.denominator, w.denominator)
    lo_n = int(lo * q_den)
    w_n = int(w * q_den)
    mat = fmpz_mat(n + 1, n + 1)
    for e in range(n + 1):
        for j in range(e + 1):
            mat[j, e] = comb(e, j) * (lo_n ** (e - j)) * (w_n ** j) * (q_den ** (n - e))
    return mat


def _apply_axis(t_arr: np.ndarray, ax: int, mat: fmpz_mat) -> np.ndarray:
    tm = np.moveaxis(t_arr, ax, 0)
    sh = tm.shape
    ncols = int(np.prod(sh[1:], dtype=np.int64)) if len(sh) > 1 else 1
    a_mat = fmpz_mat(sh[0], ncols, [int(v) for v in tm.reshape(-1)])
    b_mat = mat * a_mat
    out = np.array([int(v) for v in b_mat.entries()], dtype=object).reshape((mat.nrows(),) + sh[1:])
    return np.moveaxis(out, 0, ax)


def _outer_catalogue() -> dict[str, tuple[Any, bool, bool]]:
    rows = {n: (num, strict, False) for n, num, strict in near_outer_obligations()}
    for typ in ("G", "P"):
        rows[f"far_{typ}{typ}_all_centered_residues"] = (far_polynomial(typ, typ, 2, 3), False, True)
    rows["far_GP_radius_three"] = (rational_sub(far_polynomial("G", "P", 3, 2), y, ("P", "internal")), False, True)
    rows["far_GP_offset_two"] = (rational_sub(numerator_pair("G", "P", 2, 5), y, ("P", "internal")), False, False)
    for typ in ("G", "P"):
        b_pol, j_pol = mean_polynomials(typ)
        rows[f"mean_{typ}_positive_B"] = (b_pol, True, False)
        rows[f"mean_{typ}_squared_J"] = (j_pol, False, False)
    require(len(rows) == 39, f"expected 39 outer obligations, got {len(rows)}")
    return rows


def _prepare_outer_slices(num: Any, zeta: bool, lo: Fr, ylow_coeffs: tuple[Fr, Fr, Fr, Fr]) -> list[dict[str, Any]]:
    num, _ = strip_positive_monomial(num)
    y0, ka, kb, kc = ylow_coeffs
    yl = _qq(y0) - _qq(ka) * (4 - A) - _qq(kb) * (4 - b) + _qq(kc) * (4 - c)
    dy = max(m[3] for m in num.keys())
    q_list = [R.zero] * (dy + 1)
    for m, cf in num.items():
        mm = list(m)
        j = mm[3]
        mm[3] = 0
        q_list[j] = q_list[j] + R.from_dict({tuple(mm): cf})
    ylp = [R.one]
    for _ in range(dy):
        ylp.append(ylp[-1] * yl)
    n_list = [
        sum((comb(j, k_y) * q_list[j] * ylp[j - k_y] for j in range(k_y, dy + 1)), R.zero)
        for k_y in range(dy + 1)
    ]

    slices: list[dict[str, Any]] = []
    for k_y, nk in enumerate(n_list):
        if not nk:
            continue
        deg = [max(m[i] for m in nk.keys()) for i in AX_OUTER]
        den = 1
        for cf in nk.values():
            den = math.lcm(den, int(cf.denominator))
        t_arr = np.zeros([dg + 1 for dg in deg], dtype=object)
        for m, cf in nk.items():
            t_arr[tuple(m[i] for i in AX_OUTER)] = int(cf * den)
        for ax in range(3):
            t_arr = _apply_axis(t_arr, ax, _affine_matrix(deg[ax], lo, Fr(4) - lo))
        if zeta:
            t_arr = _apply_axis(t_arr, 5, _affine_matrix(deg[5], Fr(-1), Fr(2)))
        shape = [int(s) for s in t_arr.shape]
        terms: list[list[int]] = []
        for idx, val in np.ndenumerate(t_arr):
            iv = int(val)
            if iv != 0:
                terms.append([int(i) for i in idx] + [iv])
        if terms:
            slices.append({"k": k_y, "shape": shape, "terms": primitive_terms(terms)})
    return slices


def derive_outer_suite(suite: str) -> dict[str, dict[str, Any]]:
    """Derive all 39 exact obligations for one symmetric outer suite (outer_14..18)."""
    require(suite in OUTER_SPECS, f"unknown outer suite {suite}")
    lo, ylow_coeffs = OUTER_SPECS[suite]
    cat = _outer_catalogue()
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(cat):
        num, strict, zeta = cat[name]
        slices = _prepare_outer_slices(num, zeta, lo, ylow_coeffs)
        out[name] = {
            "d": 6,
            "domain": "ordered_3",
            "ring": "Z",
            "strict": bool(strict),
            "excluded_upper": [0, 1, 2],
            "excluded_lower": [],
            "slices": slices,
        }
    return out


def derive_goldman_exclusion_14() -> dict[str, dict[str, Any]]:
    """Derive the Goldman-discriminant cusp-exclusion polynomial -C_g / x^2 on D_14."""
    x_s, u_s, v_s = sp.symbols("X U V")
    xv = x_s / sp.Integer(5)
    yv = xv * u_s
    zv = yv * v_s
    a_v, b_v, c_v = 4 - xv, 4 - yv, 4 - zv
    h0 = a_v + b_v + c_v - 3
    l_v = c_v + a_v * b_v - 4
    nu = a_v * b_v * c_v - h0 * l_v + h0 ** 2
    cg = sp.expand(nu ** 2 + 12 * nu * (l_v - 2 * h0) - 4 * (l_v - 2 * h0) ** 3 + 18 * nu - 27)
    p_expr = sp.cancel(-cg / (xv ** 2))
    p_poly = sp.Poly(sp.expand(p_expr), x_s, u_s, v_s, domain="QQ")
    require(p_poly.degree(x_s) == 4 and p_poly.degree(u_s) == 4 and p_poly.degree(v_s) == 3, "C_g degree mismatch")

    den = 1
    for cf in p_poly.coeffs():
        den = math.lcm(den, int(cf.q))
    terms: list[list[int]] = []
    for (i, j, k), cf in sorted(p_poly.terms()):
        iv = int(cf * den)
        if iv != 0:
            terms.append([int(i), int(j), int(k), iv])
    terms = primitive_terms(terms)

    # Independent exact rational Bernstein sanity check on C_g / x^2
    raw = {(i, j, k): Fr(int(cf.p), int(cf.q)) for (i, j, k), cf in p_poly.terms()}
    bern: dict[tuple[int, int, int], Fr] = {}
    for i in range(5):
        for j in range(5):
            for k in range(4):
                s_val = Fr(0)
                for e0 in range(i + 1):
                    w0 = Fr(comb(i, e0), comb(4, e0))
                    for e1 in range(j + 1):
                        w1 = Fr(comb(j, e1), comb(4, e1))
                        for e2 in range(k + 1):
                            c0 = raw.get((e0, e1, e2), Fr(0))
                            if c0:
                                s_val += c0 * w0 * w1 * Fr(comb(k, e2), comb(3, e2))
                bern[(i, j, k)] = -s_val
    require(all(bern[(0, 0, k)] == 0 for k in range(4)), "C_g ideal face")
    require(bern[(0, 1, 0)] == Fr(-4), "C_g B(0,1,0)")
    require(all(bern[(1, 0, k)] == Fr(-1, 5) for k in range(4)), "C_g B(1,0,k)")
    require(bern[(2, 2, 1)] == Fr(-11767, 2700), "C_g B(2,2,1)")
    require(bern[(4, 4, 3)] == Fr(-28, 25), "C_g B(4,4,3)")
    require(max(bern[(i, j, k)] for i in range(1, 5) for j in range(5) for k in range(4)) == Fr(-1, 5), "C_g max")

    return {
        "neg_Cg_over_x2_D14": {
            "d": 3,
            "domain": "cube",
            "ring": "Z",
            "strict": True,
            "excluded_upper": [],
            "excluded_lower": [0],
            "slices": [{"k": 0, "shape": [5, 5, 4], "terms": terms}],
        }
    }
