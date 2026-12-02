"""Unified exact symbolic Coxeter matrix & Hermitian kernel engine for Pillar 1.

Constructs the reflection generators S, R, C, the Hermitian form H, the cyclic rotation
T = R*C, chain covectors row(typ, z), low-rank determinant numerators, and exact structural
identities over Q[a, b, c, Y, x, y, d][s] / (s^2 - L*s + a*b*c).
"""
from __future__ import annotations

from functools import lru_cache, reduce
from itertools import permutations
from math import comb, gcd, lcm
from typing import Any

import sympy as sp
from sympy.polys.domains import QQ
from sympy.polys.rings import ring


def require(ok: bool, msg: str = "derivation check failed") -> None:
    if not ok:
        raise ArithmeticError(msg)


R, A, b, c, Y, x, y, d = ring("a,b,c,Y,x,y,d", QQ)
D = A * c
L = c + A * b - 4 - Y
P = A * b * c

AXES = (0, 1, 2, 4, 5)
HSTAR = QQ(177, 50)
FAR_THRESHOLDS = {
    "GG2": QQ(2),
    "PP2": QQ(2),
    "GG3": QQ(3),
    "PP3": QQ(3),
    "GG4": QQ(17, 5),
    "PP4": QQ(17, 5),
    "GP2": QQ(1),
    "GP3": QQ(13, 5),
    "GP4": QQ(81, 25),
    "GP5": QQ(353, 100),
}
SHORT_PARTS = ("first", "lo", "hi")
MIXED_DATA = (
    ("LL", 1, 4, QQ(3, 2)),
    ("LH", 2, 3, 2),
    ("HL", 1, 1, 2),
    ("HH", 2, 0, 2),
)


class E:
    """Element a + b*s of R[s] / (s^2 - L*s + a*b*c), with conjugation bar(s) = L - s."""

    __slots__ = ("a", "b")

    def __init__(self, a_val: Any = 0, b_val: Any = 0) -> None:
        self.a = R(a_val)
        self.b = R(b_val)

    def __add__(self, q: Any) -> E:
        q_e = q if isinstance(q, E) else E(q)
        return E(self.a + q_e.a, self.b + q_e.b)

    __radd__ = __add__

    def __neg__(self) -> E:
        return E(-self.a, -self.b)

    def __sub__(self, q: Any) -> E:
        return self + (-q)

    def __rsub__(self, q: Any) -> E:
        return E(q) + (-self)

    def __mul__(self, q: Any) -> E:
        q_e = q if isinstance(q, E) else E(q)
        return E(
            self.a * q_e.a - P * self.b * q_e.b,
            self.a * q_e.b + self.b * q_e.a + L * self.b * q_e.b,
        )

    __rmul__ = __mul__

    def bar(self) -> E:
        return E(self.a + L * self.b, -self.b)

    def divide(self, p: Any) -> E:
        return E(self.a.exquo(p), self.b.exquo(p))


s = E(0, 1)
sb = s.bar()
Z = E()
I = [[E(int(i == j)) for j in range(3)] for i in range(3)]
Snum = [[E(D), E(-D), sb], [Z, E(-D), Z], [Z, Z, E(-D)]]
R2 = [[E(-1), Z, Z], [E(-c), E(1), E(-1)], [Z, Z, E(-1)]]
C = [[E(-1), Z, Z], [Z, E(-1), Z], [s, E(-A), E(1)]]
H = [[E(2 * D), E(-D), sb], [E(-D), E(2 * A), E(-A)], [s, E(-A), E(2)]]


def mm(u_mat: list[list[E]], v_mat: list[list[E]]) -> list[list[E]]:
    return [
        [sum((u_mat[i][k] * v_mat[k][j] for k in range(len(v_mat))), E()) for j in range(len(v_mat[0]))]
        for i in range(len(u_mat))
    ]


def mp(u_mat: list[list[E]], n: int) -> list[list[E]]:
    out = I
    for _ in range(n):
        out = mm(out, u_mat)
    return out


def det(mat: list[list[E]]) -> E:
    ans = E()
    n = len(mat)
    for pp in permutations(range(n)):
        sign = (-1) ** sum(pp[i] > pp[j] for i in range(n) for j in range(i + 1, n))
        term = E(sign)
        for i, j in enumerate(pp):
            term = term * mat[i][j]
        ans += term
    return ans


def adj(mat: list[list[E]]) -> list[list[E]]:
    n = len(mat)
    return [
        [
            ((-1) ** (i + j))
            * det([[mat[k][l_i] for l_i in range(n) if l_i != i] for k in range(n) if k != j])
            for j in range(n)
        ]
        for i in range(n)
    ]


def real(q: E) -> Any:
    require(not q.b, "nonzero imaginary coefficient")
    return q.a


def herm(mat: list[list[E]], vec: list[E]) -> E:
    n = len(vec)
    return sum((vec[i].bar() * mat[i][j] * vec[j] for i in range(n) for j in range(n)), E())


def cross(u_vec: list[E], v_vec: list[E]) -> list[E]:
    return [
        u_vec[1] * v_vec[2] - u_vec[2] * v_vec[1],
        u_vec[2] * v_vec[0] - u_vec[0] * v_vec[2],
        u_vec[0] * v_vec[1] - u_vec[1] * v_vec[0],
    ]


def outer(u_vec: list[E]) -> list[list[E]]:
    return [[v.bar() * w for w in u_vec] for v in u_vec]


def star(mat: list[list[E]]) -> list[list[E]]:
    return [[mat[j][i].bar() for j in range(len(mat))] for i in range(len(mat[0]))]


def scale(mat: list[list[E]], factor: Any) -> list[list[E]]:
    return [[factor * z for z in r_row] for r_row in mat]


def sub(m1: list[list[E]], m2: list[list[E]]) -> list[list[E]]:
    return [[v - w for v, w in zip(r1, r2)] for r1, r2 in zip(m1, m2)]


def compose(mat: list[list[E]], var: Any, value: Any) -> list[list[E]]:
    return [[E(z.a.compose(var, value), z.b.compose(var, value)) for z in r_row] for r_row in mat]


def h(k_var: Any, z_var: Any) -> Any:
    return 1 - k_var * z_var + k_var * z_var * z_var


def row(typ: str, z_var: Any) -> list[E]:
    if typ == "G":
        return [E(D * (1 - c * z_var * z_var)), E(D * (2 * z_var - 1)), sb - D * z_var]
    if typ == "P":
        return [E(D * (1 - b * z_var * z_var)), A * sb * z_var - D, sb * (1 - 2 * z_var)]
    raise ValueError(typ)


def htype(typ: str, z_var: Any) -> Any:
    return h(c if typ == "G" else b, z_var)


def reflection(typ: str, z_var: Any) -> list[list[E]]:
    polar = [E(1), E(c * z_var), E()] if typ == "G" else [E(1), E(), -s * z_var]
    n_mat = mm(mm([[v] for v in polar], [[v.bar() for v in polar]]), H)
    return sub(n_mat, scale(I, D * htype(typ, z_var)))


T = mm(R2, C)
Ti = mm(C, R2)


@lru_cache(None)
def J(j: int) -> list[list[E]]:
    return mp(Ti, j) if j >= 0 else mp(T, -j)


r0 = Snum[0]
rstar = {"G": mm([r0], C)[0], "P": mm([r0], R2)[0]}


def lowrank(q_mat: list[list[E]], u_vec: list[E], v_vec: list[E], hx: Any, hy: Any) -> Any:
    qa = adj(q_mat)
    linear = herm(qa, [z.bar() for z in u_vec]) * (hy ** 2) + herm(qa, [z.bar() for z in v_vec]) * (hx ** 2)
    raw = real(det(q_mat)) * (D ** 2) * (hx ** 2) * (hy ** 2) + real(linear) * D + real(herm(q_mat, cross(u_vec, v_vec)))
    return raw.exquo((A ** 4) * (c ** 3))


def numerator_pair(typ1: str, typ2: str, j: int, coef: Any, transform: list[list[E]] | None = None) -> Any:
    u_vec = row(typ1, x)
    vv = row(typ2, y)
    v_vec = mm([vv], J(j) if transform is None else transform)[0]
    hx = htype(typ1, x)
    hy = htype(typ2, y)
    q_mat = [[coef * H[i][k] - 2 * D * int(i == k == 0) for k in range(3)] for i in range(3)]
    return lowrank(q_mat, u_vec, v_vec, hx, hy)


def cancel_known(num: Any, den: Any, factors: list[Any]) -> tuple[Any, Any]:
    for fac in factors:
        while True:
            qd, rd = den.div(fac)
            if rd:
                break
            qn, rn = num.div(fac)
            if rn:
                break
            num, den = qn, qd
    return num, den


def shortnums(typ: str, alpha: Any, lam: Any, dc: Any) -> list[tuple[Any, Any]]:
    hx = htype(typ, x)
    u_vec = row(typ, x)
    r_vec = rstar[typ]
    base = [
        [
            r_vec[i].bar() * r_vec[j]
            - lam * r0[i].bar() * r0[j]
            + dc * A * c * c * H[i][j]
            + int(i == j == 0) * (lam - 1 - alpha) * (D ** 2)
            for j in range(3)
        ]
        for i in range(3)
    ]
    out = []
    for ix in [(1,), (1, 2), (0, 1, 2)]:
        sub_m = [[base[i][j] for j in ix] for i in ix]
        a_vec = [u_vec[i].bar() for i in ix]
        num = real((hx ** 2) * det(sub_m) + alpha * herm(adj(sub_m), a_vec))
        den = (D ** (2 * len(ix))) * (hx ** 2)
        num, den = cancel_known(num, den, [c, hx])
        out.append((num, den))
    return out


def mixednums(alpha: Any, lam: Any, dc: Any) -> list[tuple[Any, Any]]:
    hx = h(c, x)
    hy = h(b, y)
    u_vec = row("G", x)
    v_vec = row("P", y)
    base = [
        [
            (-lam) * r0[i].bar() * r0[j]
            + dc * A * c * c * H[i][j]
            + int(i == j == 0) * (lam - 1 - alpha) * (D ** 2)
            for j in range(3)
        ]
        for i in range(3)
    ]
    out = []
    for ix in [(1,), (1, 2), (0, 1, 2)]:
        sub_m = [[base[i][j] for j in ix] for i in ix]
        uu = [u_vec[i] for i in ix]
        vv = [v_vec[i] for i in ix]
        linear = (
            alpha * herm(adj(sub_m), [z.bar() for z in uu]) * (hy ** 2)
            + herm(adj(sub_m), [z.bar() for z in vv]) * (hx ** 2)
        )
        num = real(det(sub_m)) * (hx ** 2) * (hy ** 2) + real(linear)
        if len(ix) == 2:
            z_det = uu[0] * vv[1] - uu[1] * vv[0]
            num += alpha * real(z_det.bar() * z_det)
        if len(ix) == 3:
            num += alpha * real(herm(sub_m, cross(uu, vv)))
        den = (D ** (2 * len(ix))) * (hx ** 2) * (hy ** 2)
        num, den = cancel_known(num, den, [c, hx, hy])
        out.append((num, den))
    return out


def strip_positive_monomial(num: Any) -> tuple[Any, tuple[int, int, int]]:
    if not num:
        return num, (0, 0, 0)
    ex = tuple(min(m[i] for m in num) for i in range(3))
    return num.exquo((A ** ex[0]) * (b ** ex[1]) * (c ** ex[2])), ex


def coordinate(spec: tuple[str, str] | None) -> tuple[Any, Any] | None:
    if spec is None:
        return None
    typ, part = spec
    k_var = c if typ == "G" else b
    if part == "first":
        return R.one, k_var
    if part == "lo":
        return 2 + (k_var - 3) * x, 2 * (k_var - 1)
    if part == "hi":
        return k_var + (k_var - 2) * x, 2 * k_var
    if part == "nonzero":
        return 1 + (k_var - 1) * x, k_var
    if part == "internal":
        return 1 + (k_var - 2) * x, k_var
    raise ValueError(spec)


def rational_sub(num: Any, var: Any, spec: tuple[str, str] | None) -> Any:
    if spec is None:
        return num
    coord = coordinate(spec)
    require(coord is not None, "invalid coordinate spec")
    ne, de = coord
    if var != x:
        ne = ne.compose(x, var)
        de = de.compose(x, var)
    degree = num.degree(var)
    ii = R.gens.index(var)
    terms: dict[int, dict[tuple[int, ...], Any]] = {}
    for m, cf in num.items():
        e = m[ii]
        mm_l = list(m)
        mm_l[ii] = 0
        terms.setdefault(e, {})[tuple(mm_l)] = cf
    out = R.zero
    for e, cf in terms.items():
        out += R.from_dict(cf) * (ne ** e) * (de ** (degree - e))
    return out


# ---------------------------------------------------------------------------
# Primitive integer chart transformations (used by small_orders_3_9)
# ---------------------------------------------------------------------------

def primitive_terms(terms: list[list[int]]) -> list[list[int]]:
    if not terms:
        return terms
    g = reduce(gcd, (abs(t[-1]) for t in terms))
    if g > 1:
        return [t[:-1] + [t[-1] // g] for t in terms]
    return terms


def primitive(p: dict[tuple[int, ...], Any]) -> dict[tuple[int, ...], int]:
    require(all(int(cf) == cf for cf in p.values()), "noninteger normalization input")
    cleaned = {m: int(cf) for m, cf in p.items() if cf}
    if not cleaned:
        return {}
    g = reduce(gcd, (abs(cf) for cf in cleaned.values()))
    return {m: cf // g for m, cf in cleaned.items()} if g > 1 else cleaned


def integerize(p: dict[tuple[int, ...], Any]) -> dict[tuple[int, ...], int]:
    den = 1
    for cf in p.values():
        den = lcm(den, int(cf.denominator))
    return primitive({m: int(cf * den) for m, cf in p.items()})


@lru_cache(None)
def _affine_weights(e: int, n: int, lo_num: int, span_num: int, den: int) -> list[tuple[int, int]]:
    return [
        (j, comb(e, j) * (lo_num ** (e - j)) * (span_num ** j) * (den ** (n - e)))
        for j in range(e + 1)
    ]


def iaffine(p: dict[tuple[int, ...], int], axis: int, lo: Any, hi: Any) -> dict[tuple[int, ...], int]:
    lo_q = QQ(lo)
    hi_q = QQ(hi)
    if lo_q == 0 and hi_q == 1:
        return p.copy()
    n = max(m[axis] for m in p) if p else 0
    den = lcm(int(lo_q.denominator), int(hi_q.denominator))
    lo_num = int(lo_q * den)
    span_num = int((hi_q - lo_q) * den)
    require(den > 0 and span_num >= 0, "positive affine scaling")
    out: dict[tuple[int, ...], int] = {}
    for m, cf in p.items():
        for j, fac in _affine_weights(m[axis], n, lo_num, span_num, den):
            if not fac:
                continue
            mm_l = list(m)
            mm_l[axis] = j
            key = tuple(mm_l)
            out[key] = out.get(key, 0) + cf * fac
    return primitive(out)


@lru_cache(None)
def _c_weights(e: int) -> list[tuple[int, int, int]]:
    return [
        (j, e - j + k, comb(e, j) * comb(j, k) * (4 ** (j - k)) * ((-1) ** k))
        for j in range(e + 1)
        for k in range(j + 1)
    ]


def c_to_ordered(p: dict[tuple[int, ...], int]) -> dict[tuple[int, ...], int]:
    out: dict[tuple[int, ...], int] = {}
    for m, cf in p.items():
        for j, extra, fac in _c_weights(m[2]):
            mm_l = list(m)
            mm_l[1] += extra
            mm_l[2] = j
            key = tuple(mm_l)
            out[key] = out.get(key, 0) + cf * fac
    return primitive(out)


@lru_cache(None)
def _diagonal_weights(e: int, n: int, lo_num: int, den: int) -> list[tuple[int, int, int]]:
    return [
        (j, k, comb(e, j) * comb(j, k) * (lo_num ** (e - k)) * ((-1) ** (j - k)) * (den ** (n - e + k)))
        for j in range(e + 1)
        for k in range(j + 1)
    ]


def a_to_diagonal(p: dict[tuple[int, ...], int], lo: Any) -> dict[tuple[int, ...], int]:
    lo_q = QQ(lo)
    lo_num = int(lo_q.numerator)
    den = int(lo_q.denominator)
    n = max(m[0] for m in p)
    out: dict[tuple[int, ...], int] = {}
    for m, cf in p.items():
        for j, k, fac in _diagonal_weights(m[0], n, lo_num, den):
            if not fac:
                continue
            mm_l = list(m)
            mm_l[0] = j
            mm_l[1] += k
            key = tuple(mm_l)
            out[key] = out.get(key, 0) + cf * fac
    return primitive(out)


def icube(p: dict[tuple[int, ...], Any], lo: Any, hi: Any, chart: str) -> dict[tuple[int, ...], int]:
    cur = integerize(p)
    cur = c_to_ordered(cur)
    if chart == "diagonal":
        cur = a_to_diagonal(cur, lo)
        cur = iaffine(cur, 1, lo, hi)
    elif chart == "upper":
        cur = iaffine(cur, 1, hi, 4)
        cur = iaffine(cur, 0, lo, hi)
    elif chart == "low":
        cur = iaffine(cur, 1, 3, 4)
        cur = iaffine(cur, 0, lo, hi)
    else:
        raise ValueError(chart)
    return cur


# ---------------------------------------------------------------------------
# Small-order (3..9) & symmetric outer obligation builders
# ---------------------------------------------------------------------------

def normalize_mean(typ: str) -> tuple[Any, Any]:
    """Rebuild the two radical-elimination polynomials on nonzero coordinates (small_orders_3_9)."""
    k_var = c if typ == "G" else b

    def nrow(z_var: Any) -> tuple[list[E], Any]:
        n_v = 1 + (k_var - 1) * z_var
        hk = n_v * n_v - k_var * n_v + k_var
        if typ == "G":
            return [E(D * (c - n_v * n_v)), E(D * (2 * n_v - c)), c * sb - D * n_v], hk
        return [E(D * (b - n_v * n_v)), A * sb * n_v - b * D, sb * (b - 2 * n_v)], hk

    u_vec, hx = nrow(x)
    v_vec, hy = nrow(y)
    v_vec = mm([v_vec], C if typ == "G" else R2)[0]
    q_mat = [[d * H[i][j] - 2 * D * int(i == j == 0) for j in range(3)] for i in range(3)]
    num = lowrank(q_mat, u_vec, v_vec, hx, hy)
    require(num.degree(d) == 3, "mean determinant multiplier degree")
    co = {j: R.from_dict({m[:-1] + (0,): cf for m, cf in num.items() if m[-1] == j}) for j in range(4)}
    require(sum((co[j] * (d ** j) for j in range(4)), R.zero) == num, "mean coefficient exhaustion")
    require(not co[2], "mean quadratic term must vanish")
    z_pol = -co[0] / 2
    b_pol = (k_var * co[1] * hx * hy + 4 * (k_var ** 3) * co[3]).exquo(hx * hy)
    wedge = cross(u_vec, v_vec)[0]
    require(z_pol * (A ** 3) * (c ** 2) == real(wedge.bar() * wedge), "mean constant-term squared norm")
    ex = tuple(min(min(m[i] for m in b_pol), min(m[i] for m in z_pol)) for i in range(3))
    fac = (A ** ex[0]) * (b ** ex[1]) * (c ** ex[2])
    b_pol = b_pol.exquo(fac)
    z_pol = z_pol.exquo(fac)
    j_pol = b_pol ** 2 - (z_pol ** 2) * hx * hy
    require(k_var * co[1] * hx * hy + 4 * (k_var ** 3) * co[3] == fac * b_pol * hx * hy, "mean exact cancellation")
    require(-co[0] == 2 * fac * z_pol, "mean common positive normalization")
    return b_pol, j_pol


def build_small_order_obligations() -> list[tuple[str, Any, tuple[str, str] | None, tuple[str, str] | None, bool]]:
    """Build all 45 base scalar obligations for small_orders_3_9 (yielding 129 chart obligations)."""
    items: list[tuple[str, Any, tuple[str, str] | None, tuple[str, str] | None, bool]] = []
    for typ in ("G", "P"):
        for part in SHORT_PARTS:
            if part == "first":
                alpha, lam, delta = R.one, (c + 1 - b if typ == "G" else b + 1 - c), R.one
            else:
                alpha, lam, delta = R(QQ(1, 2)), R.zero, R(QQ(3, 4) if part == "lo" else QQ(1, 2))
            for i, (num, den) in enumerate(shortnums(typ, alpha, lam, delta)):
                require(bool(den), "zero short-minor denominator")
                items.append((f"short{typ}{part}{i}", num, (typ, part), None, i == 1))
    for name, alpha, lam, delta in MIXED_DATA:
        for i, (num, den) in enumerate(mixednums(R(alpha), R(lam), R(delta))):
            require(bool(den), "zero mixed-minor denominator")
            items.append((
                f"mix{name}{i}",
                num,
                ("G", "lo" if name[0] == "L" else "hi"),
                ("P", "lo" if name[1] == "L" else "hi"),
                i == 1,
            ))
    cyclic = numerator_pair("G", "G", -1, QQ(1, 3)).compose(x, 0).compose(y, 0)
    require(all(m[4] == m[5] == m[6] == 0 for m in cyclic), "unused variable in cyclic determinant")
    require(cyclic.degree(Y) == 2, "cyclic determinant Y degree")
    items.append(("cyclic", cyclic, None, None, True))
    for name in ("GG2", "GG3", "GG4", "PP2", "PP3", "PP4", "GP2", "GP3", "GP4", "GP5"):
        typ = name[:2]
        j_off = int(name[2])
        coef = 4 if name == "GP2" else 2
        num = numerator_pair(typ[0], typ[1], j_off, coef)
        items.append((name, num, None, ("P", "internal") if typ == "GP" else None, False))
    for typ in ("G", "P"):
        b_pol, j_pol = normalize_mean(typ)
        items.append((f"normmean{typ}B", b_pol, None, None, True))
        items.append((f"normmean{typ}J", j_pol, None, None, False))
    require(len(items) == 45 and len({it[0] for it in items}) == 45, "scalar catalogue cardinality")
    return items


def derive_small_orders_3_9() -> dict[str, dict[str, Any]]:
    """Re-derive all 129 exact chart obligations of small_orders_3_9 directly from S, R, C, H."""
    out: dict[str, dict[str, Any]] = {}
    for name, num, xspec, yspec, strict in build_small_order_obligations():
        num, _ = strip_positive_monomial(num)
        num = rational_sub(num, x, xspec)
        num = rational_sub(num, y, yspec)
        num, _ = strip_positive_monomial(num)
        require(not any(m[6] for m in num), f"dummy multiplier in {name}")
        ell = FAR_THRESHOLDS.get(name, QQ(1))
        charts = (["low"] if ell < 3 else []) + ["diagonal", "upper"]
        for chart in charts:
            lo, hi = (ell, QQ(3)) if chart == "low" else (max(ell, QQ(3)), HSTAR)
            poly = icube(dict(num), lo, hi, chart)
            key = f"{name}_{chart}"
            excluded_upper = [2] if chart == "diagonal" else [1, 2]
            deg_spatial = [max((m[ax] for m in poly), default=0) for ax in AXES]
            shape = [dg + 1 for dg in deg_spatial]
            by_k: dict[int, list[list[int]]] = {}
            for m, cf in sorted(poly.items()):
                iv = int(cf)
                if iv != 0:
                    k_y = int(m[3])
                    by_k.setdefault(k_y, []).append([int(m[ax]) for ax in AXES] + [iv])
            slices = [
                {"k": k_y, "shape": shape, "terms": primitive_terms(by_k[k_y])}
                for k_y in sorted(by_k)
            ]
            out[key] = {
                "d": 5,
                "domain": "cube",
                "ring": "Z",
                "strict": bool(strict),
                "excluded_upper": excluded_upper,
                "excluded_lower": [],
                "slices": slices,
            }
    require(len(out) == 129, f"expected 129 small_orders_3_9 obligations, got {len(out)}")
    return out


def near_outer_obligations() -> list[tuple[str, Any, bool]]:
    """Build the 31 near scalar obligations used on symmetric outer domains D_14..D_18."""
    rows: list[tuple[str, Any, bool]] = []
    for typ in ("G", "P"):
        for part in ("first", "lo", "hi"):
            if part == "first":
                alpha, lam, delta = R.one, (c + 1 - b if typ == "G" else b + 1 - c), R.one
            else:
                alpha, lam, delta = R(QQ(1, 2)), R.zero, R(QQ(3, 4))
            for i, (num, den) in enumerate(shortnums(typ, alpha, lam, delta)):
                require(bool(den), "zero short denominator")
                num = rational_sub(num, x, (typ, part))
                rows.append((f"short_{typ}_{part}_{i}", num, i == 1))
    for tag, alpha, lam, delta in (("LL", 1, 4, QQ(3, 2)), ("LH", 2, 3, 2), ("HL", 1, 1, 2), ("HH", 2, 0, 2)):
        for i, (num, den) in enumerate(mixednums(R(alpha), R(lam), R(delta))):
            require(bool(den), "zero mixed denominator")
            num = rational_sub(num, x, ("G", "lo" if tag[0] == "L" else "hi"))
            num = rational_sub(num, y, ("P", "lo" if tag[1] == "L" else "hi"))
            rows.append((f"mixed_{tag}_{i}", num, i == 1))
    cyc = numerator_pair("G", "G", -1, QQ(1)).compose(x, 0).compose(y, 0)
    rows.append(("cyclic_multiplier_one", cyc, True))
    require(len(rows) == 31, "near outer catalogue")
    return rows


def interpolation_data(radius: int) -> tuple[Any, Any, Any, list[list[E]]]:
    if radius == 2:
        den = A * (4 - A) + ((A - 2) ** 2) * d * d
        un = 2 * (A + (A - 2) * d)
        vn = 2 * (A - (A - 2) * d)
    elif radius == 3:
        den = (4 - A) * ((A - 1) ** 2) + A * ((A - 3) ** 2) * d * d
        un = 2 * (A - 1) * (A - 1 + (A - 3) * d)
        vn = 2 * (A - 1) * (A - 1 - (A - 3) * d)
    else:
        raise ValueError("supported radius is 2 or 3")
    require(A * un * vn == (un + vn) * (un + vn - den), "interpolation conic")
    j_mat = [[E(den - un - vn) * I[i][j] + un * Ti[i][j] + vn * T[i][j] for j in range(3)] for i in range(3)]
    return den, un, vn, j_mat


def far_polynomial(typ1: str, typ2: str, radius: int, coef: Any) -> Any:
    den, _un, _vn, j_mat = interpolation_data(radius)
    u_vec = row(typ1, x)
    v_vec = mm([row(typ2, y)], j_mat)[0]
    hx = htype(typ1, x)
    hy = den * htype(typ2, y)
    q_mat = [[coef * H[i][j] - 2 * D * int(i == j == 0) for j in range(3)] for i in range(3)]
    return lowrank(q_mat, u_vec, v_vec, hx, hy)


def mean_polynomials(typ: str) -> tuple[Any, Any]:
    k_var = c if typ == "G" else b
    eta = QQ(3, 2)

    def nrow(z_var: Any) -> tuple[list[E], Any]:
        n_v = 1 + (k_var - 1) * z_var
        hk = n_v * n_v - k_var * n_v + k_var
        if typ == "G":
            return [E(D * (c - n_v * n_v)), E(D * (2 * n_v - c)), k_var * sb - D * n_v], hk
        return [E(D * (b - n_v * n_v)), A * sb * n_v - b * D, sb * (b - 2 * n_v)], hk

    u_vec, hx = nrow(x)
    v_vec, hy = nrow(y)
    v_vec = mm([v_vec], C if typ == "G" else R2)[0]
    q_mat = [[d * H[i][j] - 2 * D * int(i == j == 0) for j in range(3)] for i in range(3)]
    num = lowrank(q_mat, u_vec, v_vec, hx, hy)
    co = {j: R.from_dict({mon[:-1] + (0,): cf for mon, cf in num.items() if mon[-1] == j}) for j in range(4)}
    require(sum((co[j] * (d ** j) for j in range(4)), R.zero) == num, "mean coefficient exhaustion")
    require(not co[2], "mean quadratic coefficient")
    z_pol = -co[0] / 2
    require((A ** 3) * (c ** 2) * z_pol == real(cross(u_vec, v_vec)[0].bar() * cross(u_vec, v_vec)[0]), "mean squared norm")
    b_pol = (k_var * co[1] * hx * hy + (eta ** 2) * (k_var ** 3) * co[3]).exquo(hx * hy)
    ex = tuple(min(min(mon[i] for mon in b_pol), min(mon[i] for mon in z_pol)) for i in range(3))
    fac = (A ** ex[0]) * (b ** ex[1]) * (c ** ex[2])
    b_pol = b_pol.exquo(fac)
    z_pol = z_pol.exquo(fac)
    require(k_var * co[1] * hx * hy + (eta ** 2) * (k_var ** 3) * co[3] == fac * b_pol * hx * hy, "mean radical cancellation")
    j_pol = (eta ** 2) * (b_pol ** 2) - 4 * (z_pol ** 2) * hx * hy
    return b_pol, j_pol


# ---------------------------------------------------------------------------
# Exact domain-free structural identities (74 + rank-two + 9 interpolation)
# ---------------------------------------------------------------------------

def structural_checks() -> dict[str, Any]:
    checks: list[str] = []

    def eq(name: str, lhs: Any, rhs: Any) -> None:
        v = lhs - rhs
        ok = (not (v.a or v.b)) if isinstance(v, E) else (not v)
        require(ok, f"identity {name}")
        checks.append(name)

    def eqm(name: str, m1: list[list[E]], m2: list[list[E]]) -> None:
        require(len(m1) == len(m2) and len(m1[0]) == len(m2[0]), f"shape {name}")
        for r1, r2 in zip(m1, m2):
            for u_v, v_v in zip(r1, r2):
                z_v = u_v - v_v
                require(not (z_v.a or z_v.b), f"matrix identity {name}")
        checks.append(name)

    delta = 2 * A + 2 * b + c - A * b - 4 + Y
    eq("det H", det(H), -(A ** 2) * c * delta)
    eq("H23 determinant", det([[H[i][j] for j in (1, 2)] for i in (1, 2)]), A * (4 - A))
    o_vec = [E(4 - A), 2 * c - s, D - 2 * s]
    eqm("center covector", mm(H, [[v] for v in o_vec]), [[E(-D * delta)], [E()], [E()]])
    eq("center norm", herm(H, o_vec), -D * (4 - A) * delta)
    for name, mat, den in [("S", Snum, D), ("R", R2, R.one), ("C", C, R.one)]:
        eqm(f"{name} involution", mm(mat, mat), scale(I, den ** 2))
        eqm(f"{name} unitarity", mm(mm(star(mat), H), mat), scale(H, den ** 2))
        eq(f"{name} determinant", det(mat), den ** 3)
    for name, mat in [("R", R2), ("C", C)]:
        eqm(f"{name} fixes projective center", mm(mat, [[v] for v in o_vec]), [[-v] for v in o_vec])
    eqm("T inverse", mm(T, Ti), I)
    eqm("R reverses T", mm(mm(R2, T), R2), Ti)
    eqm("C reverses T", mm(mm(C, T), C), Ti)
    for name, mat, mrev, den, k_var in [
        ("RC", T, Ti, R.one, A),
        ("SR", mm(Snum, R2), mm(R2, Snum), D, c),
        ("SC", mm(Snum, C), mm(C, Snum), D, b),
    ]:
        eq(f"{name} trace", sum((mat[i][i] for i in range(3)), E()), den * (k_var - 1))
        eq(f"{name} inverse trace", sum((mrev[i][i] for i in range(3)), E()), den * (k_var - 1))
        eq(f"{name} determinant", det(mat), den ** 3)
        eqm(
            f"{name} characteristic identity",
            sub(sub(mp(mat, 3), scale(mp(mat, 2), den * (k_var - 1))), scale(I, den ** 3)),
            scale(mat, -(den ** 2) * (k_var - 1)),
        )
    for typ in ("G", "P"):
        n_mat = reflection(typ, x)
        hx = htype(typ, x)
        r_vec = row(typ, x)
        eqm(f"{typ} covector", [n_mat[0]], [r_vec])
        eqm(f"{typ} involution", mm(n_mat, n_mat), scale(I, (D ** 2) * (hx ** 2)))
        eqm(f"{typ} unitarity", mm(mm(star(n_mat), H), n_mat), scale(H, (D ** 2) * (hx ** 2)))
        eq(f"{typ} determinant", det(n_mat), (D ** 3) * (hx ** 3))
        eqm(f"{typ} initial reflection", compose(n_mat, x, 0), Snum)
        q_mat = R2 if typ == "G" else C
        k_var = c if typ == "G" else b
        eqm(f"{typ} reversal", mm(mm(q_mat, n_mat), q_mat), compose(n_mat, x, 1 - x))
        eqm(f"{typ} endpoint", compose(n_mat, x, 1), mm(mm(q_mat, Snum), q_mat))
        nrop = sum((r_vec[i] * o_vec[i] for i in range(3)), E())
        eq(
            f"{typ} center separation numerator",
            nrop.bar() * nrop - (D ** 2) * (hx ** 2) * o_vec[0].bar() * o_vec[0],
            (D ** 2) * delta * (2 * (4 - A) * hx + delta),
        )
        np_vec = [E(k_var * (1 - x)), E(c), E()] if typ == "G" else [E(k_var * (1 - x)), E(), -s]
        n_next = sub(mm(mm([[v] for v in np_vec], [[v.bar() for v in np_vec]]), H), scale(I, D * k_var * hx))
        eqm(f"{typ} recurrence", scale(mm(mm(Snum, q_mat), n_mat), k_var), scale(n_next, D))
        iv_vec = [E(k_var * x), E(c), E()] if typ == "G" else [E(k_var * x), E(), -s]
        n_inv = sub(mm(mm([[v] for v in iv_vec], [[v.bar() for v in iv_vec]]), H), scale(I, D * k_var * hx))
        eqm(f"{typ} inversion covector", scale(mm([r_vec], Snum), k_var), scale([n_inv[0]], -D))
        norm = 1 + (k_var - 1) * x
        if typ == "G":
            rn = [E(D * (c - norm * norm)), E(D * (2 * norm - c)), c * sb - D * norm]
        else:
            rn = [E(D * (b - norm * norm)), A * sb * norm - b * D, sb * (b - 2 * norm)]
        for i, ri in enumerate(r_vec):
            out = E()
            for ep, component in enumerate([ri.a, ri.b]):
                zsum = R.zero
                for mon, cf in component.items():
                    ex = mon[4]
                    mn = list(mon)
                    mn[4] = 0
                    zsum += R.from_dict({tuple(mn): cf}) * (norm ** ex) * (k_var ** (2 - ex))
                out += E(zsum, 0) if ep == 0 else E(0, zsum)
            eq(f"{typ} normalized row {i}", out, k_var * rn[i])

    zc = [A * c - 2 * sb, c * (2 * A - sb), E(A * c * (4 - c))]
    zb = [2 * c - sb, E(c * (4 - b)), c * (2 * A - s)]
    eq("c vertex norm", herm(H, zc), -(A ** 2) * (c ** 2) * (4 - c) * delta)
    eq("b vertex norm", herm(H, zb), -A * (c ** 2) * (4 - b) * delta)
    for name, mat, vec, den in [
        ("S on c vertex", Snum, zc, D),
        ("R on c vertex", R2, zc, R.one),
        ("S on b vertex", Snum, zb, D),
        ("C on b vertex", C, zb, R.one),
    ]:
        eqm(name, mm(mat, [[v] for v in vec]), [[-den * v] for v in vec])
    for typ, vec in [("G", zc), ("P", zb)]:
        rr = row(typ, x)
        hx = htype(typ, x)
        v_s = sum((rr[i] * vec[i] for i in range(3)), E())
        eq(f"{typ} mirror tie", v_s.bar() * v_s - (D ** 2) * (hx ** 2) * vec[0].bar() * vec[0], 0)
    rr_g = row("G", x)
    hx_g = h(c, x)
    v_g = sum((rr_g[i] * zb[i] for i in range(3)), E())
    eq("G cross vertex", v_g.bar() * v_g - (D ** 2) * (hx_g ** 2) * zb[0].bar() * zb[0], (D ** 2) * c * x * delta * ((4 * c - L) * hx_g + c * x * delta))
    rr_p = row("P", x)
    hx_p = h(b, x)
    v_p = sum((rr_p[i] * zc[i] for i in range(3)), E())
    eq("P cross vertex", v_p.bar() * v_p - (D ** 2) * (hx_p ** 2) * zc[0].bar() * zc[0], (D ** 2) * A * c * x * delta * ((4 * b - L) * hx_p + b * x * delta))
    for name, mat, den, target in [
        ("SRSC", mm(mm(mm(Snum, R2), Snum), C), D ** 2, 3 + Y + (c - A) * (b - 1)),
        ("RSRC", mm(mm(mm(R2, Snum), R2), C), D, 3 + Y + (c - b) * (A - 1)),
        ("CSCR", mm(mm(mm(C, Snum), C), R2), D, 3 + Y),
    ]:
        eq(f"{name} critical trace", sum((mat[i][i] for i in range(3)), E()), den * target)
    w_mat = mm(mm(mm(C, Snum), C), R2)
    wi_mat = mm(mm(mm(R2, C), Snum), C)
    eqm("critical inverse", mm(w_mat, wi_mat), scale(I, D ** 2))
    eq("critical inverse trace", sum((wi_mat[i][i] for i in range(3)), E()), D * (3 + Y))
    eq("critical determinant", det(w_mat), D ** 3)
    n0 = mp(sub(w_mat, scale(I, D)), 3)
    eqm("critical nilpotency at endpoint", compose(n0, Y, 0), scale(I, 0))
    rn_t = mm([r0], T)[0]
    qnum = [
        [r0[i].bar() * r0[j] + rn_t[i].bar() * rn_t[j] - 2 * (D ** 2) * int(i == j == 0) + D * QQ(1, 3) * H[i][j] for j in range(3)]
        for i in range(3)
    ]
    rg = mm([r0], R2)[0]
    rc = mm([r0], C)[0]
    endpoints = [
        [rg[i].bar() * rg[j] + rc[i].bar() * rc[j] - 2 * (D ** 2) * int(i == j == 0) + D * QQ(1, 3) * H[i][j] for j in range(3)]
        for i in range(3)
    ]
    eqm("common endpoint is cyclic congruence", mm(mm(star(C), qnum), C), endpoints)
    require(len(checks) == 74, f"expected 74 structural checks, got {len(checks)}")
    return {"status": "EXACT_STRUCTURAL_IDENTITIES_VERIFIED", "count": len(checks)}


def master_rank_two_identity() -> dict[str, Any]:
    names = [f"q{i}{j}" for i in range(3) for j in range(3)]
    names += [prefix + str(i) for prefix in ("a", "aa", "b", "bb") for i in range(3)]
    rr, *gens = ring(",".join(names), QQ)
    q_mat = [gens[3 * i:3 * i + 3] for i in range(3)]
    a_v, aa_v, b_v, bb_v = [gens[j:j + 3] for j in (9, 12, 15, 18)]

    def dd(mat: list[list[Any]]) -> Any:
        ans = rr.zero
        n = len(mat)
        for pp in permutations(range(n)):
            z_v = rr((-1) ** sum(pp[i] > pp[j] for i in range(n) for j in range(i + 1, n)))
            for i, j in enumerate(pp):
                z_v *= mat[i][j]
            ans += z_v
        return ans

    adjq = [
        [
            ((-1) ** (i + j)) * dd([[q_mat[k][l_i] for l_i in range(3) if l_i != i] for k in range(3) if k != j])
            for j in range(3)
        ]
        for i in range(3)
    ]
    m_mat = [[q_mat[i][j] + aa_v[i] * a_v[j] + bb_v[i] * b_v[j] for j in range(3)] for i in range(3)]
    ca, cb = cross(a_v, b_v), cross(aa_v, bb_v)
    rhs = dd(q_mat) + sum(
        (
            a_v[i] * adjq[i][j] * aa_v[j]
            + b_v[i] * adjq[i][j] * bb_v[j]
            + cb[i] * q_mat[i][j] * ca[j]
            for i in range(3)
            for j in range(3)
        ),
        rr.zero,
    )
    require(dd(m_mat) == rhs, "Universal rank-two determinant identity failed")
    return {"variables": 21, "status": "PASS"}


def uniform_structural_checks() -> dict[str, Any]:
    """Verify all 74 base structural identities + rank-two + 9 interpolation/endpoint identities."""
    result = structural_checks()
    result["rank_two"] = master_rank_two_identity()
    extra: list[str] = []

    def eqm(name: str, m1: list[list[E]], m2: list[list[E]]) -> None:
        require(
            all(not (m1[i][j] - m2[i][j]).a and not (m1[i][j] - m2[i][j]).b for i in range(len(m1)) for j in range(len(m1[0]))),
            name,
        )
        extra.append(name)

    for radius in (2, 3):
        den, un, vn, j_mat = interpolation_data(radius)
        jin = [[E(den - un - vn) * I[i][j] + vn * Ti[i][j] + un * T[i][j] for j in range(3)] for i in range(3)]
        eqm(f"interpolation inverse {radius}", mm(j_mat, jin), scale(I, den ** 2))
        eqm(f"interpolation H-unitarity {radius}", mm(mm(star(j_mat), H), j_mat), scale(H, den ** 2))
        want = mp(Ti, radius)
        j1 = compose(j_mat, d, 1)
        dd = den.compose(d, 1)
        eqm(f"positive endpoint T^-{radius}", j1, scale(want, dd))
        j0 = compose(j_mat, d, -1)
        eqm(f"negative endpoint T^{radius}", j0, scale(mp(T, radius), dd))
    cyc = numerator_pair("G", "G", -1, QQ(1)).compose(x, 0).compose(y, 0)
    require(cyc.compose(A, 4).compose(b, 4).compose(c, 4) == Y * (6 * Y - 5), "ideal improved cyclic numerator")
    rn_t = mm([r0], T)[0]
    qn = [
        [r0[i].bar() * r0[j] + rn_t[i].bar() * rn_t[j] - 2 * (D ** 2) * int(i == j == 0) + D * H[i][j] for j in range(3)]
        for i in range(3)
    ]
    rg = mm([r0], R2)[0]
    rc = mm([r0], C)[0]
    ee = [
        [rg[i].bar() * rg[j] + rc[i].bar() * rc[j] - 2 * (D ** 2) * int(i == j == 0) + D * H[i][j] for j in range(3)]
        for i in range(3)
    ]
    eqm("improved endpoint congruence", mm(mm(star(C), qn), C), ee)
    require(len(extra) == 9, f"expected 9 additional identities, got {len(extra)}")
    result["additional_identities"] = len(extra)
    return result


def angle_and_residue_checks() -> dict[str, Any]:
    z_s, t_s = sp.symbols("z t")
    data = {
        3: (t_s - 1, "1", "1"),
        4: (t_s - 2, "2", "2"),
        5: (t_s * t_s - 3 * t_s + 1, "13/5", "3"),
        6: (t_s - 3, "3", "3"),
        7: (t_s ** 3 - 5 * t_s * t_s + 6 * t_s - 1, "81/25", "13/4"),
        8: (t_s * t_s - 4 * t_s + 2, "17/5", "7/2"),
        9: (t_s ** 3 - 6 * t_s * t_s + 9 * t_s - 1, "353/100", "177/50"),
    }
    for p_ord, (ff, lo_s, hi_s) in data.items():
        f_p = sp.Poly(ff, t_s)
        lo_r, hi_r = sp.Rational(lo_s), sp.Rational(hi_s)
        require(
            sp.expand((z_s ** f_p.degree()) * ff.subs(t_s, 2 + z_s + 1 / z_s) - sp.cyclotomic_poly(p_ord, z_s)) == 0,
            f"angle cyclotomic identity {p_ord}",
        )
        if lo_r == hi_r:
            require(f_p.eval(lo_r) == 0 and f_p.degree() == 1, f"exact rational angle {p_ord}")
        else:
            require(
                f_p.count_roots(lo_r, hi_r) == 1 and f_p.count_roots(hi_r, sp.oo) == 0,
                f"selected largest angle root {p_ord}",
            )
        require(lo_r >= 1 and hi_r <= sp.Rational(177, 50), "common angle upper bound")
        same = list(range(2, p_ord // 2 + 1))
        mixed = list(range(2, (p_ord + 1) // 2 + 1))
        covered = {j % p_ord for j in same} | {(-j) % p_ord for j in same}
        require(covered == set(range(p_ord)) - {0, 1, p_ord - 1}, "same-chain residue coverage")
        covered_mix = {j % p_ord for j in mixed} | {(1 - j) % p_ord for j in mixed}
        require(covered_mix == set(range(p_ord)) - {0, 1}, "mixed residue coverage")
        for typ, jj in [("GG", same), ("PP", same), ("GP", mixed)]:
            for j_val in jj:
                require(QQ(lo_s) >= FAR_THRESHOLDS[f"{typ}{j_val}"], f"far angle bound {p_ord}")
    return {"status": "EXACT_ANGLE_AND_RESIDUE_COVER_VERIFIED", "orders": len(data)}
