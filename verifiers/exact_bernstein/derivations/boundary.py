"""First-principles symbolic derivation engine for the 6 low-q algebraic boundary families.

Handles all 6 boundary families (p, q) in {(3,3), (3,4), (4,4), (3,5), (4,5), (5,5)} natively
over Q (q <= 4) and Q(sqrt(5)) (q = 5), directly from the exact 3x3 Coxeter reflection matrices
R_1, R_2, R_3 and Hermitian form H:
  - Exhaustive nearest-row partition and coefficient sign validation
  - Exact Coxeter-word identities for all exact rows
  - Hermitian symmetry of all strict residual matrices
  - Full structural matrix, vertex-norm, midpoint, critical-trace, and scalar-positivity checks
  - Exact Coxeter K-coset incidence, dihedral templates, and Bron-Kerbosch maximal cliques
  - Exact derivation of all 2,108 cleared primitive Z and Z[sqrt(5)] Bernstein/orthant obligations
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
import math
import re
from typing import Any

import sympy as sp
from sympy.polys.domains import QQ
from sympy.polys.fields import field

from .kernels import require


def boundary_canonical_words(p: int, q: int) -> tuple[list[str], list[str]]:
    require(type(p) is int and type(q) is int and 3 <= p <= q, "require integer 3 <= p <= q")
    items = [("12" * r + "1", "2", q, r) for r in range(q // 2)]
    items += [("13" * r + "1", "3", p, r) for r in range(1, p // 2)]
    gs = [w for w, _, _, _ in items]
    bs: list[str] = []
    for w, o_ch, m, r in items:
        bs.append(w)
        if not (m % 2 == 0 and 2 * r + 1 == m - 1):
            bs.append(w + o_ch)
    require(len(bs) == p + q - 4, "comparison count")
    return gs, bs


class BoundaryField:
    """Ordered real fields Q (q <= 4) and Q(sqrt(5)) (q = 5) with exact sign decisions."""

    def __init__(self, p: int, q: int) -> None:
        require((p, q) in {(3, 3), (3, 4), (4, 4), (3, 5), (4, 5), (5, 5)}, "unsupported boundary pair")
        self.p = p
        self.q = q
        angles = {3: sp.Integer(1), 4: sp.Integer(2), 5: (3 + sp.sqrt(5)) / 2}
        self.K = QQ if q <= 4 else QQ.algebraic_field(sp.sqrt(5))
        self.is_quad = self.K != QQ
        self.b = self.K.convert(angles[p])
        self.c = self.K.convert(angles[q])
        self.cache: dict[Any, int] = {}

    def sign(self, z: Any) -> int:
        z = self.K.convert(z)
        if not z:
            return 0
        if z in self.cache:
            return self.cache[z]
        if not self.is_quad:
            ans = 1 if z > 0 else -1
        else:
            coeff = z.to_list()
            aa = coeff[-1]
            bb = coeff[-2] if len(coeff) > 1 else QQ.zero
            require(len(coeff) <= 2, "unexpected coefficient-field degree")
            if not bb:
                ans = 1 if aa > 0 else -1
            elif not aa:
                ans = 1 if bb > 0 else -1
            elif aa > 0 and bb > 0:
                ans = 1
            elif aa < 0 and bb < 0:
                ans = -1
            else:
                disc = aa * aa - 5 * bb * bb
                require(disc != 0, "nonzero field element with zero norm")
                ans = (1 if disc > 0 else -1) * (1 if aa > 0 else -1)
        self.cache[z] = ans
        return ans


class BoundaryModel:
    """Exact 3x3 reflection representation of the boundary family (p, q, n) over K(A, Y, U, V)."""

    def __init__(self, p: int, q: int) -> None:
        self.p = p
        self.q = q
        self.ordered = BoundaryField(p, q)
        k_field = self.ordered.K
        self.K = k_field
        f_ring, a_v, y_v, u_v, v_v = field("A,Y,U,V", k_field)
        self.F, self.A, self.Y, self.U, self.V = f_ring, a_v, y_v, u_v, v_v
        b_v = f_ring(self.ordered.b)
        c_v = f_ring(self.ordered.c)
        self.b, self.c = b_v, c_v
        p_prod = a_v * b_v * c_v
        l_sum = a_v + b_v * c_v - 4 - y_v

        class QuadElem:
            __slots__ = ("a", "b")

            def __init__(self, a_c: Any = 0, b_c: Any = 0) -> None:
                self.a = f_ring(a_c)
                self.b = f_ring(b_c)

            def __add__(self, o: Any) -> QuadElem:
                o_q = o if isinstance(o, QuadElem) else QuadElem(o)
                return QuadElem(self.a + o_q.a, self.b + o_q.b)

            __radd__ = __add__

            def __neg__(self) -> QuadElem:
                return QuadElem(-self.a, -self.b)

            def __sub__(self, o: Any) -> QuadElem:
                return self + (-o)

            def __rsub__(self, o: Any) -> QuadElem:
                return QuadElem(o) - self

            def __mul__(self, o: Any) -> QuadElem:
                o_q = o if isinstance(o, QuadElem) else QuadElem(o)
                return QuadElem(
                    self.a * o_q.a - p_prod * self.b * o_q.b,
                    self.a * o_q.b + self.b * o_q.a + l_sum * self.b * o_q.b,
                )

            __rmul__ = __mul__

            def bar(self) -> QuadElem:
                return QuadElem(self.a + l_sum * self.b, -self.b)

        self.E = QuadElem
        z_el = QuadElem()
        self.Z = z_el
        s_el = QuadElem(0, 1)
        sb_el = s_el.bar()
        self.s, self.sb = s_el, sb_el
        self.I = [[QuadElem(int(i == j)) for j in range(3)] for i in range(3)]
        self.R = {
            "1": [[QuadElem(1), QuadElem(-1), sb_el * (1 / (a_v * c_v))], [z_el, QuadElem(-1), z_el], [z_el, z_el, QuadElem(-1)]],
            "2": [[QuadElem(-1), z_el, z_el], [QuadElem(-c_v), QuadElem(1), QuadElem(-1)], [z_el, z_el, QuadElem(-1)]],
            "3": [[QuadElem(-1), z_el, z_el], [z_el, QuadElem(-1), z_el], [s_el, QuadElem(-a_v), QuadElem(1)]],
        }
        self.H = [
            [QuadElem(2 * a_v * c_v), QuadElem(-a_v * c_v), sb_el],
            [QuadElem(-a_v * c_v), QuadElem(2 * a_v), QuadElem(-a_v)],
            [s_el, QuadElem(-a_v), QuadElem(2)],
        ]
        self.T = self.mm(self.R["2"], self.R["3"])
        self.Ti = self.mm(self.R["3"], self.R["2"])
        self.gw, self.bw = boundary_canonical_words(p, q)
        self.G = [self.word(w) for w in self.gw]
        self.B = [self.word(w) for w in self.bw]
        self.FG = [self.form_inv(g_mat) for g_mat in self.G]
        j_mat = self.ma(self.ma(self.I, self.T, v_v), self.Ti, u_v)
        self.J = self.ma(j_mat, self.I, -u_v - v_v)
        self._rows: dict[tuple[int, int, int | None], list[list[Any]]] = {}
        self._j: dict[int, list[list[Any]]] = {0: self.I, 1: self.Ti, -1: self.T}
        self.candidate_words = [""] + [w[::-1] for w in self.bw]
        for m_ord, o_ch in [(q, "2"), (p, "3")]:
            for ell in range(1, m_ord):
                w = ((o_ch + "1") * ((ell + 1) // 2))[-ell:]
                if w not in self.candidate_words:
                    self.candidate_words.append(w)
        forms: dict[str, list[list[Any]]] = {}
        for w in self.candidate_words:
            mat = self.form(w)
            if not any(self.eq(mat, prev) for prev in forms.values()):
                forms[w] = mat
        self.candidate_forms = forms

    def mm(self, m1: list[list[Any]], m2: list[list[Any]]) -> list[list[Any]]:
        return [
            [sum((m1[i][k] * m2[k][j] for k in range(3)), self.Z) for j in range(3)]
            for i in range(3)
        ]

    def ma(self, m1: list[list[Any]], m2: list[list[Any]], coeff: Any = 1) -> list[list[Any]]:
        return [[m1[i][j] + coeff * m2[i][j] for j in range(3)] for i in range(3)]

    def word(self, w: str) -> list[list[Any]]:
        out = self.I
        for ch in w:
            out = self.mm(out, self.R[ch])
        return out

    def form_inv(self, mat: list[list[Any]]) -> list[list[Any]]:
        r_vec = mat[0]
        return [[r_vec[i].bar() * r_vec[j] - int(i == j == 0) for j in range(3)] for i in range(3)]

    def form(self, w: str) -> list[list[Any]]:
        return self.form_inv(self.word(w[::-1]))

    def power_inverse(self, j: int) -> list[list[Any]]:
        if j not in self._j:
            k = 1 if j > 0 else -1
            self._j[j] = self.mm(self.power_inverse(j - k), self._j[k])
        return self._j[j]

    def row(self, key: tuple[int, int, int | None]) -> list[list[Any]]:
        if key not in self._rows:
            g_i, b_i, j_i = key
            j_mat = self.J if j_i is None else self.power_inverse(j_i)
            self._rows[key] = self.form_inv(self.mm(self.mm(self.B[b_i], j_mat), self.G[g_i]))
        return self._rows[key]

    def residual(
        self,
        key: tuple[int, int, int | None],
        d_val: Any = None,
        nu: Any = -2,
        targets: list[tuple[str, Any]] | tuple[tuple[str, Any], ...] = (),
    ) -> list[list[Any]]:
        if d_val is None:
            d_val = 2 / self.c
        d_f = self.F(d_val)
        nu_f = self.F(nu)
        mat = self.ma(self.ma(self.row(key), self.H, d_f / self.A), self.FG[key[0]], nu_f)
        for w, lam in targets:
            mat = self.ma(mat, self.form(w), -self.F(lam))
        return mat

    def det(self, mat: list[list[Any]], ix: tuple[int, ...]) -> Any:
        z = self.E()
        n = len(ix)
        for pp in permutations(range(n)):
            inv_cnt = sum(pp[i] > pp[j] for i in range(n) for j in range(i + 1, n))
            v = self.E((-1) ** inv_cnt)
            for i, j in enumerate(pp):
                v = v * mat[ix[i]][ix[j]]
            z = z + v
        require(z.b == 0, "Nonreal minor")
        return z.a

    def eq(self, m1: list[list[Any]], m2: list[list[Any]]) -> bool:
        return all(not (m1[i][j].a - m2[i][j].a) and not (m1[i][j].b - m2[i][j].b) for i in range(3) for j in range(3))

    def exact(self, key: tuple[int, int, int | None]) -> str | None:
        out = [w for w, f_m in self.candidate_forms.items() if self.eq(self.row(key), f_m)]
        require(len(out) <= 1, f"Multiple exact targets {out}")
        return out[0] if out else None

    def restrict_near_fr(self, fr: Any) -> Any:
        if (self.p, self.q) == (3, 3):
            ring_a = self.A.numer.ring
            affine = ring_a.from_dict({(1, 0, 0, 0): QQ(2, 3), (0, 0, 0, 0): QQ(4, 3)})
            return self.F(fr.numer.compose(self.A.numer, affine)) / self.F(fr.denom.compose(self.A.numer, affine))
        return fr

    def cert_near(self, fr: Any, strict: bool = False, subdiv: int = 0) -> bool:
        fr = self.restrict_near_fr(fr)
        k_field = self.K
        sgn = self.ordered.sign
        c_val = self.ordered.c
        dc = k_field.convert(4) - c_val

        def map_a(poly: Any) -> dict[tuple[int, int], Any]:
            out: dict[tuple[int, int], Any] = {}
            for (ea, ey, eu, ev), cf in poly.terms():
                require(eu == ev == 0, "Interpolation variable in near polynomial")
                for j in range(ea + 1):
                    k = (ey, j)
                    out[k] = out.get(k, k_field.zero) + cf * math.comb(ea, j) * (c_val ** (ea - j)) * (dc ** j)
            return {k: v for k, v in out.items() if v}

        num, den = map_a(fr.numer), map_a(fr.denom)
        sg = sgn(den.get((0, 0), k_field.zero))
        if sg < 0:
            num = {k: -v for k, v in num.items()}
            den = {k: -v for k, v in den.items()}
        if sg == 0 or any(ey for ey, _ in den):
            return False
        if strict and not any(ey == 0 for ey, _ in num):
            return False
        for obj, positive in [(den, True), (num, strict)]:
            if not obj:
                if positive:
                    return False
                continue
            for ey in sorted({k[0] for k in obj}):
                power = {j: v for (yy, j), v in obj.items() if yy == ey}
                deg = max(power)
                coeff = [
                    sum(
                        (
                            power.get(j, k_field.zero) * k_field.convert(sp.Rational(math.comb(j_out, j), math.comb(deg, j)))
                            for j in range(j_out + 1)
                        ),
                        k_field.zero,
                    )
                    for j_out in range(deg + 1)
                ]

                def good(bs: list[Any], depth: int) -> bool:
                    signs = [sgn(v) for v in bs]
                    need = positive and ey == 0
                    if all(sv > 0 if need else sv >= 0 for sv in signs):
                        return True
                    if depth == 0:
                        return False
                    levels = [bs]
                    half = k_field.convert(sp.Rational(1, 2))
                    while len(levels[-1]) > 1:
                        levels.append([(lv + rv) * half for lv, rv in zip(levels[-1][:-1], levels[-1][1:])])
                    return good([a[0] for a in levels], depth - 1) and good([a[-1] for a in levels][::-1], depth - 1)

                if not good(coeff, subdiv):
                    return False
        return True


class BoundaryPolynomial:
    """Sparse bivariate polynomial algebra over K for exact 2D far-minor derivations."""

    def __init__(self, k_field: Any) -> None:
        self.K = k_field

    def add(self, p1: dict[tuple[int, int], Any], p2: dict[tuple[int, int], Any]) -> dict[tuple[int, int], Any]:
        out = p1.copy()
        for m, cf in p2.items():
            out[m] = out.get(m, self.K.zero) + cf
        return {m: cf for m, cf in out.items() if cf}

    def scale(self, p1: dict[tuple[int, int], Any], coeff: Any) -> dict[tuple[int, int], Any]:
        return {m: v * coeff for m, v in p1.items() if v * coeff}

    def mul(self, p1: dict[tuple[int, int], Any], p2: dict[tuple[int, int], Any]) -> dict[tuple[int, int], Any]:
        out: dict[tuple[int, int], Any] = {}
        for (i, j), a_c in p1.items():
            for (k, l_i), b_c in p2.items():
                key = (i + k, j + l_i)
                out[key] = out.get(key, self.K.zero) + a_c * b_c
        return {m: cf for m, cf in out.items() if cf}

    def power(self, p1: dict[tuple[int, int], Any], n: int) -> dict[tuple[int, int], Any]:
        require(n >= 0, "negative polynomial power")
        out = {(0, 0): self.K.one}
        base = p1
        while n:
            if n & 1:
                out = self.mul(out, base)
            n //= 2
            if n:
                base = self.mul(base, base)
        return out


def boundary_congruent_generic(model: BoundaryModel, g_i: int, b_i: int) -> list[list[Any]]:
    h_mat = model.form_inv(model.mm(model.B[b_i], model.J))
    return model.ma(model.ma(h_mat, model.FG[g_i]), model.H, 2 / (model.A * model.c))


@lru_cache(None)
def _coset_proof(w: str, v: str, p: int, q: int) -> str:
    start = v[::-1] + w
    todo = deque([start])
    seen = {start}
    while todo:
        old = todo.popleft()
        if set(old) <= {"2", "3"}:
            return old
        nxt: list[str] = []
        for i in range(len(old) - 1):
            if old[i] == old[i + 1]:
                nxt.append(old[:i] + old[i + 2:])
        for other, m in [("2", q), ("3", p)]:
            l_w = (("1" + other) * m)[:m]
            r_w = ((other + "1") * m)[:m]
            for i in range(len(old) - m + 1):
                chunk = old[i:i + m]
                if chunk == l_w:
                    nxt.append(old[:i] + r_w + old[i + m:])
                elif chunk == r_w:
                    nxt.append(old[:i] + l_w + old[i + m:])
        for z in nxt:
            if z not in seen:
                seen.add(z)
                todo.append(z)
        require(len(seen) < 200000, "Coxeter rewrite budget exceeded")
    raise ArithmeticError(f"No abstract K-coset proof for {w} versus {v}")


def _tword(j: int) -> str:
    return "23" * j if j >= 0 else "32" * (-j)


def _scalar_positive(m: BoundaryModel, z: Any) -> None:
    require(not z.b, "Nonreal scalar")
    fr = z.a
    require(bool(fr), "Zero strict scalar")
    boundary = 4 - m.A
    while not fr.numer.div(boundary.numer)[1]:
        fr = fr / boundary
    require(m.cert_near(fr, strict=True, subdiv=5), "Boundary scalar positivity unproved")


def boundary_structural(m: BoundaryModel) -> None:
    """Verify all exact matrix, unitarity, conic, vertex-norm, midpoint, and trace identities."""
    q_el = m.E
    a_v, y_v, b_v, c_v = m.A, m.Y, m.b, m.c
    s_el, sb_el = m.s, m.sb
    zero = [[q_el() for _ in range(3)] for _ in range(3)]

    def star_m(mat: list[list[Any]]) -> list[list[Any]]:
        return [[mat[j][i].bar() for j in range(3)] for i in range(3)]

    def mv(mat: list[list[Any]], vec: list[Any]) -> list[Any]:
        return [sum((mat[i][j] * vec[j] for j in range(3)), q_el()) for i in range(3)]

    def herm_m(mat: list[list[Any]], vec: list[Any]) -> Any:
        out = mv(mat, vec)
        return sum((vec[i].bar() * out[i] for i in range(3)), q_el())

    def eqsc(z: Any, w: Any) -> bool:
        return not (z.a - m.F(w)) and not z.b

    for lab, r_mat in m.R.items():
        require(m.eq(m.mm(r_mat, r_mat), m.I), f"Involution {lab}")
        require(m.eq(m.mm(m.mm(star_m(r_mat), m.H), r_mat), m.H), f"H-unitary {lab}")
    require(m.eq(m.word("12" * m.q), m.I), "fixed q relation")
    require(m.eq(m.word("13" * m.p), m.I), "fixed p relation")

    def tr(mat: list[list[Any]]) -> Any:
        return sum((mat[i][i] for i in range(3)), q_el())

    for name, w_m, wi_m, d_v in [("12", m.word("12"), m.word("21"), c_v), ("13", m.word("13"), m.word("31"), b_v), ("23", m.T, m.Ti, a_v)]:
        require(eqsc(tr(w_m), d_v - 1) and eqsc(tr(wi_m), d_v - 1), f"rotation trace {name}")
        require(not (m.det(w_m, (0, 1, 2)) - 1), f"rotation determinant {name}")
    for w_s, g_m in zip(m.gw, m.G):
        require(m.eq(m.mm(g_m, g_m), m.I), f"base involution {w_s}")

    conic = m.A * m.U * m.V - (m.U + m.V) * (m.U + m.V - 1)

    def modulo_conic(m1: list[list[Any]], m2: list[list[Any]]) -> None:
        for i in range(3):
            for j in range(3):
                z = m1[i][j] - m2[i][j]
                for f_part in (z.a, z.b):
                    require(not f_part.numer.div(conic.numer)[1], "interpolation conic identity")

    jinv = m.ma(m.ma(m.I, m.T, m.U), m.Ti, m.V)
    jinv = m.ma(jinv, m.I, -m.U - m.V)
    modulo_conic(m.mm(jinv, m.J), m.I)
    modulo_conic(m.mm(m.mm(star_m(m.J), m.H), m.J), m.H)

    for g_i, g_m in enumerate(m.G):
        for b_i, b_m in enumerate(m.B):
            left = m.mm(m.mm(star_m(g_m), m.residual((g_i, b_i, None))), g_m)
            right = m.ma(m.ma(m.form_inv(m.mm(b_m, m.J)), m.FG[g_i]), m.H, 2 / (a_v * c_v))
            require(m.eq(left, right), "generic congruence")

    t_m = m.T
    ch = m.ma(m.ma(m.ma(m.mm(m.mm(t_m, t_m), t_m), m.mm(t_m, t_m), 1 - a_v), t_m, a_v - 1), m.I, -1)
    require(m.eq(ch, zero), "Cayley-Hamilton")
    delta = a_v + y_v - (b_v - 2) * (c_v - 2)
    for ix, want in [((0,), 2 * a_v * c_v), ((0, 1), a_v * a_v * c_v * (4 - c_v)), ((0, 1, 2), -a_v * a_v * c_v * delta)]:
        require(not (m.det(m.H, ix) - want), f"H minor {ix}")

    pp = [q_el(4 - a_v), q_el(2 * c_v) - s_el, q_el(a_v * c_v) - 2 * s_el]
    hp = mv(m.H, pp)
    require(eqsc(hp[0], -a_v * c_v * delta) and all(eqsc(z, 0) for z in hp[1:]), "center dual")
    require(eqsc(herm_m(m.H, pp), -a_v * c_v * (4 - a_v) * delta), "center norm")
    for lab in ("2", "3"):
        got = mv(m.R[lab], pp)
        require(all(eqsc(got[i] + pp[i], 0) for i in range(3)), f"center fixed {lab}")
    for w in m.gw:
        _scalar_positive(m, herm_m(m.form(w), pp))

    rp = mv(m.R["1"], pp)
    mid = [pp[i] - rp[i] for i in range(3)]
    require(eqsc(herm_m(m.form("1"), mid), 0), "midpoint tie")
    _scalar_positive(m, -herm_m(m.H, mid))
    for w in m.candidate_forms:
        if w not in ("", "1"):
            _scalar_positive(m, herm_m(m.form(w), mid))

    zq = [q_el(a_v) - sb_el * (2 / c_v), q_el(2 * a_v) - sb_el, q_el(a_v * (4 - c_v))]
    zp = [q_el(2) - sb_el * (1 / c_v), q_el(4 - b_v), q_el(2 * a_v) - s_el]
    require(eqsc(herm_m(m.H, zq), -a_v * a_v * (4 - c_v) * delta), "zq norm")
    require(eqsc(herm_m(m.H, zp), -a_v * (4 - b_v) * delta), "zp norm")
    for zv, other, label in [(zq, "2", "zq"), (zp, "3", "zp")]:
        for gen in ("1", other):
            rz = mv(m.R[gen], zv)
            require(all(eqsc(rz[i] + zv[i], 0) for i in range(3)), f"common mirror {label}")
        _scalar_positive(m, -herm_m(m.H, zv))
        for w in m.candidate_forms:
            if not w:
                continue
            zz = herm_m(m.form(w), zv)
            if set(w) <= {"1", other}:
                require(eqsc(zz, 0), f"vertex tie {label} {w}")
            else:
                _scalar_positive(m, zz)

    for w, want in [
        ("1213", 3 + y_v),
        ("2123", 3 + y_v + (c_v - 1) * (a_v - b_v)),
        ("3132", 3 + y_v + (b_v - 1) * (a_v - c_v)),
    ]:
        require(eqsc(tr(m.word(w)), want), f"critical trace {w}")
    w_c = m.word("1213")
    wi_c = m.word("3121")
    require(not (m.det(w_c, (0, 1, 2)) - 1), "critical determinant")
    require(eqsc(tr(wi_c), 3 + y_v), "critical inverse trace")


def _boundary_perm(w: str, other: str, order: int) -> tuple[int, ...]:
    out = []
    for xv in range(order):
        for ch in w[::-1]:
            require(ch in ("1", other), "bad dihedral letter")
            xv = (1 - xv if ch == "1" else -xv) % order
        out.append(xv)
    return tuple(out)


def _boundary_template(order: int, other: str) -> None:
    reps: dict[int, str] = {}
    sides: dict[int, str] = {}
    queue = deque([""])
    seen = {_boundary_perm("", other, order)}
    while queue:
        w = queue.popleft()
        pm = _boundary_perm(w, other, order)
        if pm[0] not in reps:
            reps[pm[0]] = w
        if all(pm[xv] == (pm[0] - xv) % order for xv in range(order)):
            sides.setdefault(pm[0], w)
        for ch in ("1", other):
            z = w + ch
            pp = _boundary_perm(z, other, order)
            if pp not in seen:
                seen.add(pp)
                queue.append(z)
    require(len(seen) == 2 * order, "Dihedral faithfulness")
    sides.pop(0, None)
    stars = trans = 0
    for size in range(1, order):
        for active in combinations(range(1, order), size):
            centers = {0, *active}
            stars += 1
            for p_v in centers:
                w = reps[p_v]
                pv = _boundary_perm(w, other, order)
                pinv = _boundary_perm(w[::-1], other, order)
                for label in [pinv[xv] for xv in centers if xv != p_v]:
                    target = pv[label]
                    lhs = w + sides[label]
                    hits = [
                        k for k in ("", other)
                        if _boundary_perm(lhs, other, order) == _boundary_perm(reps[target] + k, other, order)
                    ]
                    require(len(hits) == 1, "Dihedral transition")
                    trans += 1
    require(stars == (1 << (order - 1)) - 1, "substar count")
    require(trans == (order - 1) * (order + 2) * (1 << (order - 3)), "transition count")


def boundary_incidence(m: BoundaryModel, exact: list[dict[str, Any]]) -> None:
    """Verify Coxeter K-coset proofs, template hypergraph cliques, and no-wraparound bound."""
    side_positions: dict[str, tuple[int, int]] = {}
    r_map: dict[int, tuple[int, int]] = {}
    ii = 0
    items = [("12" * r + "1", "2", m.q, r) for r in range(m.q // 2)] + [("13" * r + "1", "3", m.p, r) for r in range(1, m.p // 2)]
    for _w, o_ch, n_ord, r in items:
        middle = n_ord % 2 == 0 and 2 * r + 1 == n_ord - 1
        shift = 0 if o_ch == "2" else 1
        if middle:
            r_map[ii] = (ii, shift)
            ii += 1
        else:
            r_map[ii] = (ii + 1, shift)
            r_map[ii + 1] = (ii, shift)
            ii += 2
    require(ii == len(m.B), "R2 action size")
    for i, (j, shift) in r_map.items():
        _coset_proof("2" + m.bw[i][::-1], _tword(shift) + m.bw[j][::-1], m.p, m.q)
    for w in m.candidate_forms:
        if not w:
            continue
        found = [
            (i, j)
            for i, j in product(range(len(m.B)), (-1, 0, 1))
            if m.eq(m.form_inv(m.mm(m.B[i], m.power_inverse(j))), m.form(w))
        ]
        require(len(found) == 1, f"orbit identification {(w, found)}")
        side_positions[w] = found[0]
        i, j = found[0]
        _coset_proof(w, _tword(j) + m.bw[i][::-1], m.p, m.q)

    edges: set[tuple[int, int, int]] = set()
    for row0 in exact:
        g_i, b_i, j_i = row0["key"]
        v = row0["target"]
        actual = m.gw[g_i] + _tword(j_i) + m.bw[b_i][::-1]
        _coset_proof(actual, v, m.p, m.q)
        if v and v != m.gw[g_i]:
            i_p, a_p = side_positions[m.gw[g_i]]
            k_p, c_p = side_positions[v]
            edges.add((i_p, k_p, c_p - a_p))
            edges.add((k_p, i_p, a_p - c_p))
    for i, j, d_v in list(edges):
        ii_p, si = r_map[i]
        jj_p, sj = r_map[j]
        dd = sj - d_v - si
        edges.add((ii_p, jj_p, dd))
        edges.add((jj_p, ii_p, -dd))

    cliques_raw = []
    for other in ("2", "3"):
        base = {side_positions[w] for w in side_positions if set(w) <= {"1", other}}
        cliques_raw.append(base)
        cliques_raw.append({(r_map[i][0], r_map[i][1] - j) for i, j in base})
    cliques = [set(x) for x in {tuple(sorted(c_s)) for c_s in cliques_raw}]
    expected = {(i, j, b_s - a_s) for cl in cliques for (i, a_s), (j, b_s) in product(cl, cl) if (i, a_s) != (j, b_s)}
    require(edges == expected, "incidence census differs from dihedral templates")

    max_d = max((abs(d_v) for _, _, d_v in edges), default=0)
    require(max(m.q, 4) > 3 * max_d, "no-wraparound bound failed")

    for anchor in range(len(m.B)):
        nbr = {(j, d_v) for i, j, d_v in edges if i == anchor}

        def adjacent(a_pt: tuple[int, int], b_pt: tuple[int, int]) -> bool:
            return (a_pt[0], b_pt[0], b_pt[1] - a_pt[1]) in edges

        def bk(r_set: set[tuple[int, int]], p_set: set[tuple[int, int]], x_set: set[tuple[int, int]]) -> None:
            if not p_set and not x_set:
                cl = r_set | {(anchor, 0)}
                compatible = any(
                    bi == anchor and cl <= {(i, k - j) for i, k in tcl}
                    for tcl in cliques
                    for bi, j in tcl
                )
                require(compatible, f"Mixed maximal clique {cl}")
                return
            for v_pt in sorted(p_set.copy()):
                bk(
                    r_set | {v_pt},
                    {w_pt for w_pt in p_set if w_pt != v_pt and adjacent(w_pt, v_pt)},
                    {w_pt for w_pt in x_set if w_pt != v_pt and adjacent(w_pt, v_pt)},
                )
                p_set.remove(v_pt)
                x_set.add(v_pt)

        bk(set(), set(nbr), set())
    _boundary_template(m.q, "2")
    _boundary_template(m.p, "3")


def decode_coefficient(m: BoundaryModel, value: Any) -> Any:
    deg = int(m.K.mod.degree()) if m.ordered.is_quad else 1
    require(isinstance(value, list) and 1 <= len(value) <= max(1, deg), "invalid coefficient list")
    require(all(isinstance(x, str) and re.fullmatch(r"[+-]?\d+(?:/\d+)?", x) for x in value), "bad rational string")
    coeff = [QQ.convert(Fraction(x)) for x in value]
    return coeff[0] if not m.ordered.is_quad else m.K.new(coeff)


def validate_boundary_certificate(cert: dict[str, Any]) -> BoundaryModel:
    require(isinstance(cert, dict), "boundary certificate must be a record")
    p, q = cert.get("p"), cert.get("q")
    require(type(p) is int and type(q) is int, "noninteger boundary orders")
    m = BoundaryModel(p, q)
    require(isinstance(cert.get("exact"), list) and isinstance(cert.get("strict"), list), "missing boundary rows")
    expected = set(product(range(len(m.G)), range(len(m.B)), (-1, 0, 1)))
    keys = []
    for row0 in cert["exact"] + cert["strict"]:
        require(isinstance(row0, dict) and isinstance(row0.get("key"), list) and len(row0["key"]) == 3, "malformed row")
        require(all(type(i) is int for i in row0["key"]), "noninteger boundary index")
        keys.append(tuple(row0["key"]))
    require(len(keys) == len(set(keys)) and set(keys) == expected, "nonexhaustive/overlapping boundary partition")
    for row0 in cert["exact"]:
        require(row0.get("target") in m.candidate_forms, "noncanonical exact target")
    for row0 in cert["strict"]:
        require(m.ordered.sign(decode_coefficient(m, row0.get("d"))) > 0, "nonpositive boundary H coefficient")
        decode_coefficient(m, row0.get("nu"))
        require(isinstance(row0.get("targets"), list), "missing target list")
        used = set()
        for target in row0["targets"]:
            require(isinstance(target, list) and len(target) == 2, "malformed boundary target")
            w, coef = target
            require(w in m.candidate_forms and w not in used, "noncanonical or duplicate boundary target")
            used.add(w)
            require(m.ordered.sign(decode_coefficient(m, coef)) >= 0, "negative boundary target multiplier")
    return m


# ---------------------------------------------------------------------------
# Exact cleared primitive slice derivation matching exact-bernstein-v1
# ---------------------------------------------------------------------------

def _elem_to_rat_pair(z: Any, is_quad: bool) -> tuple[Fraction, Fraction]:
    if not is_quad:
        return Fraction(int(z.numerator), int(z.denominator)), Fraction(0)
    co = z.to_list()
    a_q = co[-1]
    b_q = co[-2] if len(co) > 1 else 0
    fa = Fraction(int(a_q.numerator), int(a_q.denominator)) if a_q else Fraction(0)
    fb = Fraction(int(b_q.numerator), int(b_q.denominator)) if b_q else Fraction(0)
    return fa, fb


def _clear_coeffs(items: list[tuple[tuple[int, ...], Any]], is_quad: bool) -> list[list[Any]]:
    pairs = [(idx, _elem_to_rat_pair(v, is_quad)) for idx, v in items]
    den = 1
    for _, (fa, fb) in pairs:
        den = math.lcm(den, fa.denominator, fb.denominator)
    ints = [(idx, int(fa * den), int(fb * den)) for idx, (fa, fb) in pairs]
    ints = [(idx, a_v, b_v) for idx, a_v, b_v in ints if a_v != 0 or b_v != 0]
    if not ints:
        return []
    g = 0
    for _, a_v, b_v in ints:
        if a_v:
            g = math.gcd(g, abs(a_v))
        if b_v:
            g = math.gcd(g, abs(b_v))
    if g > 1:
        ints = [(idx, a_v // g, b_v // g) for idx, a_v, b_v in ints]
    if is_quad:
        return [list(idx) + [[a_v, b_v]] for idx, a_v, b_v in sorted(ints)]
    return [list(idx) + [a_v] for idx, a_v, _ in sorted(ints)]


def _derive_near_fr(model: BoundaryModel, fr: Any, oid: str, strict: bool) -> dict[str, dict[str, Any]]:
    k_field = model.K
    sgn = model.ordered.sign
    is_quad = model.ordered.is_quad
    ring_name = "Z[sqrt5]" if is_quad else "Z"
    fr = model.restrict_near_fr(fr)

    c_val = model.ordered.c
    dc = k_field.convert(4) - c_val

    def map_a(poly: Any) -> dict[tuple[int, int], Any]:
        out: dict[tuple[int, int], Any] = {}
        for (ea, ey, eu, ev), cf in poly.terms():
            require(eu == ev == 0, "unexpected interpolation variable")
            for j in range(ea + 1):
                k = (ey, j)
                out[k] = out.get(k, k_field.zero) + cf * math.comb(ea, j) * (c_val ** (ea - j)) * (dc ** j)
        return {k: v for k, v in out.items() if v}

    num, den = map_a(fr.numer), map_a(fr.denom)
    sg = sgn(den.get((0, 0), k_field.zero))
    if sg < 0:
        num = {k: -v for k, v in num.items()}
        den = {k: -v for k, v in den.items()}
    require(sg != 0 and not any(ey for ey, _ in den), f"invalid near denominator in {oid}")

    out_map: dict[str, dict[str, Any]] = {}
    for part_name, obj, is_strict in (("den", den, True), ("num", num, strict)):
        if not obj:
            require(not is_strict, f"zero strict polynomial in {oid}")
            continue
        by_y: dict[int, dict[int, Any]] = {}
        for (ey, j), v in obj.items():
            by_y.setdefault(ey, {})[j] = v
        slices = []
        for ey in sorted(by_y):
            pdict = by_y[ey]
            deg = max(pdict, default=0)
            terms = _clear_coeffs([((j,), v) for j, v in pdict.items()], is_quad)
            if terms:
                slices.append({"k": int(ey), "shape": [deg + 1], "terms": terms})
        out_map[f"{oid}_{part_name}"] = {
            "d": 1,
            "domain": "cube",
            "ring": ring_name,
            "strict": bool(is_strict),
            "excluded_upper": [],
            "excluded_lower": [],
            "slices": slices,
        }
    return out_map


def _derive_far_fr(model: BoundaryModel, fr: Any, oid: str, strict: bool, radius: int = 1) -> dict[str, dict[str, Any]]:
    k_field = model.K
    sgn = model.ordered.sign
    is_quad = model.ordered.is_quad
    ring_name = "Z[sqrt5]" if is_quad else "Z"

    g_ring, y_g, u_g, v_g = field("Y,u,v", k_field)
    c_expr = (u_g + v_g) * (u_g + v_g - 1) / (u_g * v_g)

    def conv(poly: Any) -> Any:
        out = g_ring.zero
        for (ea, ey, eu, ev), cf in poly.terms():
            out += g_ring.domain_new(cf) * (c_expr ** ea) * (y_g ** ey) * (u_g ** eu) * (v_g ** ev)
        return out

    rr = conv(fr.numer) / conv(fr.denom)

    def shift(poly: Any) -> dict[tuple[int, int, int], Any]:
        out: dict[tuple[int, int, int], Any] = {}
        for (ey, eu, ev), cf in poly.terms():
            for i in range(eu + 1):
                for j in range(ev + 1):
                    k = (ey, i, j)
                    out[k] = out.get(k, k_field.zero) + cf * math.comb(eu, i) * math.comb(ev, j)
        return {k: v for k, v in out.items() if v}

    den_s = shift(rr.denom)
    num_s = shift(rr.numer)
    sg = sgn(den_s.get((0, 0, 0), k_field.zero))
    if sg < 0:
        den_s = {k: -v for k, v in den_s.items()}
        num_s = {k: -v for k, v in num_s.items()}
    den_ok = bool(sg) and all(sgn(v) >= 0 for v in den_s.values())
    num_ok = all(sgn(v) >= 0 for v in num_s.values()) and (not strict or sgn(num_s.get((0, 0, 0), k_field.zero)) > 0)

    if den_ok and num_ok:
        out_map: dict[str, dict[str, Any]] = {}
        for part_name, obj, is_st in (("den", den_s, True), ("num", num_s, strict)):
            by_y: dict[int, list[tuple[tuple[int, int], Any]]] = {}
            for (ey, i, j), v in obj.items():
                by_y.setdefault(ey, []).append(((i, j), v))
            slices = []
            for ey in sorted(by_y):
                terms = _clear_coeffs(by_y[ey], is_quad)
                if terms:
                    slices.append({"k": int(ey), "terms": terms})
            out_map[f"{oid}_orth_{part_name}"] = {
                "d": 2,
                "domain": "orthant",
                "ring": ring_name,
                "strict": bool(is_st),
                "excluded_upper": [],
                "excluded_lower": [],
                "slices": slices,
            }
        return out_map

    bp = BoundaryPolynomial(k_field)
    den = fr.denom
    require(all(ey == eu == ev == 0 for (_ea, ey, eu, ev), _ in den.terms()), "unexpected generic denominator")
    d0 = sum((cf * (model.ordered.c ** ea) for (ea, _ey, _eu, _ev), cf in den.terms()), k_field.zero)
    sg = sgn(d0)
    require(sg != 0, "generic denominator vanished")
    near_den = _derive_near_fr(model, model.F(den) * sg, f"{oid}_farden", True)
    out_map = {k: v for k, v in near_den.items() if k.endswith("_num")}

    pn = fr.numer * sg
    tq = (k_field.convert(4) - model.ordered.c) / model.ordered.c
    cap_q = 1 if radius == 1 else sp.Rational(1, 3) if radius == 2 else sp.Rational(4, (radius + 1) ** 2)
    cap = k_field.convert(cap_q)
    top = tq if sgn(tq - cap) <= 0 else cap
    one = {(0, 0): k_field.one}
    t_p = {(1, 0): top}
    z_p = {(0, 1): k_field.convert(2), (0, 0): -k_field.one}
    q_p = bp.scale(one, k_field.convert(2))
    n_p = bp.add(one, bp.scale(t_p, -1))
    nz = bp.mul(n_p, z_p)
    qp = bp.add(q_p, nz)
    qm = bp.add(q_p, bp.scale(nz, -1))
    d_p = bp.add(bp.mul(t_p, bp.mul(q_p, q_p)), bp.mul(nz, nz))
    plus = bp.add(one, t_p)
    amax = max((ea for (ea, _ey, _eu, _ev), _ in pn.terms()), default=0)
    umax = max((eu + ev for (_ea, _ey, eu, ev), _ in pn.terms()), default=0)
    cache: dict[tuple[str, int], dict[tuple[int, int], Any]] = {}
    py: dict[int, dict[tuple[int, int], Any]] = {}

    def power(name: str, obj: dict[tuple[int, int], Any], n: int) -> dict[tuple[int, int], Any]:
        key = (name, n)
        if key not in cache:
            cache[key] = bp.power(obj, n)
        return cache[key]

    for (ea, ey, eu, ev), cf in pn.terms():
        term = bp.mul(power("1+t", plus, amax - ea + eu + ev), power("Q", q_p, eu + ev))
        term = bp.mul(term, power("Q+Nz", qp, eu))
        term = bp.mul(term, power("Q-Nz", qm, ev))
        term = bp.mul(term, power("D", d_p, umax - eu - ev))
        term = bp.scale(term, cf * k_field.convert((sp.Rational(4) ** ea) / (sp.Rational(2) ** (eu + ev))))
        py[ey] = bp.add(py.get(ey, {}), term)

    slices = []
    for ey in sorted(py):
        poly = py[ey]
        nx = max((i for i, _ in poly), default=0)
        ny = max((j for _, j in poly), default=0)
        terms = _clear_coeffs(list(poly.items()), is_quad)
        if terms:
            slices.append({"k": int(ey), "shape": [nx + 1, ny + 1], "terms": terms})
    out_map[f"{oid}_far2d"] = {
        "d": 2,
        "domain": "cube",
        "ring": ring_name,
        "strict": bool(strict),
        "excluded_upper": [],
        "excluded_lower": [0],
        "slices": slices,
    }
    return out_map


def derive_boundary_suite(key: str, cert: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Verify exact words, structural & incidence identities, and derive all obligations for boundary_{key}."""
    m = validate_boundary_certificate(cert)

    for row0 in cert["exact"]:
        k_tup = tuple(row0["key"])
        require(m.exact(k_tup) == row0["target"], f"boundary_{key}: false exact identity {k_tup}")

    derived: dict[str, dict[str, Any]] = {}
    for row0 in cert["strict"]:
        k_tup = tuple(row0["key"])
        require(m.exact(k_tup) is None, f"boundary_{key}: exact row declared strict {k_tup}")
        dc = decode_coefficient(m, row0["d"])
        nu = decode_coefficient(m, row0["nu"])
        targets = [(w, decode_coefficient(m, z)) for w, z in row0["targets"]]
        mat = m.residual(k_tup, dc, nu, targets)
        for i, j in product(range(3), repeat=2):
            e_diff = mat[i][j] - mat[j][i].bar()
            require(not e_diff.a and not e_diff.b, f"boundary_{key}: non-Hermitian residual")
        for ix in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
            fr = m.det(mat, ix)
            oid = f"near_{k_tup[0]}_{k_tup[1]}_{k_tup[2]}_m{''.join(map(str, ix))}"
            derived.update(_derive_near_fr(m, fr, oid, strict=False))

    for g_i, b_i in product(range(len(m.G)), range(len(m.B))):
        mat = boundary_congruent_generic(m, g_i, b_i)
        for ix in ((0,), (0, 1), (0, 1, 2)):
            fr = m.det(mat, ix)
            oid = f"far_{g_i}_{b_i}_m{''.join(map(str, ix))}"
            derived.update(_derive_far_fr(m, fr, oid, strict=(len(ix) < 3), radius=1))

    boundary_structural(m)
    boundary_incidence(m, cert["exact"])
    meta = {
        "p": m.p,
        "q": m.q,
        "exact_word_identities": len(cert["exact"]),
        "strict_rows": len(cert["strict"]),
        "obligations_derived": len(derived),
    }
    return derived, meta
