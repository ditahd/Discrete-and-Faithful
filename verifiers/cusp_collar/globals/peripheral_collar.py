#!/usr/bin/env python3
"""Unified global peripheral-collar verifier for all eight cusp-collar domains:
symmetric domains D_14, D_15, D_16, D_18 and Type-B block domains D_10..D_13.

Usage:
    python3 -I -B peripheral_collar.py --domain 10 --output collar_10.json
    python3 -I -B peripheral_collar.py --domain 18 --output collar_18.json

All proof acceptance uses exact rational, integer, polynomial, or outward-rounded
48-bit dyadic interval arithmetic (`fractions.Fraction` and SymPy).
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
from functools import lru_cache
import gc
import hashlib
from itertools import product
import json
from math import isqrt
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domains as DOM
import overlap

ALL_DOMAINS = tuple(sorted((*DOM.TYPE_B_ORDERS, *DOM.SYMMETRIC_DOMAINS)))

SYMMETRIC_SPECS = {
    14: dict(
        alo=F(19, 5), khi=F(29, 25), ulo=F(-67, 100), beta_low=F(1, 10),
        y1=F(3, 50), yhi=F(3, 10), rot_det=F(1, 110),
        norm_na=8, norm_nk=8, span_na=10, span_nk=25, rot_nk=160, rot_nu=16, rot_nt=32,
    ),
    15: dict(
        alo=F(153, 40), khi=F(28, 25), ulo=F(-16, 25), beta_low=F(13, 100),
        y1=F(7, 50), yhi=F(8, 25), rot_det=F(1, 100),
        norm_na=4, norm_nk=4, span_na=10, span_nk=25, rot_nk=120, rot_nu=16, rot_nt=16,
    ),
    16: dict(
        alo=F(96, 25), khi=F(11, 10), ulo=F(-31, 50), beta_low=F(9, 100),
        y1=F(19, 100), yhi=F(17, 50), rot_det=F(1, 120),
        norm_na=4, norm_nk=4, span_na=10, span_nk=25, rot_nk=100, rot_nu=16, rot_nt=16,
    ),
    18: dict(
        alo=F(31, 8), khi=F(11, 10), ulo=F(-3, 5), beta_low=F(7, 50),
        y1=F(3, 10), yhi=F(9, 20), rot_det=F(1, 80),
        norm_na=4, norm_nk=4, span_na=8, span_nk=25, rot_nk=100, rot_nu=16, rot_nt=16,
    ),
}

AHI = F(4)
KLO = F(1)
UHI = F(-1, 2)
EPS_SPAN = F(1, 100)
HP_NORM, J_NORM = 8, 16
ALPHA_LOW = 4
D1_LOW = 3
J_LOW = 1
ALPHA_A, D1_A, GAMMA_A = 3, 2, F(1, 10)
DELTA_LOW = F(3, 4)
MINUS_DET_H_LOW = F(1, 16)
LOG2_DELTA = 34

DOMAIN_ID = 14
IS_TYPE_B = False
A0 = A1 = BLO = ALO = KHI = ULO = BETA_LOW = P_HIGH = Y_AT_K1 = Y_AT_KHI = ROT_DET = F(0)
ORDER_BOUND = NORM_NA = NORM_NK = SPAN_NA = SPAN_NK = ROT_NK = ROT_NU = ROT_NT = 0
ANG: tuple[tuple[F, F], ...] = ()
LOWS: tuple[F, F, F] = (F(0), F(0), F(0))
HIGHS: tuple[F, F, F] = (F(0), F(0), F(0))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ArithmeticError(message)


def configure(domain_id: int) -> None:
    """Configure module globals for symmetric domain D_14..D_18 or Type-B domain D_10..D_13."""
    global DOMAIN_ID, IS_TYPE_B, A0, A1, BLO, ALO, KHI, ULO, ORDER_BOUND
    global ANG, LOWS, HIGHS, BETA_LOW, P_HIGH, Y_AT_K1, Y_AT_KHI, ROT_DET
    global NORM_NA, NORM_NK, SPAN_NA, SPAN_NK, ROT_NK, ROT_NU, ROT_NT

    require(domain_id in ALL_DOMAINS, f"unsupported domain {domain_id}")
    DOMAIN_ID = domain_id
    IS_TYPE_B = domain_id in DOM.TYPE_B_ORDERS

    if IS_TYPE_B:
        A0, A1 = DOM.A_P[domain_id]
        BLO = DOM.BLO[domain_id]
        ALO = A0
        KHI = DOM.KMAX[domain_id]
        ULO = DOM.TYPE_B_ULO
        ORDER_BOUND = DOM.QMIN[domain_id]
        ANG = ((A0, A1), (BLO, AHI), (BLO, AHI))
        LOWS = (A0, BLO, BLO)
        HIGHS = (A1, AHI, AHI)
        BETA_LOW = F(1, 10)
        P_HIGH = F(2, 5)
        Y_AT_K1 = F(1, 2000)
        Y_AT_KHI = F(1, 100)
        ROT_DET = F(1, 110)
        NORM_NA, NORM_NK = 8, 8
        SPAN_NA, SPAN_NK = 10, 6
        ROT_NK = int((KHI - KLO) * 1000)
        require(KLO + F(ROT_NK, 1000) == KHI, "kappa slab alignment")
        ROT_NU, ROT_NT = 16, 32
    else:
        cfg = SYMMETRIC_SPECS[domain_id]
        ALO = BLO = A0 = cfg["alo"]
        A1 = AHI
        KHI = cfg["khi"]
        ULO = cfg["ulo"]
        ORDER_BOUND = domain_id
        ANG = ((ALO, AHI), (ALO, AHI), (ALO, AHI))
        LOWS = (ALO, ALO, ALO)
        HIGHS = (AHI, AHI, AHI)
        BETA_LOW = cfg["beta_low"]
        P_HIGH = F(1, 4)
        Y_AT_K1 = cfg["y1"]
        Y_AT_KHI = cfg["yhi"]
        ROT_DET = cfg["rot_det"]
        NORM_NA, NORM_NK = cfg["norm_na"], cfg["norm_nk"]
        SPAN_NA, SPAN_NK = cfg["span_na"], cfg["span_nk"]
        ROT_NK, ROT_NU, ROT_NT = cfg["rot_nk"], cfg["rot_nu"], cfg["rot_nt"]

    if "root" in globals():
        root.cache_clear()


configure(14)

# ---------------------------------------------------------------------------
# 48-bit outward-rounded dyadic real/complex intervals and forward duals
# ---------------------------------------------------------------------------

SCALE = 1 << 48


def floorq(x) -> int:
    q = F(x)
    return q.numerator * SCALE // q.denominator


def ceilq(x) -> int:
    q = F(x)
    return -((-q.numerator * SCALE) // q.denominator)


class I:
    """Outward-rounded 48-bit fixed-scale dyadic real interval."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo=0, hi=None, raw: bool = False):
        if raw:
            self.lo, self.hi = lo, hi
        elif isinstance(lo, I) and hi is None:
            self.lo, self.hi = lo.lo, lo.hi
        else:
            self.lo = floorq(lo)
            self.hi = ceilq(lo if hi is None else hi)
        if self.lo > self.hi:
            raise ArithmeticError("invalid interval")

    def __add__(self, b):
        if isinstance(b, C):
            return b + self
        b = I(b)
        return I(self.lo + b.lo, self.hi + b.hi, raw=True)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo, raw=True)

    def __sub__(self, b):
        return self + -b if isinstance(b, (I, C)) else self + -I(b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        if isinstance(b, C):
            return b * self
        b = I(b)
        v = [x * y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return I(min(v) // SCALE, -(-max(v) // SCALE), raw=True)

    __rmul__ = __mul__

    def inv(self):
        if self.lo <= 0 <= self.hi:
            raise ArithmeticError("zero divisor")
        return I(SCALE * SCALE // self.hi, -(-SCALE * SCALE // self.lo), raw=True)

    def __truediv__(self, b):
        return self * I(b).inv()

    def __rtruediv__(self, b):
        return I(b) * self.inv()

    def __pow__(self, n: int):
        if n < 0:
            return self.inv() ** (-n)
        if n == 0:
            return I(1)
        if n % 2:
            return self * (self ** (n - 1))
        a = 0 if self.lo <= 0 <= self.hi else min(self.lo * self.lo, self.hi * self.hi)
        b = max(self.lo * self.lo, self.hi * self.hi)
        return I(a // SCALE, -(-b // SCALE), raw=True) ** (n // 2)

    def sqrt(self):
        if self.lo < 0:
            raise ArithmeticError("negative sqrt")
        a = isqrt(self.lo * SCALE)
        b = isqrt(self.hi * SCALE)
        if b * b < self.hi * SCALE:
            b += 1
        return I(a, b, raw=True)

    def text(self) -> list[str]:
        return [str(F(self.lo, SCALE)), str(F(self.hi, SCALE))]

    def __repr__(self) -> str:
        return f"[{self.lo / SCALE:.9f},{self.hi / SCALE:.9f}]"


class C:
    """Outward-rounded 48-bit dyadic rectangular complex interval."""

    __slots__ = ("r", "i")

    def __init__(self, r=0, i=0):
        if isinstance(r, C):
            self.r, self.i = r.r, r.i
        else:
            self.r, self.i = I(r), I(i)

    def __add__(self, b):
        b = C(b)
        return C(self.r + b.r, self.i + b.i)

    __radd__ = __add__

    def __neg__(self):
        return C(-self.r, -self.i)

    def __sub__(self, b):
        return self + -C(b)

    def __rsub__(self, b):
        return C(b) + -self

    def __mul__(self, b):
        b = C(b)
        return C(self.r * b.r - self.i * b.i, self.r * b.i + self.i * b.r)

    __rmul__ = __mul__

    def __truediv__(self, b):
        if not isinstance(b, C):
            return C(self.r / I(b), self.i / I(b))
        return (self * b.bar()) / (b.r**2 + b.i**2)

    def __pow__(self, n: int):
        o = C(1)
        for _ in range(n):
            o = o * self
        return o

    def bar(self):
        return C(self.r, -self.i)

    def __repr__(self) -> str:
        return f"{self.r}+i{self.i}"


ZERO = I(0)


class D:
    """Forward-mode real interval first jet in (a, b, c, kappa)."""

    __slots__ = ("v", "d")

    def __init__(self, v=0, d=None):
        if isinstance(v, D):
            self.v, self.d = v.v, v.d
        else:
            self.v = I(v)
            self.d = (ZERO, ZERO, ZERO, ZERO) if d is None else d

    def __add__(self, b):
        if isinstance(b, CD):
            return b + self
        if not isinstance(b, D):
            return D(self.v + b, self.d)
        return D(self.v + b.v, tuple(x + y for x, y in zip(self.d, b.d)))

    __radd__ = __add__

    def __neg__(self):
        return D(-self.v, tuple(-x for x in self.d))

    def __sub__(self, b):
        return self + -b if isinstance(b, (D, CD)) else self + -I(b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        if isinstance(b, CD):
            return b * self
        if not isinstance(b, D):
            b = I(b)
            return D(self.v * b, tuple(x * b for x in self.d))
        return D(self.v * b.v, tuple(x * b.v + self.v * y for x, y in zip(self.d, b.d)))

    __rmul__ = __mul__

    def inv(self):
        q = self.v.inv()
        m = -(q**2)
        return D(q, tuple(x * m for x in self.d))

    def __truediv__(self, b):
        return self * D(b).inv()

    def __rtruediv__(self, b):
        return self.inv() * b

    def __pow__(self, n: int):
        if n == 0:
            return D(1)
        if n == 1:
            return self
        if n == 2:
            t = 2 * self.v
            return D(self.v**2, tuple(x * t for x in self.d))
        return self * (self ** (n - 1))

    def sqrt(self):
        q = self.v.sqrt()
        m = (2 * q).inv()
        return D(q, tuple(x * m for x in self.d))


class CD:
    """Forward-mode complex interval first jet in (a, b, c, kappa)."""

    __slots__ = ("r", "i")

    def __init__(self, r=0, i=0):
        if isinstance(r, CD):
            self.r, self.i = r.r, r.i
        else:
            self.r, self.i = D(r), D(i)

    def __add__(self, b):
        b = CD(b)
        return CD(self.r + b.r, self.i + b.i)

    __radd__ = __add__

    def __neg__(self):
        return CD(-self.r, -self.i)

    def __sub__(self, b):
        return self + -CD(b)

    def __rsub__(self, b):
        return CD(b) + -self

    def __mul__(self, b):
        b = CD(b)
        return CD(self.r * b.r - self.i * b.i, self.r * b.i + self.i * b.r)

    __rmul__ = __mul__

    def __truediv__(self, b):
        if not isinstance(b, CD):
            q = D(b).inv()
            return CD(self.r * q, self.i * q)
        return (self * b.bar()) / (b.r**2 + b.i**2)

    def __pow__(self, n: int):
        o = CD(1)
        for _ in range(n):
            o = o * self
        return o

    def bar(self):
        return CD(self.r, -self.i)


# ---------------------------------------------------------------------------
# Spectral root, polar-span evaluation, and mean-value enclosures
# ---------------------------------------------------------------------------


def ff(a, b, c, k, u):
    h = a + b + c - 3
    return 2 * k * u**3 + h * u * u + 2 * k * (h - 3) * u + h * h - 2 * h + 4 * k * k + 1 - a * b * c


@lru_cache(maxsize=None)
def root(a, b, c, k, bits: int = 40) -> tuple[F, F]:
    lo, hi = ULO, UHI
    if ff(a, b, c, k, lo) > 0 or ff(a, b, c, k, hi) < 0:
        raise ArithmeticError("root not bracketed")
    for _ in range(bits):
        mid = (lo + hi) / 2
        if ff(a, b, c, k, mid) <= 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def spectral(bounds):
    a, b, c, k = [I(l, h) for l, h in bounds]
    ul = root(*(l for l, _h in bounds[:3]), bounds[3][1])[0]
    uh = root(*(h for _l, h in bounds[:3]), bounds[3][0])[1]
    u = I(ul, uh)
    w = (4 - u * u).sqrt()
    g = 2 * k - u**3 + 3 * u
    tau = k * k - 1
    lam = C(u, w) / 2
    s = C(a + b + c - 3) + 2 * k * lam + lam.bar() ** 2
    return a, b, c, k, u, w, g, tau, lam, s


def polar(bounds, verbose: bool = False, details: bool = False):
    a, b, c, k, u, w, g, tau, lam, s = spectral(bounds)
    sb = s.bar()
    H = [[C(2 * a * c), C(-a * c), sb], [C(-a * c), C(2 * a), C(-a)], [s, C(-a), C(2)]]
    M = [
        [a * c * (-b - c + s + 2), -a * (a * c - c - sb), a * c - sb],
        [-a * (-b * c - c * c + c * s + 3 * c - s), a * (a * c - a - c - sb + 2), -a * c + a + sb],
        [a * c - a * s - b * s - c * s + s * s + 3 * s, a * a + a * b - a * s - 3 * a + s, -a - b + s + 2],
    ]
    ns = [(a * c).sqrt(), a.sqrt(), I(1)]
    for i in range(3):
        for j in range(3):
            fac = 2 * ns[i] * ns[j]
            H[i][j] = H[i][j] / fac
            M[i][j] = C(M[i][j]) / fac
    HP = [[(2 * k * H[i][j] - lam.bar() * M[i][j] - lam * M[j][i].bar()) / g for j in range(3)] for i in range(3)]
    rr = w * (1 - u * u) / 2
    J = [[C(0, F(1, 2)) * (lam.bar() * M[i][j] - lam * M[j][i].bar()) + rr * HP[i][j] for j in range(3)] for i in range(3)]
    K = [[J[i][j] - H[i][j] / 2 - 2 * tau * HP[i][j] for j in range(3)] for i in range(3)]
    ph = s / (a * b * c).sqrt()
    rows = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        xx, yy = K[i][i].r, K[j][j].r
        zz = (K[i][j] * (-ph)).r if (i, j) == (0, 2) else K[i][j].r
        de = xx * yy - zz**2
        rows.append([xx, yy, zz, de])
    if verbose:
        print("u g", u, g, "rows", rows)
    if details:
        return rows, {"H": H, "HB": M, "HP": HP, "J": J, "K": K}
    return rows


def polar_generic(a, b, c, k, u, Cx, one):
    """Generic polar-span evaluator parameterized by scalar/complex interval types."""
    w = (4 - u * u).sqrt()
    g = 2 * k - u**3 + 3 * u
    tau = k * k - 1
    lam = Cx(u, w) / 2
    s = Cx(a + b + c - 3) + 2 * k * lam + lam.bar() ** 2
    sb = s.bar()
    H = [[Cx(2 * a * c), Cx(-a * c), sb], [Cx(-a * c), Cx(2 * a), Cx(-a)], [s, Cx(-a), Cx(2)]]
    M = [
        [a * c * (-b - c + s + 2), -a * (a * c - c - sb), a * c - sb],
        [-a * (-b * c - c * c + c * s + 3 * c - s), a * (a * c - a - c - sb + 2), -a * c + a + sb],
        [a * c - a * s - b * s - c * s + s * s + 3 * s, a * a + a * b - a * s - 3 * a + s, -a - b + s + 2],
    ]
    ns = [(a * c).sqrt(), a.sqrt(), one]
    for i in range(3):
        for j in range(3):
            fac = 2 * ns[i] * ns[j]
            H[i][j] = H[i][j] / fac
            M[i][j] = Cx(M[i][j]) / fac
    HP = [[(2 * k * H[i][j] - lam.bar() * M[i][j] - lam * M[j][i].bar()) / g for j in range(3)] for i in range(3)]
    rr = w * (1 - u * u) / 2
    J = [[Cx(0, F(1, 2)) * (lam.bar() * M[i][j] - lam * M[j][i].bar()) + rr * HP[i][j] for j in range(3)] for i in range(3)]
    K = [[J[i][j] - H[i][j] / 2 - 2 * tau * HP[i][j] for j in range(3)] for i in range(3)]
    ph = s / (a * b * c).sqrt()
    rows = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        xx, yy = K[i][i].r, K[j][j].r
        zz = (K[i][j] * (-ph)).r if (i, j) == (0, 2) else K[i][j].r
        rows.append([xx, yy, zz])
    return rows


def unit(i: int) -> tuple[I, ...]:
    return tuple(I(1) if j == i else ZERO for j in range(4))


def implicit_root(bounds) -> D:
    """Enclosure of u and its four partial derivatives u_x = -F_x / F_u over a box."""
    aI, bI, cI, kI = [I(l, h) for l, h in bounds]
    ul = root(*(l for l, _h in bounds[:3]), bounds[3][1])[0]
    uh = root(*(h for _l, h in bounds[:3]), bounds[3][0])[1]
    uI = I(ul, uh)
    hI = aI + bI + cI - 3
    fu = 6 * kI * uI**2 + 2 * hI * uI + 2 * kI * (hI - 3)
    require(fu.lo > 0, "F_u sign on a span box")
    fas = [uI**2 + 2 * kI * uI + 2 * hI - 2 - vv * ww for vv, ww in ((bI, cI), (aI, cI), (aI, bI))]
    fk = 2 * uI**3 + 2 * (hI - 3) * uI + 8 * kI
    return D(uI, tuple(-x / fu for x in fas) + (-fk / fu,))


def polar_dual(bounds):
    a, b, c, k = [D(I(l, h), unit(i)) for i, (l, h) in enumerate(bounds)]
    return polar_generic(a, b, c, k, implicit_root(bounds), CD, D(1))


def polar_centered(bounds, eps: F):
    """Centered (mean-value) enclosures for the three reflection-span Gram matrices."""
    mid = [(l + h) / 2 for l, h in bounds]
    rad = [I(-(h - l) / 2, (h - l) / 2) for l, h in bounds]
    centre = polar([(m, m) for m in mid])
    out = []
    for (xm, ym, zm, _), (xd, yd, zd) in zip(centre, polar_dual(bounds)):
        enc = []
        for vm, vd in ((xm, xd), (ym, yd), (zm, zd)):
            e = vm
            for gi, ri in zip(vd.d, rad):
                e = e + gi * ri
            enc.append(e)
        xx = enc[0] - eps
        yy = enc[1] - eps
        zz = enc[2]
        de1 = xx * yy - zz**2
        dd = (xd - eps) * (yd - eps) - zd**2
        de2 = (xm - eps) * (ym - eps) - zm**2
        widths = []
        for gi, ri in zip(dd.d, rad):
            term = gi * ri
            de2 = de2 + term
            widths.append(term.hi)
        out.append((xx, max(de1.lo, de2.lo), widths))
    return out


def subcells(n: int, lo: F | None = None, hi: F | None = None) -> list[tuple[F, F]]:
    lo = ALO if lo is None else lo
    hi = AHI if hi is None else hi
    step = (hi - lo) / n
    return [(lo + j * step, lo + (j + 1) * step) for j in range(n)]


def angle_boxes(n: int) -> list[list[tuple[F, F]]]:
    if IS_TYPE_B:
        bc = subcells(n, BLO, AHI)
        return [[(A0, A1), bq, cq] for bq in bc for cq in bc]
    return [list(abox) for abox in product(subcells(n, ALO, AHI), repeat=3)]


# ---------------------------------------------------------------------------
# Verification blocks
# ---------------------------------------------------------------------------


def scalar_and_parameter_checks():
    k, u = I(KLO, KHI), I(ULO, UHI)
    x = F(31416, 10000) / ORDER_BOUND
    sx = x - x**3 / 6 + x**5 / 120
    require(4 * sx * sx < AHI - BLO, "angle domain contains orders >= ORDER_BOUND")
    if IS_TYPE_B:
        xl = F(3141592, 10**6) / DOMAIN_ID
        xh = F(3141593, 10**6) / DOMAIN_ID
        sl = xl - xl**3 / 6 + xl**5 / 120 - xl**7 / 5040
        sh = xh - xh**3 / 6 + xh**5 / 120
        require(0 < sl < sh < 1 and A0 < 4 - 4 * sh * sh and 4 - 4 * sl * sl < A1, "A_p contains 4cos^2(pi/p)")

    mono = overlap.part_a(DOMAIN_ID)
    count = mono["cells"]

    a = I(A0, A1) if IS_TYPE_B else I(ALO, AHI)
    b = c = I(BLO, AHI)
    h = a + b + c - 3
    oneshot = {
        "Fu": (6 * k * u**2 + 2 * h * u + 2 * k * (h - 3)).text(),
        "Fkappa": (2 * u**3 + 2 * (h - 3) * u + 8 * k).text(),
        "Fa": (u**2 + 2 * k * u + 2 * h - 2 - b * c).text(),
    }
    require(ff(*LOWS, KHI, ULO) < 0, "lower root endpoint")
    if IS_TYPE_B:
        require(ff(*HIGHS, KLO, UHI) > 0, "upper root endpoint")
    else:
        require(ff(*HIGHS, KLO, UHI) == 0, "upper root endpoint")
    require((k + u).lo > 0, "kappa + u positive")

    def y_at_corner(k0: F):
        aa, bb, cc = A0, BLO, AHI
        l, h0 = root(aa, bb, cc, k0)
        uu = I(l, h0)
        return cc + aa * bb - 2 - 2 * (aa + bb + cc - 3) - 2 * k0 * uu - uu**2

    y0, y1 = y_at_corner(KLO), y_at_corner(KHI)
    require(y0.lo > floorq(Y_AT_K1) and Y_AT_K1 > 0, "positive endpoint coordinate")
    require(y1.lo > floorq(Y_AT_KHI), "endpoint coordinate at upper kappa")

    delta = -u * (2 * k + u)
    require((k + u).lo > 0 and u.hi < 0, "Delta monotonicity")
    exact_delta = -UHI * (2 * KLO + UHI)
    require(exact_delta >= DELTA_LOW and delta.lo > 0, "Delta lower bound")
    require(DELTA_LOW / 8 > MINUS_DET_H_LOW, "determinant lower bound")
    g = 2 * k - u**3 + 3 * u
    require(g.lo > 0, "G positive on whole bracket")
    return {
        "broad_u_box": [str(ULO), str(UHI)],
        "root_surface_cells": count,
        "root_surface_bisections": mono["bisections"],
        "F_at_lower_root_endpoint": str(ff(*LOWS, KHI, ULO)),
        "Fu_whole_product_box": [str(z) for z in mono["F_u_on_product_box"]],
        "on_the_root_surface": {k_: [str(v[0]), str(v[1])] for k_, v in mono["on_the_root_surface"].items()},
        "on_the_root_surface_decimal": {k_: [float(v[0]), float(v[1])] for k_, v in mono["on_the_root_surface"].items()},
        "one_shot_whole_box_enclosures_not_used": oneshot,
        "Y_minimum_at_kappa_lo": y0.text(),
        "Y_minimum_at_kappa_hi": y1.text(),
        "Y_thresholds": [str(Y_AT_K1), str(Y_AT_KHI)],
        "Delta_exact_minimum_at_u_hi_kappa_lo": str(exact_delta),
        "minus_det_H_exact_lower_bound": str(DELTA_LOW / 8),
        "minus_det_H_usable_lower_bound": str(MINUS_DET_H_LOW),
        "G_whole_bracket": g.text(),
        "integer_order_bound_for_this_parameter_domain": ORDER_BOUND,
    }


def norm_bound(M) -> F:
    return F(
        max(sum(max(abs(z.r.lo), abs(z.r.hi)) + max(abs(z.i.lo), abs(z.i.hi)) for z in row) for row in M),
        SCALE,
    )


def full_box_norms():
    nb = {"HP": F(0), "J": F(0)}
    count = 0
    kcells = subcells(NORM_NK, KLO, KHI)
    for abox in angle_boxes(NORM_NA):
        for kb in kcells:
            _, ms = polar(list(abox) + [kb], details=True)
            for name in nb:
                nb[name] = max(nb[name], norm_bound(ms[name]))
            count += 1
    expected = (NORM_NA**2 if IS_TYPE_B else NORM_NA**3) * NORM_NK
    require(count == expected, "norm box exhaustion")
    require(nb["HP"] < HP_NORM and nb["J"] < J_NORM, "uniform Hermitian norm bounds")
    return {
        "boxes": count,
        "angle_subintervals_per_axis": NORM_NA,
        "kappa_subintervals": NORM_NK,
        "computed_absolute_row_bounds": {k: str(v) for k, v in nb.items()},
        "computed_absolute_row_bounds_decimal": {k: float(v) for k, v in nb.items()},
        "usable_spectral_norm_bounds": {"H": 3, "HP": HP_NORM, "J": J_NORM},
    }


def centered_form_self_test():
    """Consistency tests of forward differentiation and mean-value enclosures."""
    tests = 0
    side, ks = F(1, 400), F(1, 1000)
    if IS_TYPE_B:
        corners = [
            ((A0, BLO, BLO), KHI - ks),
            ((A0, AHI - side, BLO), KLO),
            ((A0, BLO, AHI - side), KHI - ks),
            ((A0, AHI - side, AHI - side), KLO),
        ]
    else:
        corners = [
            ((ALO, ALO, ALO), KHI - ks),
            ((AHI - side, ALO, ALO), KLO),
            ((ALO, AHI - side, AHI - side), KHI - ks),
            ((AHI - side,) * 3, KLO),
        ]

    for corner, kk in corners:
        box = ([(A0, A1)] + [(x, x + side) for x in corner[1:]] if IS_TYPE_B else [(x, x + side) for x in corner]) + [(kk, kk + ks)]
        a, b, c, k, u, _w, _g, _tau, _lam, _s = spectral(box)
        r1 = polar(box)
        r2 = polar_generic(a, b, c, k, u, C, I(1))
        require(all(x.lo == y.lo and x.hi == y.hi for p, q in zip(r1, r2) for x, y in zip(p[:3], q)), "generic body differs from polar")
        rd = polar_dual(box)
        require(all(x.lo == y.v.lo and x.hi == y.v.hi for p, q in zip(r1, rd) for x, y in zip(p[:3], q)), "dual value differs from polar")
        mid = [(l + h) / 2 for l, h in box]
        for i in range(4):
            p0, p1 = list(mid), list(mid)
            p0[i], p1[i] = box[i][0], box[i][1]
            f0 = polar([(x, x) for x in p0])
            f1 = polar([(x, x) for x in p1])
            hstep = box[i][1] - box[i][0]
            for nu in range(3):
                for q in range(3):
                    quot = (f1[nu][q] - f0[nu][q]) / I(hstep)
                    der = rd[nu][q].d[i]
                    require(quot.lo <= der.hi and der.lo <= quot.hi, "derivative enclosure test")
                    tests += 1
        cen = polar_centered(box, EPS_SPAN)
        for pt in ([l for l, _h in box], [h for _l, h in box], mid):
            fp = polar([(x, x) for x in pt])
            for nu in range(3):
                xx = fp[nu][0] - EPS_SPAN
                require(xx.lo <= cen[nu][0].hi and cen[nu][0].lo <= xx.hi, "centered value test")
                de = (fp[nu][0] - EPS_SPAN) * (fp[nu][1] - EPS_SPAN) - fp[nu][2] ** 2
                require(de.hi >= cen[nu][1], "centered determinant test")
                tests += 1

    tiny = F(1, 2**18)
    widest = 0
    if IS_TYPE_B:
        sharp_cases = [
            ((A0, (BLO + AHI) / 2, AHI - F(1, 100)), KLO + (KHI - KLO) / 3),
            ((A0, AHI - tiny, F(399, 100)), KHI - tiny),
            ((A1 - tiny, BLO, BLO), KLO),
        ]
    else:
        sharp_cases = [
            ((F(3901, 1000), F(3950, 1000), F(3990, 1000)), F(1037, 1000)),
            ((ALO, AHI - tiny, F(63, 16)), KHI - tiny),
            ((AHI - tiny, ALO, ALO), KLO),
        ]

    for corner, kk in sharp_cases:
        box = [(x, x + tiny) for x in corner] + [(kk, kk + tiny)]
        rd = polar_dual(box)
        mid = [(l + h) / 2 for l, h in box]
        for i in range(4):
            p0, p1 = list(mid), list(mid)
            p0[i], p1[i] = box[i][0], box[i][1]
            f0 = polar([(x, x) for x in p0])
            f1 = polar([(x, x) for x in p1])
            for nu in range(3):
                for q in range(3):
                    quot = (f1[nu][q] - f0[nu][q]) / I(tiny)
                    der = rd[nu][q].d[i]
                    require(quot.lo <= der.hi and der.lo <= quot.hi, "sharp derivative test")
                    widest = max(widest, der.hi - der.lo, quot.hi - quot.lo)
                    tests += 1
    require(widest < floorq(F(1, 100)), "derivative test is not sharp")

    acells = subcells(SPAN_NA, BLO, AHI)
    kcells = subcells(SPAN_NK, KLO, KHI)
    if IS_TYPE_B:
        grid_cases = [
            ((0, 0), SPAN_NK - 1),
            ((SPAN_NA - 1, 0), SPAN_NK - 1),
            ((0, SPAN_NA - 1), SPAN_NK - 1),
            ((SPAN_NA - 1, SPAN_NA - 1), 0),
            ((5, 2), SPAN_NK // 2),
            ((SPAN_NA - 1, SPAN_NA - 1), SPAN_NK - 1),
        ]
    else:
        grid_cases = [
            ((0, 0, 0), SPAN_NK - 1),
            ((SPAN_NA - 1, 0, 0), SPAN_NK - 1),
            ((0, 0, SPAN_NA - 1), SPAN_NK - 1),
            ((SPAN_NA - 1,) * 3, 0),
            ((3, 5, 2), 11),
            ((0, SPAN_NA - 1, SPAN_NA - 1), SPAN_NK - 1),
        ]

    for index, jk in grid_cases:
        box = ([(A0, A1)] if IS_TYPE_B else []) + [acells[q] for q in index] + [kcells[jk]]
        cen = polar_centered(box, EPS_SPAN)
        points = [list(pt) for pt in product(*box)] + [[(l + h) / 2 for l, h in box]]
        for pt in points:
            fp = polar([(x, x) for x in pt])
            for nu in range(3):
                xx = fp[nu][0] - EPS_SPAN
                require(xx.lo <= cen[nu][0].hi and cen[nu][0].lo <= xx.hi, "grid centered value test")
                de = (fp[nu][0] - EPS_SPAN) * (fp[nu][1] - EPS_SPAN) - fp[nu][2] ** 2
                require(de.hi >= cen[nu][1], "grid centered determinant test")
                tests += 1

    x = D(I(F(3, 2), F(7, 4)), (I(1), ZERO, ZERO, ZERO))
    y = x.sqrt() * x**3 / (1 + x * x) - x.inv()
    for q in (F(3, 2), F(25, 16), F(7, 4)):
        s_v = I(q).sqrt()
        t_v = I(q)
        exact = (F(7, 2) * t_v**2 * s_v * (1 + t_v * t_v) - s_v * t_v**3 * 2 * t_v) / ((1 + t_v * t_v) ** 2) + 1 / (t_v * t_v)
        require(exact.lo <= y.d[0].hi and y.d[0].lo <= exact.hi, "D calculus test")
        tests += 1
    return {"status": "PASS", "necessary_condition_tests": tests}


def certify_reflection_spans():
    minimum = [F(10**9)] * 6
    checksum = hashlib.sha256()
    count = splits = maxdepth = 0
    eps = EPS_SPAN
    acells = subcells(SPAN_NA, BLO, AHI)
    kcells = subcells(SPAN_NK, KLO, KHI)
    idx_iter = product(range(SPAN_NA), repeat=2) if IS_TYPE_B else product(range(SPAN_NA), repeat=3)
    for indices in idx_iter:
        if (IS_TYPE_B and indices[1] == 0) or (not IS_TYPE_B and indices[1] == 0 and indices[2] == 0):
            print("SPAN", indices, count, flush=True)
        abox = ([(A0, A1)] if IS_TYPE_B else []) + [acells[j] for j in indices]
        for j in range(SPAN_NK):
            stack = [(abox + [kcells[j]], 0)]
            while stack:
                box, depth = stack.pop()
                rows = polar_centered(box, eps)
                if all(xx.lo > 0 and de > 0 for xx, de, _ in rows):
                    for nu, (xx, de, _) in enumerate(rows):
                        vals = [F(xx.lo, SCALE), F(de, SCALE)]
                        for q, value in enumerate(vals):
                            minimum[2 * nu + q] = min(minimum[2 * nu + q], value)
                        checksum.update(f"{box}:{depth}:{nu}:{','.join(map(str, vals))}\n".encode())
                    count += 1
                    maxdepth = max(maxdepth, depth)
                    continue
                require(depth < 12, "uncertified reflection-span matrix")
                worst = min(rows, key=lambda r: r[1])
                axis = max(range(4), key=lambda q: worst[2][q])
                l, h = box[axis]
                m = (l + h) / 2
                for piece in ((l, m), (m, h)):
                    nb = list(box)
                    nb[axis] = piece
                    stack.append((nb, depth + 1))
                splits += 1
    expected = (SPAN_NA**2 if IS_TYPE_B else SPAN_NA**3) * SPAN_NK + splits
    require(count == expected, "reflection box exhaustion")
    return {
        "status": "PASS",
        "boxes": count,
        "real_two_by_two_matrices": 3 * count,
        "base_angle_subintervals_per_axis": SPAN_NA,
        "base_kappa_subintervals": SPAN_NK,
        "adaptive_bisections": splits,
        "maximum_bisection_depth": maxdepth,
        "certified_span_lower_bound": str(eps),
        "minimum_shifted_diagonal_and_determinant_by_span": {
            name: [str(minimum[2 * i]), str(minimum[2 * i + 1])] for i, name in enumerate(("SR", "RC", "SC"))
        },
        "minimum_shifted_diagonal_and_determinant_by_span_decimal": {
            name: [float(minimum[2 * i]), float(minimum[2 * i + 1])] for i, name in enumerate(("SR", "RC", "SC"))
        },
        "rational_bound_stream_sha256": checksum.hexdigest(),
    }


def certify_rotation_scalars():
    groups = ("order_ge_QMIN", "order_p") if IS_TYPE_B else ("symmetric",)
    names = ("g", "j", "p", "beta", "d1", "alpha", "2j-1-4tau*p", "x^2", "gamma_A") if IS_TYPE_B else ("g", "j", "p", "beta", "d1", "alpha", "2j-1-4tau*p", "x^2")
    out = {}
    total = 0
    for group in groups:
        minimum = [F(10**9)] * len(names)
        maximum = [F(-(10**9))] * len(names)
        count = splits = base = 0
        for index in range(ROT_NK):
            box = list(ANG) + [(KLO + F(index, 1000), KLO + F(index + 1, 1000))]
            _a, _b, _c, k, u0, _w0, _g0, tau, _lam, _s = spectral(box)
            if group == "order_p":
                nt = 1
                tq = [A0, A1]
                olo, ohi = (BLO, BLO), (AHI, AHI)
                tw = A1 - A0
            elif group == "order_ge_QMIN":
                nt = ROT_NT
                tq = [BLO + (AHI - BLO) * q / nt for q in range(nt + 1)]
                olo, ohi = (A0, BLO), (A1, AHI)
                tw = AHI - BLO
            else:
                nt = ROT_NT
                tq = [ALO + (AHI - ALO) * q / nt for q in range(nt + 1)]
                olo, ohi = (ALO, ALO), (AHI, AHI)
                tw = AHI - ALO

            stack = []
            for q in range(nt):
                ulq = floorq(root(tq[q], *olo, box[3][1])[0])
                uhq = ceilq(root(tq[q + 1], *ohi, box[3][0])[1])
                require(u0.lo <= ulq <= uhq <= u0.hi, "t-dependent root range inside box range")
                ucuts = [ulq + (uhq - ulq) * p // ROT_NU for p in range(ROT_NU)] + [uhq]
                stack += [(ucuts[p], ucuts[p + 1], floorq(tq[q]), ceilq(tq[q + 1]), 0) for p in range(ROT_NU)]
            base += nt * ROT_NU

            while stack:
                ul, uh, tl, th, depth = stack.pop()
                u = I(ul, uh, raw=True)
                t = I(tl, th, raw=True)
                w = (4 - u * u).sqrt()
                g = 2 * k - u**3 + 3 * u
                ok = g.lo > 0
                if ok:
                    pv = u * (4 - t - u * u) / (2 * g)
                    jv = w * (k * (t + u * u - 2) + u * (t - 1)) / (2 * g)
                    ee = (2 * k + u) ** 2 + (t - 4) * (2 * k * u + t)
                    beta = (k + u) * (t + u * u - 4) * ee * w * ((k + u) * w + 2 * tau * u) / (t * g * g)
                    d1 = (2 * jv + 1) * (2 * jv - 1 - 4 * tau * pv)
                    alpha = d1 + 1 + 4 * tau - beta
                    x2 = jv + tau - (1 - pv) ** 2 / 4
                    if group == "order_p":
                        gam = beta + (alpha - 1 - 4 * tau) * (4 - t) / 4
                        ok = (
                            pv.lo > 0
                            and pv.hi < floorq(P_HIGH)
                            and beta.lo > 0
                            and alpha.lo > floorq(ALPHA_A)
                            and d1.lo > floorq(D1_A)
                            and x2.lo > 0
                            and gam.lo > ceilq(GAMMA_A)
                        )
                    else:
                        gam = beta + (alpha - 1 - 4 * tau) * (4 - t) / 4 if IS_TYPE_B else None
                        ok = (
                            jv.lo > floorq(J_LOW)
                            and pv.lo > 0
                            and pv.hi < floorq(P_HIGH)
                            and beta.lo > ceilq(BETA_LOW)
                            and alpha.lo > floorq(ALPHA_LOW)
                            and d1.lo > floorq(D1_LOW)
                            and x2.lo > 0
                        )
                if ok:
                    values = [g, jv, pv, beta, d1, alpha, 2 * jv - 1 - 4 * tau * pv, x2]
                    if IS_TYPE_B:
                        values.append(gam)
                    for i, value in enumerate(values):
                        minimum[i] = min(minimum[i], F(value.lo, SCALE))
                        maximum[i] = max(maximum[i], F(value.hi, SCALE))
                    count += 1
                    continue
                require(depth < 40, "rotation coefficients")
                if (uh - ul) * (ceilq(tw) - floorq(0)) * ROT_NU >= (th - tl) * (u0.hi - u0.lo) * nt and uh - ul > 1:
                    m = (ul + uh) // 2
                    stack += [(ul, m, tl, th, depth + 1), (m, uh, tl, th, depth + 1)]
                elif th - tl > 1:
                    m = (tl + th) // 2
                    stack += [(ul, uh, tl, m, depth + 1), (ul, uh, m, th, depth + 1)]
                else:
                    m = (ul + uh) // 2
                    require(ul < m < uh, "rotation cell cannot be bisected")
                    stack += [(ul, m, tl, th, depth + 1), (m, uh, tl, th, depth + 1)]
                splits += 1

        require(count == base + splits, "rotation box exhaustion")
        total += count
        out[group] = {
            "boxes": count,
            "adaptive_bisections": splits,
            "bounds": {name: [str(l), str(h)] for name, l, h in zip(names, minimum, maximum)},
            "bounds_decimal": {name: [float(l), float(h)] for name, l, h in zip(names, minimum, maximum)},
        }

    require(1 + 4 * (KHI**2 - 1) < ALPHA_A, "negative constant term bound")
    require(1 + 4 * (KHI**2 - 1) < ALPHA_LOW, "alpha dominates constant term")
    if IS_TYPE_B:
        require(0 < 4 - A1 and P_HIGH < 1, "group of order p: V <= 4/(4-a); xi < 1")
    return {
        "status": "PASS",
        "kappa_slabs": ROT_NK,
        "base_u_t_grid": [ROT_NU, ROT_NT],
        "boxes": total,
        "groups": out,
        "constant_term_1+4tau_upper": str(1 + 4 * (KHI**2 - 1)),
    }


def exact_matrix_checks():
    a, b, c, s, sb, X = sp.symbols("a b c s sb X")
    I3 = sp.eye(3)
    H = sp.Matrix([[2 * a * c, -a * c, sb], [-a * c, 2 * a, -a], [s, -a, 2]])
    S = sp.Matrix([[1, -1, sb / (a * c)], [0, -1, 0], [0, 0, -1]])
    R = sp.Matrix([[-1, 0, 0], [-c, 1, -1], [0, 0, -1]])
    C0 = sp.Matrix([[-1, 0, 0], [0, -1, 0], [s, -a, 1]])
    gb = sp.groebner([s * sb - a * b * c], s, sb, a, b, c, X)

    def zero(expr) -> bool:
        num = sp.fraction(sp.cancel(expr))[0]
        return gb.reduce(sp.expand(num))[1] == 0

    def star(M):
        return M.T.xreplace({s: sb, sb: s})

    count = 0

    def eqm(Xm, Ym, label: str) -> None:
        nonlocal count
        require(all(zero(x - y) for x, y in zip(Xm, Ym)), label)
        count += 1

    for label, M in (("S", S), ("R", R), ("C", C0)):
        eqm(M * M, I3, label + " involution")
        eqm(star(M) * H * M, H, label + " unitarity")
        require(zero(M.det() - 1), label + " determinant")
        count += 1

    B = S * R * C0
    Brecord = sp.Matrix([[1 - b - c + s, 1 - a + sb / c, 1 - sb / (a * c)], [s - c, 1 - a, 1], [s, -a, 1]])
    eqm(B, Brecord, "raw B formula")
    HB = sp.Matrix(
        [
            [a * c * (-b - c + s + 2), -a * (a * c - c - sb), a * c - sb],
            [-a * (-b * c - c * c + c * s + 3 * c - s), a * (a * c - a - c - sb + 2), -a * c + a + sb],
            [a * c - a * s - b * s - c * s + s * s + 3 * s, a * a + a * b - a * s - 3 * a + s, -a - b + s + 2],
        ]
    )
    eqm(H * B, HB, "HB formula used by interval evaluator")
    h = a + b + c - 3
    require(zero(B.charpoly(X).as_expr() - (X**3 - (s - h) * X**2 + (sb - h) * X - 1)), "characteristic polynomial")
    count += 1
    Y = sp.symbols("Y")
    delt = 2 * a + 2 * b + c - a * b - 4 + Y
    detcheck = gb.reduce(sp.expand(H.det()))[1] + a * a * c * delt
    require(sp.expand(detcheck.subs(sb, c + a * b - 4 - Y - s)) == 0, "raw Hermitian determinant")
    count += 1
    k, u, w = sp.symbols("k u w", real=True)
    require(sp.expand(delt.subs(Y, c + a * b - 2 - 2 * h - 2 * k * u - u * u) + u * (2 * k + u)) == 0, "Delta identity")
    count += 1
    lam = (u + sp.I * w) / 2
    lb = (u - sp.I * w) / 2
    ss = h + 2 * k * lam + lb**2
    ssb = h + 2 * k * lb + lam**2
    ff0 = 2 * k * u**3 + h * u**2 + 2 * k * (h - 3) * u + h**2 - 2 * h + 4 * k * k + 1 - a * b * c

    def redw(expr):
        return sp.rem(sp.expand(expr), w * w - (4 - u * u), w)

    require(redw(ss * ssb - a * b * c - ff0) == 0, "spectral physical equation")
    count += 1
    require(redw(ss + ssb - (c + a * b - 4 - (c + a * b - 2 - 2 * h - 2 * k * u - u * u))) == 0, "height identity")
    count += 1
    require(redw(lam * lb - 1) == 0, "unit phase")
    count += 1
    spectral_char = (X - lb**2) * (X * X - 2 * k * lam * X + lam**2)
    require(redw(spectral_char - (X**3 - (ss - h) * X * X + (ssb - h) * X - 1)) == 0, "spectral characteristic factorization")
    count += 1
    require(redw(lam**3 + lb**3 - (u**3 - 3 * u)) == 0, "projector denominator")
    count += 1
    require(redw((lb**3 - lam**3) / (2 * sp.I) - w * (1 - u * u) / 2) == 0, "J reference coefficient")
    count += 1
    t = sp.symbols("t", real=True)
    gap = 2 * k - u**3 + 3 * u
    pv = u * (4 - t - u * u) / (2 * gap)
    jv = w * (k * (t + u * u - 2) + u * (t - 1)) / (2 * gap)
    traceexpr = -2 * sp.I * lam * jv + 2 * (lb**2 - k * lam) * pv - lb**2 - (t - 1)
    require(redw(sp.fraction(sp.cancel(traceexpr))[0]) == 0, "reflection trace invariants")
    count += 1
    aa, bb, cc, kk, uu = sp.symbols("aa bb cc kk uu")
    Fs = ff(aa, bb, cc, kk, uu)
    hh = aa + bb + cc - 3
    require(sp.expand(sp.diff(Fs, uu) - (6 * kk * uu**2 + 2 * hh * uu + 2 * kk * (hh - 3))) == 0, "F_u")
    count += 1
    require(sp.expand(sp.diff(Fs, kk) - (2 * uu**3 + 2 * (hh - 3) * uu + 8 * kk)) == 0, "F_kappa")
    count += 1
    for var, (v1, v2) in ((aa, (bb, cc)), (bb, (aa, cc)), (cc, (aa, bb))):
        require(sp.expand(sp.diff(Fs, var) - (uu**2 + 2 * kk * uu + 2 * hh - 2 - v1 * v2)) == 0, "F_angle")
        count += 1
    return {"status": "PASS", "exact_identity_groups": count}


def exact_rotation_reconstruction():
    """Reconstruct the first two rotation determinants over a formal quadratic extension."""
    from sympy.polys.domains import QQ_I
    from sympy.polys.rings import ring

    rr, p, j, k, z = ring("p,j,k,z", QQ_I)
    ii = rr(QQ_I(0, 1))
    tau = k * k - 1
    xx = j + tau - (1 - p) ** 2 / 4

    class E:
        __slots__ = ("a", "b")

        def __init__(self, a=0, b=0):
            self.a, self.b = rr(a), rr(b)

        def __add__(self, v):
            v = v if isinstance(v, E) else E(v)
            return E(self.a + v.a, self.b + v.b)

        __radd__ = __add__

        def __neg__(self):
            return E(-self.a, -self.b)

        def __sub__(self, v):
            return self + -v if isinstance(v, E) else self + E(-v)

        def __rsub__(self, v):
            return -self + v

        def __mul__(self, v):
            v = v if isinstance(v, E) else E(v)
            return E(self.a * v.a + xx * self.b * v.b, self.a * v.b + self.b * v.a)

        __rmul__ = __mul__

    def mat(A):
        return [[E(e) for e in row] for row in A]

    def mm(A, B):
        return [[sum((x * y for x, y in zip(row, col)), E()) for col in zip(*B)] for row in A]

    def sub(A, B):
        return [[x - y for x, y in zip(row, col)] for row, col in zip(A, B)]

    def sc(A, q):
        return [[x * q for x in row] for row in A]

    def tr(A):
        return sum((A[q][q] for q in range(3)), E())

    def eqm(A, B, label: str) -> None:
        require(all(not e.a and not e.b for row in sub(A, B) for e in row), label)

    Id = mat([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    A = mat([[0, 0, 1], [0, 0, 0], [-tau, 0, 0]])
    P = mat([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    H = mat([[0, 0, 1], [0, p, 0], [1, 0, 0]])
    v = [[E(1)], [E(1)], [E((1 - p) / 2, ii)]]
    vb = [[E(1), E(1), E((1 - p) / 2, -ii)]]
    C0 = sub(sc(mm(mm(v, vb), H), 2), Id)
    eqm(mm(C0, C0), Id, "universal reflection involution")
    eqm(mm(A, A), sc(sub(Id, P), -tau), "universal A square")
    B = mat([[k * z**3, 0, -ii * z**3], [0, 1, 0], [ii * tau * z**3, 0, k * z**3]])
    Bi = mat([[k, 0, ii], [0, z**3, 0], [-ii * tau, 0, k]])
    eqm(mm(B, Bi), sc(Id, z**3), "universal B inverse")
    Ar = mm(mm(C0, A), C0)
    Pr = mm(mm(C0, P), C0)
    value1 = -(E(1 + 2 * tau) - tr(mm(A, Ar)) + tau * (tr(mm(P, Ar)) + tr(mm(A, Pr))))
    BA = mm(mm(B, Ar), Bi)
    BP = mm(mm(B, Pr), Bi)
    value2 = -(E(z**3 * (1 + 2 * tau)) - tr(mm(Ar, BA)) + tau * (tr(mm(Pr, BA)) + tr(mm(Ar, BP))))
    require(not value1.b and not value2.b, "uneliminated universal square root")
    polys = [sp.expand(value1.a.as_expr()), sp.expand(value2.a.as_expr() / z.as_expr() ** 3)]
    pp, jj, kk, zz = sp.symbols("p j k z")
    require(sp.expand(polys[0] - (2 * jj + 1) * (2 * jj - 1 - 4 * (kk * kk - 1) * pp)) == 0, "first rotation determinant formula")
    u, w, t = sp.symbols("u w t")
    by: dict[int, object] = {}
    for term in sp.Add.make_args(polys[1]):
        degree = int(term.as_powers_dict().get(zz, 0))
        by[degree] = by.get(degree, 0) + term / zz**degree
    require(set(by) <= {-3, 0, 3}, "second rotation phase degrees")
    aa, bb = by.get(3, 0), by.get(-3, 0)
    d2 = by.get(0, 0) + (aa + bb) * (u**3 - 3 * u) / 2 + sp.I * (aa - bb) * w * (u * u - 1) / 2
    gap = 2 * kk - u**3 + 3 * u
    pv = u * (4 - t - u * u) / (2 * gap)
    jv = w * (kk * (t + u * u - 2) + u * (t - 1)) / (2 * gap)
    d2 = sp.cancel(d2.subs({pp: pv, jj: jv}))
    d0 = -(4 * kk * kk - 3)
    d1 = (2 * jv + 1) * (2 * jv - 1 - 4 * (kk * kk - 1) * pv)
    ee = (2 * kk + u) ** 2 + (t - 4) * (2 * kk * u + t)
    beta = (kk + u) * (t + u * u - 4) * ee * w * ((kk + u) * w + 2 * (kk * kk - 1) * u) / (t * gap**2)
    check = sp.fraction(sp.cancel(d2 - d0 - t * (d1 - d0) - t * (t - 1) * beta))[0]
    require(sp.rem(sp.expand(check), w * w - (4 - u * u), w) == 0, "second rotation and beta reconstruction")
    return {
        "status": "PASS",
        "universal_determinants_reconstructed": [1, 2],
        "second_determinant_phase_exponents": sorted(by),
        "beta_formula_reconstructed": True,
    }


def quantitative_constants():
    N = LOG2_DELTA
    nH = 3
    nK = J_NORM + 2
    nP0 = 2 * nK
    require(F(nH, 2) + J_NORM < nK, "K = J + H/2 norm")
    reflection_e2 = (
        9 * 3 * nP0**2
        + 4 * nK * 9 * (3 * nP0 + nP0)
        + 4 * 3 * (3 * nK * 3 * nP0 + 3 * nP0 * nK)
        + 4 * (9 * nK**2 + (3 * nK) ** 2)
    )
    require(reflection_e2 == 244944 or (HP_NORM, J_NORM) != (8, 16), "reflection e2 transcription")
    log_ref = reflection_e2.bit_length()
    require(reflection_e2 < 2**log_ref, "reflection e2 bound")
    reflection_det = (2 * EPS_SPAN) ** 2 * MINUS_DET_H_LOW
    require(reflection_det / 2**log_ref > F(1, 2**N), "reflection eigenvalue bound")
    nK0 = J_NORM + nH
    rotation_e2 = 3 * nK0**2 + 3 * 128**2 * J_NORM**2 + 12 * nK0 * J_NORM * 128**2
    log_rot = rotation_e2.bit_length()
    require(rotation_e2 < 2**log_rot, "rotation e2 bound")
    require(2 * (1 + 25 + 26) == 104 and 104 < 128, "rotation power norm")
    if IS_TYPE_B:
        require(BETA_LOW * (DELTA_LOW / 8) > ROT_DET and GAMMA_A * (DELTA_LOW / 8) > ROT_DET, "rotation determinant bound")
    else:
        require(BETA_LOW * (DELTA_LOW / 8) > ROT_DET, "rotation determinant bound")
    require(ROT_DET / 2**log_rot > F(1, 2**N), "rotation eigenvalue bound")
    lift = 2 ** (N + 1)
    shift = (nH + HP_NORM) * lift
    log_shift = shift.bit_length()
    require(shift < 2**log_shift, "uniform B shift cutoff")
    kf = 2 + 2 * HP_NORM * 2**N
    require(kf < 2**log_shift, "boundary k/f bound")
    logC = log_shift + 1
    require(KHI**2 - 1 < 1 and 1 + 2 ** (2 * log_shift) < 2 ** (2 * logC), "boundary h/f bound")
    r0 = logC + 2
    log_lip = r0 + 6
    require(1 + logC * 2**r0 < 2**log_lip, "boundary Lipschitz constant")
    x_in = F(31416, 10000) / ORDER_BOUND
    s_in = x_in - x_in**3 / 6 + x_in**5 / 120
    if IS_TYPE_B:
        require(4 * s_in * s_in <= AHI - BLO, "integer angle inclusion")
    else:
        x_out = F(31415, 10000) / (ORDER_BOUND - 1)
        s_out = x_out - x_out**3 / 6
        require(4 * s_in * s_in <= AHI - ALO and 4 * s_out * s_out > AHI - ALO, "integer angle inclusion")
    require(4 * F(22, 7) ** 2 < 40, "4 pi^2 < 40")
    return {
        "positive_sum_eigenvalue_lower_bound": str(F(1, 2**N)),
        "positive_sum_eigenvalue_log2": -N,
        "reflection_q_squared_e2_upper": reflection_e2,
        "reflection_e2_log2_bound": log_ref,
        "reflection_q_squared_det_lower": str(reflection_det),
        "reflection_eigenvalue_lower": str(reflection_det / 2**log_ref),
        "rotation_e2_over_V_squared_upper": rotation_e2,
        "rotation_e2_log2_bound": log_rot,
        "rotation_det_over_V_squared_lower": str(ROT_DET),
        "rotation_eigenvalue_lower": str(ROT_DET / 2**log_rot),
        "safe_disjoint_shift_cutoff_log2": log_shift,
        "boundary_hstar_over_f_log2": logC,
        "boundary_r0_log2": -r0,
        "boundary_log_height_Lipschitz_constant_log2": log_lip,
        "integer_order_bound": ORDER_BOUND,
    }


def arithmetic_rejection_tests():
    tests = 0
    for lo, hi in ((F(-7, 3), F(2, 5)), (F(1, 7), F(11, 9)), (F(-5), F(-1, 3))):
        x = I(lo, hi)
        require(F(x.lo, SCALE) <= lo <= hi <= F(x.hi, SCALE), "input containment")
        y = I(F(-2, 7), F(4, 9))
        prod = x * y
        vals = [q * r for q in (lo, hi) for r in (F(-2, 7), F(4, 9))]
        require(F(prod.lo, SCALE) <= min(vals) and F(prod.hi, SCALE) >= max(vals), "product containment")
        sq = x**2
        vals = [lo * lo, hi * hi]
        minimum = 0 if lo <= 0 <= hi else min(vals)
        require(F(sq.lo, SCALE) <= minimum and F(sq.hi, SCALE) >= max(vals), "square containment")
        if not lo <= 0 <= hi:
            inv = x.inv()
            require(F(inv.lo, SCALE) <= 1 / hi and F(inv.hi, SCALE) >= 1 / lo, "reciprocal containment")
        tests += 1
    for l, h in ((F(1, 7), F(4, 3)), (F(0), F(2)), (F(4), F(4))):
        z = I(l, h).sqrt()
        require(F(z.lo, SCALE) ** 2 <= l and F(z.hi, SCALE) ** 2 >= h, "sqrt containment")
        tests += 1

    rejected = []

    def reject(name: str, fun) -> None:
        try:
            fun()
        except (ArithmeticError, ValueError):
            rejected.append(name)
        else:
            raise ArithmeticError("false premise accepted: " + name)

    reject("reversed interval", lambda: I(2, 1))
    reject("division across zero", lambda: I(-1, 1).inv())
    reject("negative square root", lambda: I(-1, 2).sqrt())
    reject("false strict matrix sign", lambda: require(I(-1, 1).lo > 0, "negative sign"))
    reject("invalid spectral root bracket", lambda: root(F(4), F(4), F(4), F(2)))
    if IS_TYPE_B:
        reject("root below bracket", lambda: root(F(33, 10), F(33, 10), F(33, 10), KHI))
    else:
        reject("root below bracket", lambda: root(ALO - F(1, 5), ALO, ALO, KHI))
    reject("dual division across zero", lambda: D(I(-1, 1)).inv())
    reject("dual negative square root", lambda: D(I(-1, 2)).sqrt())
    return {"status": "PASS", "exact_arithmetic_test_groups": tests, "false_premises_rejected": rejected}


def atomic_json(path: Path, report: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, choices=ALL_DOMAINS, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip", default="", help="comma-separated block names to skip (testing only)")
    args = parser.parse_args()
    configure(args.domain)
    if args.output is None:
        args.output = Path(f"peripheral_collar_{DOMAIN_ID}.json")
    skip = set(filter(None, args.skip.split(",")))
    start = perf_counter()
    report = {
        "status": "RUNNING",
        "domain": DOMAIN_ID,
        "type": "type_b" if IS_TYPE_B else "symmetric",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "sympy_version": sp.__version__,
        "dyadic_precision_bits": 48,
    }
    try:
        for name, fn in (
            ("arithmetic", arithmetic_rejection_tests),
            ("matrix_identities", exact_matrix_checks),
            ("rotation_reconstruction", exact_rotation_reconstruction),
            ("parameters", scalar_and_parameter_checks),
            ("norms", full_box_norms),
            ("centered_form_self_test", centered_form_self_test),
            ("rotation_scalars", certify_rotation_scalars),
            ("quantitative_constants", quantitative_constants),
            ("reflection_spans", certify_reflection_spans),
        ):
            if name in skip:
                report[name] = {"status": "SKIPPED"}
                print("SKIP", name, flush=True)
                continue
            if name == "parameters":
                sp.core.cache.clear_cache()
                gc.collect()
                gc.disable()
            block_start = perf_counter()
            report[name] = fn()
            print("PASS", name, "seconds", round(perf_counter() - block_start, 3), flush=True)
            print(json.dumps(report[name], sort_keys=True), flush=True)
        report["status"] = "PERIPHERAL_COLLAR_VERIFIED" if not skip else "PARTIAL_RUN_BLOCKS_SKIPPED"
    except BaseException as exc:
        report["status"] = "FAIL"
        report["error"] = repr(exc)
        raise
    finally:
        gc.enable()
        report["elapsed_seconds"] = round(perf_counter() - start, 3)
        atomic_json(args.output, report)
    print(report["status"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
