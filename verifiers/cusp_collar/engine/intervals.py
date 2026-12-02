"""Outward binary64 real and complex interval arithmetic.

Every endpoint is an IEEE-754 binary64 dyadic rational. All elementary
operations round outward via ``np.nextafter`` after IEEE-754 round-to-nearest
evaluation.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np

np.seterr(over="raise", invalid="raise", divide="raise", under="ignore")


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


@lru_cache(None)
def qbound(s: str) -> tuple[float, float]:
    q = Fraction(s)
    f = float(q)
    fq = Fraction(f)
    a = float(down(f)) if fq > q else f
    b = float(up(f)) if fq < q else f
    if not np.isfinite(a) or not np.isfinite(b) or not Fraction(a) <= q <= Fraction(b):
        raise ArithmeticError("invalid rational enclosure")
    return a, b


class I:
    """Outward-rounded real binary64 interval (scalar or NumPy array)."""

    __array_priority__ = 1000

    def __init__(self, lo=0, hi=None):
        if isinstance(lo, I):
            self.l, self.h = lo.l, lo.h
            return
        if isinstance(lo, (Fraction, str)):
            a, b = qbound(str(lo))
            if hi is not None:
                b = qbound(str(hi))[1]
            if a > b:
                raise ArithmeticError("invalid rational interval")
            self.l = np.asarray(a)
            self.h = np.asarray(b)
            return
        self.l = np.asarray(lo, dtype=float)
        self.h = np.asarray(lo if hi is None else hi, dtype=float)

    def __add__(self, b):
        if isinstance(b, C):
            return C(self) + b
        b = I(b)
        return I(down(self.l + b.l), up(self.h + b.h))

    __radd__ = __add__

    def __neg__(self):
        return I(-self.h, -self.l)

    def __sub__(self, b):
        return self + -b if isinstance(b, (I, C)) else self + -I(b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        if isinstance(b, C):
            return C(self) * b
        b = I(b)
        aa = self.l * b.l
        bb = self.l * b.h
        cc = self.h * b.l
        dd = self.h * b.h
        return I(
            down(np.minimum(np.minimum(aa, bb), np.minimum(cc, dd))),
            up(np.maximum(np.maximum(aa, bb), np.maximum(cc, dd))),
        )

    __rmul__ = __mul__

    def inv(self):
        if np.any((self.l <= 0) & (self.h >= 0)):
            raise ArithmeticError("zero interval denominator")
        return I(down(1 / self.h), up(1 / self.l))

    def __truediv__(self, b):
        return self * I(b).inv()

    def __rtruediv__(self, b):
        return I(b) * self.inv()

    def square(self):
        low = np.where((self.l <= 0) & (self.h >= 0), 0, np.minimum(self.l * self.l, self.h * self.h))
        return I(np.maximum(0, down(low)), up(np.maximum(self.l * self.l, self.h * self.h)))

    def __pow__(self, n: int):
        if n < 0:
            return self.inv() ** (-n)
        if n == 0:
            return I(1)
        if n == 1:
            return self
        return (self.square() ** (n // 2)) * (self if n % 2 else 1)

    def sqrt(self):
        if np.any(self.l < 0):
            raise ArithmeticError("negative sqrt")
        return I(np.maximum(0, down(np.sqrt(self.l))), up(np.sqrt(self.h)))

    def __getitem__(self, k):
        return I(self.l[k], self.h[k])

    def reshape(self, *shape):
        return I(self.l.reshape(*shape), self.h.reshape(*shape))

    def absmax(self):
        return np.maximum(abs(self.l), abs(self.h))

    def middle(self):
        return self.l / 2 + self.h / 2

    def __repr__(self):
        return f"I({self.l},{self.h})"


class C:
    """Outward-rounded rectangular complex binary64 interval."""

    __array_priority__ = 1000

    def __init__(self, r=0, i=0):
        if isinstance(r, C):
            self.r, self.i = r.r, r.i
            return
        rr, ii = I(r), I(i)
        rl, rh, il, ih = np.broadcast_arrays(rr.l, rr.h, ii.l, ii.h)
        self.r, self.i = I(rl, rh), I(il, ih)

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
        if not isinstance(b, C):
            return C(self.r * b, self.i * b)
        return C(self.r * b.r - self.i * b.i, self.r * b.i + self.i * b.r)

    __rmul__ = __mul__

    def __truediv__(self, b):
        if not isinstance(b, C):
            return C(self.r / b, self.i / b)
        return self * b.bar() / (b.r.square() + b.i.square())

    def __pow__(self, n: int):
        if n < 0:
            return (C(1) / self) ** (-n)
        o = C(1)
        for _ in range(n):
            o = o * self
        return o

    def bar(self):
        return C(self.r, -self.i)

    def norm2(self):
        return self.r.square() + self.i.square()

    def __getitem__(self, k):
        return C(self.r[k], self.i[k])

    def reshape(self, *sh):
        return C(self.r.reshape(*sh), self.i.reshape(*sh))

    def middle(self):
        return self.r.middle() + 1j * self.i.middle()

    def __repr__(self):
        return f"C({self.r},{self.i})"


def stack(xs, axis: int = 0):
    if isinstance(xs[0], C):
        return C(stack([x.r for x in xs], axis), stack([x.i for x in xs], axis))
    return I(np.stack([x.l for x in xs], axis), np.stack([x.h for x in xs], axis))


def matrix(rows):
    return stack([stack(row, -1) for row in rows], -2)


def eye():
    return C(np.eye(3))


def star(A):
    return C(
        I(np.swapaxes(A.r.l, -1, -2), np.swapaxes(A.r.h, -1, -2)),
        I(-np.swapaxes(A.i.h, -1, -2), -np.swapaxes(A.i.l, -1, -2)),
    )


def hermitian(A):
    return (A + star(A)) / 2


def mm(A, B):
    return matrix([[sum((A[..., i, k] * B[..., k, j] for k in range(3)), C()) for j in range(3)] for i in range(3)])


def cong(F, G):
    return mm(star(G), mm(F, G))


def determinant(A):
    return (
        A[..., 0, 0] * (A[..., 1, 1] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 1])
        - A[..., 0, 1] * (A[..., 1, 0] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 0])
        + A[..., 0, 2] * (A[..., 1, 0] * A[..., 2, 1] - A[..., 1, 1] * A[..., 2, 0])
    ).r


def pd(A):
    di = [A[..., j, j].r for j in range(3)]
    de = (
        di[0] * di[1] * di[2]
        + 2 * (A[..., 0, 1] * A[..., 1, 2] * A[..., 2, 0]).r
        - di[0] * A[..., 1, 2].norm2()
        - di[1] * A[..., 0, 2].norm2()
        - di[2] * A[..., 0, 1].norm2()
    )
    minors = [di[i] * di[j] - A[..., i, j].norm2() for i, j in ((0, 1), (0, 2), (1, 2))]
    ok = (de.l > 0) & (
        ((di[0].l > 0) & (minors[0].l > 0))
        | ((di[0].l > 0) & (minors[1].l > 0))
        | ((di[1].l > 0) & (minors[2].l > 0))
    )
    return ok, de
