"""Validated multivariate Taylor models on [-1, 1]^d and cusp-collar geometry.

A Taylor model encloses ``p(t) + r`` for every ``t in [-1, 1]^d`` using
outward-rounded IEEE binary64 coefficient intervals and remainders.
Floating-point formal power series (``FP``) are untrusted proposals only;
division and square roots are certified strictly via interval residuals.

The six low-level convolution/norm kernels (``_conv``, ``_fconv``, ``_finverse``,
``_fsqrt``, ``_normdegrees``, ``_omitted``) are bound to the strict IEEE-754
C11 library ``libcusp_core`` at worker startup, with exact pure-NumPy fallbacks
provided here for standalone inspection.
"""
from __future__ import annotations

from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np

from catalogue import norms, require
from intervals import C, I, down, qbound, up


def _conv(al, ah, bl, bh, offset, ai, bi):
    K, B = al.shape
    lo = np.zeros((K, B))
    hi = np.zeros((K, B))
    for k in range(K):
        for p in range(offset[k], offset[k + 1]):
            i, j = ai[p], bi[p]
            a0, a1, b0, b1 = al[i], ah[i], bl[j], bh[j]
            zero = ((a0 == 0.0) & (a1 == 0.0)) | ((b0 == 0.0) & (b1 == 0.0))
            x0, x1, x2, x3 = a0 * b0, a0 * b1, a1 * b0, a1 * b1
            ll = np.where(zero, 0.0, down(np.minimum(np.minimum(x0, x1), np.minimum(x2, x3))))
            hh = np.where(zero, 0.0, up(np.maximum(np.maximum(x0, x1), np.maximum(x2, x3))))
            lo[k] = np.where(zero, lo[k], down(lo[k] + ll))
            hi[k] = np.where(zero, hi[k], up(hi[k] + hh))
    return lo, hi


def _fconv(a, b, offset, ai, bi):
    K, B = a.shape
    out = np.zeros((K, B))
    for k in range(K):
        for p in range(offset[k], offset[k + 1]):
            out[k] += a[ai[p]] * b[bi[p]]
    return out


def _finverse(a, offset, ai, bi):
    K, B = a.shape
    out = np.zeros((K, B))
    out[0] = 1.0 / a[0]
    for k in range(1, K):
        for p in range(offset[k], offset[k + 1]):
            i, j = ai[p], bi[p]
            if i != 0:
                out[k] -= a[i] * out[j]
        out[k] /= a[0]
    return out


def _fsqrt(a, offset, ai, bi):
    K, B = a.shape
    out = np.zeros((K, B))
    out[0] = np.sqrt(a[0])
    for k in range(1, K):
        out[k] = a[k]
        for p in range(offset[k], offset[k + 1]):
            i, j = ai[p], bi[p]
            if i != 0 and j != 0:
                out[k] -= out[i] * out[j]
        out[k] /= 2.0 * out[0]
    return out


def _normdegrees(lo, hi, degrees, N):
    K, B = lo.shape
    out = np.zeros((N + 1, B))
    for i in range(K):
        d = int(degrees[i])
        x = np.maximum(np.abs(lo[i]), np.abs(hi[i]))
        nz = x != 0.0
        out[d] = np.where(nz, up(out[d] + x), out[d])
    return out


def _omitted(an, bn, N):
    B = an.shape[1]
    out = np.zeros(B)
    for d in range(1, N + 1):
        for e in range(N - d + 1, N + 1):
            nz = (an[d] != 0.0) & (bn[e] != 0.0)
            out = np.where(nz, up(out + up(an[d] * bn[e])), out)
    return out


class Context:
    """Monomial basis and multiplication table for total degree <= N in d variables."""

    def __init__(self, degree: int = 6, dimension: int = 4):
        self.N = degree
        self.d = dimension
        self.exponents = tuple(
            sorted(
                (p for p in product(range(degree + 1), repeat=dimension) if sum(p) <= degree),
                key=lambda p: (sum(p), p),
            )
        )
        self.index = {p: i for i, p in enumerate(self.exponents)}
        self.K = len(self.exponents)
        offsets = [0]
        aa: list[int] = []
        bb: list[int] = []
        for p in self.exponents:
            for q in product(*(range(i + 1) for i in p)):
                aa.append(self.index[q])
                bb.append(self.index[tuple(x - y for x, y in zip(p, q))])
            offsets.append(len(aa))
        self.offset = np.array(offsets, np.int64)
        self.ai = np.array(aa, np.int64)
        self.bi = np.array(bb, np.int64)
        self.degrees = np.array([sum(p) for p in self.exponents], np.int64)
        self.linear = [self.index[tuple(int(i == j) for i in range(dimension))] for j in range(dimension)]

    def constant(self, x=0):
        return TM(self, x)

    def variable(self, axis: int, lo, hi):
        out = TM(self, I((Q(lo) + Q(hi)) / 2))
        a, b = qbound(str((Q(hi) - Q(lo)) / 2))
        idx = self.linear[axis]
        out.lo[idx] = a
        out.hi[idx] = b
        return out

    def proposal(self, x):
        if isinstance(x, TM):
            return FP(self, x.lo / 2 + x.hi / 2)
        return FP(self, TM(self, x).lo)


class FP:
    """Untrusted floating-point formal power series proposal."""

    def __init__(self, ctx: Context, co):
        self.ctx = ctx
        self.co = np.asarray(co, float)

    def cast(self, x):
        return x if isinstance(x, FP) else self.ctx.proposal(x)

    def __add__(self, b):
        b = self.cast(b)
        a, bb = _fbroadcast(self, b)
        return FP(self.ctx, a + bb)

    __radd__ = __add__

    def __neg__(self):
        return FP(self.ctx, -self.co)

    def __sub__(self, b):
        return self + -self.cast(b)

    def __rsub__(self, b):
        return self.cast(b) + -self

    def __mul__(self, b):
        b = self.cast(b)
        a, bb = _fbroadcast(self, b)
        shape = a.shape
        return FP(
            self.ctx,
            _fconv(
                a.reshape(self.ctx.K, -1),
                bb.reshape(self.ctx.K, -1),
                self.ctx.offset,
                self.ctx.ai,
                self.ctx.bi,
            ).reshape(shape),
        )

    __rmul__ = __mul__

    def inv(self):
        a = self.co
        return FP(
            self.ctx,
            _finverse(a.reshape(self.ctx.K, -1), self.ctx.offset, self.ctx.ai, self.ctx.bi).reshape(a.shape),
        )

    def __truediv__(self, b):
        return self * self.cast(b).inv()

    def __rtruediv__(self, b):
        return self.cast(b) * self.inv()

    def __pow__(self, n: int):
        if n < 0:
            return self.inv() ** (-n)
        out = self.ctx.proposal(1)
        for _ in range(n):
            out = out * self
        return out

    def sqrt(self):
        a = self.co
        return FP(
            self.ctx,
            _fsqrt(a.reshape(self.ctx.K, -1), self.ctx.offset, self.ctx.ai, self.ctx.bi).reshape(a.shape),
        )

    def exact(self):
        return TM.from_coefficients(self.ctx, self.co, self.co)


def _fbroadcast(a: FP, b: FP):
    n = max(a.co.ndim, b.co.ndim) - 1
    return np.broadcast_arrays(
        a.co.reshape((a.ctx.K,) + (1,) * (n + 1 - a.co.ndim) + a.co.shape[1:]),
        b.co.reshape((b.ctx.K,) + (1,) * (n + 1 - b.co.ndim) + b.co.shape[1:]),
    )


class TM:
    """Validated real Taylor model on [-1, 1]^d."""

    __array_priority__ = 10000

    def __init__(self, ctx: Context, x=0):
        self.ctx = ctx
        if isinstance(x, TM):
            if x.ctx is not ctx:
                raise ValueError("Taylor context mismatch")
            self.lo, self.hi, self.rem = x.lo, x.hi, x.rem
            return
        x = I(x)
        self.lo = np.zeros((ctx.K,) + x.l.shape)
        self.hi = self.lo.copy()
        self.lo[0] = x.l
        self.hi[0] = x.h
        self.rem = I(np.zeros(x.l.shape))

    @classmethod
    def from_coefficients(cls, ctx: Context, lo, hi, rem=None):
        o = object.__new__(cls)
        o.ctx = ctx
        o.lo = np.asarray(lo)
        o.hi = np.asarray(hi)
        o.rem = I(np.zeros(o.lo.shape[1:])) if rem is None else I(rem)
        return o

    def cast(self, x):
        return TM(self.ctx, x)

    @property
    def shape(self):
        return self.lo.shape[1:]

    def isconstant(self) -> bool:
        return (
            not np.any(self.lo[1:])
            and not np.any(self.hi[1:])
            and not np.any(self.rem.l)
            and not np.any(self.rem.h)
        )

    def __add__(self, b):
        if isinstance(b, CT):
            return CT(self.ctx, self) + b
        b = self.cast(b)
        al, ah, bl, bh = _broadcast(self, b)
        lo = down(al + bl)
        hi = up(ah + bh)
        z = (al == 0) & (ah == 0) & (bl == 0) & (bh == 0)
        lo[z] = 0
        hi[z] = 0
        rr = self.rem + b.rem
        if (
            not np.any(self.rem.l)
            and not np.any(self.rem.h)
            and not np.any(b.rem.l)
            and not np.any(b.rem.h)
        ):
            rr = I(np.zeros(lo.shape[1:]))
        return TM.from_coefficients(self.ctx, lo, hi, rr)

    __radd__ = __add__

    def __neg__(self):
        return TM.from_coefficients(self.ctx, -self.hi, -self.lo, -self.rem)

    def __sub__(self, b):
        return CT(self.ctx, self) - b if isinstance(b, CT) else self + -self.cast(b)

    def __rsub__(self, b):
        return self.cast(b) + -self

    def __mul__(self, b):
        if isinstance(b, CT):
            return CT(self.ctx, self) * b
        b = self.cast(b)
        al, ah, bl, bh = _broadcast(self, b)
        shape = al.shape
        if b.isconstant():
            ll, hh = _imult(al, ah, bl[0], bh[0])
            rr = (
                self.rem * I(bl[0], bh[0])
                if np.any(self.rem.l) or np.any(self.rem.h)
                else I(np.zeros(ll.shape[1:]))
            )
            return TM.from_coefficients(self.ctx, ll, hh, rr)
        if self.isconstant():
            return b * self
        c = self.ctx
        lo, hi = _conv(
            np.ascontiguousarray(al.reshape(c.K, -1)),
            np.ascontiguousarray(ah.reshape(c.K, -1)),
            np.ascontiguousarray(bl.reshape(c.K, -1)),
            np.ascontiguousarray(bh.reshape(c.K, -1)),
            c.offset,
            c.ai,
            c.bi,
        )
        an = _normdegrees(al.reshape(c.K, -1), ah.reshape(c.K, -1), c.degrees, c.N)
        bn = _normdegrees(bl.reshape(c.K, -1), bh.reshape(c.K, -1), c.degrees, c.N)
        tail = _omitted(an, bn, c.N).reshape(shape[1:])
        rr = I(-tail, tail)
        if np.any(b.rem.l) or np.any(b.rem.h):
            rr = rr + self.poly_range() * b.rem
        if np.any(self.rem.l) or np.any(self.rem.h):
            rr = rr + b.poly_range() * self.rem
        if (np.any(self.rem.l) or np.any(self.rem.h)) and (np.any(b.rem.l) or np.any(b.rem.h)):
            rr = rr + self.rem * b.rem
        return TM.from_coefficients(c, lo.reshape(shape), hi.reshape(shape), rr)

    __rmul__ = __mul__

    def poly_range(self):
        c = self.ctx
        n = _normdegrees(self.lo.reshape(c.K, -1), self.hi.reshape(c.K, -1), c.degrees, c.N)
        radius = I(np.zeros(n.shape[1]))
        for d in range(1, c.N + 1):
            radius = radius + I(n[d])
        radius = radius.h.reshape(self.shape)
        return I(self.lo[0], self.hi[0]) + I(-radius, radius)

    def range(self):
        return self.poly_range() + self.rem

    def __truediv__(self, b):
        b = self.cast(b)
        if b.isconstant():
            return self * I(b.lo[0], b.hi[0]).inv()
        br = b.range()
        br.inv()
        q = (self.ctx.proposal(self) / self.ctx.proposal(b)).exact()
        residual = self - b * q
        rr = residual.range() / br
        return TM.from_coefficients(self.ctx, q.lo, q.hi, rr)

    def __rtruediv__(self, b):
        return self.cast(b) / self

    def __pow__(self, n: int):
        if n < 0:
            return (self.cast(1) / self) ** (-n)
        if n == 0:
            return self.cast(1)
        if n == 1:
            return self
        p = self ** (n // 2)
        p = p * p
        return p * self if n % 2 else p

    def sqrt(self):
        value = self.range()
        v = value.sqrt()
        q = self.ctx.proposal(self).sqrt().exact()
        qr = q.range()
        if np.any(qr.l <= 0) or np.any(v.l <= 0):
            raise ArithmeticError("Taylor square-root branch not separated from zero")
        rr = (self - q * q).range() / (v + qr)
        return TM.from_coefficients(self.ctx, q.lo, q.hi, rr)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        return TM.from_coefficients(
            self.ctx,
            self.lo[(slice(None),) + key],
            self.hi[(slice(None),) + key],
            self.rem[key],
        )

    def reshape(self, *shape):
        return TM.from_coefficients(
            self.ctx,
            self.lo.reshape(self.ctx.K, *shape),
            self.hi.reshape(self.ctx.K, *shape),
            self.rem.reshape(*shape),
        )

    def moveaxis(self, a: int, b: int):
        aa = a + len(self.shape) if a < 0 else a
        bb = b + len(self.shape) if b < 0 else b
        return TM.from_coefficients(
            self.ctx,
            np.moveaxis(self.lo, aa + 1, bb + 1),
            np.moveaxis(self.hi, aa + 1, bb + 1),
            I(np.moveaxis(self.rem.l, aa, bb), np.moveaxis(self.rem.h, aa, bb)),
        )


def _broadcast(a: TM, b: TM):
    n = max(len(a.shape), len(b.shape))
    ash = (a.ctx.K,) + (1,) * (n - len(a.shape)) + a.shape
    bsh = (a.ctx.K,) + (1,) * (n - len(b.shape)) + b.shape
    return np.broadcast_arrays(a.lo.reshape(ash), a.hi.reshape(ash), b.lo.reshape(bsh), b.hi.reshape(bsh))


def _imult(al, ah, bl, bh):
    aa = al * bl
    bb = al * bh
    cc = ah * bl
    dd = ah * bh
    lo = down(np.minimum(np.minimum(aa, bb), np.minimum(cc, dd)))
    hi = up(np.maximum(np.maximum(aa, bb), np.maximum(cc, dd)))
    zero = ((al == 0) & (ah == 0)) | ((bl == 0) & (bh == 0))
    return np.where(zero, 0, lo), np.where(zero, 0, hi)


class CT:
    """Validated complex Taylor model on [-1, 1]^d."""

    __array_priority__ = 10001

    def __init__(self, ctx: Context, r=0, i=0):
        self.ctx = ctx
        if isinstance(r, CT):
            if r.ctx is not ctx:
                raise ValueError("complex Taylor context mismatch")
            self.r, self.i = r.r, r.i
            return
        if isinstance(r, C):
            r, i = r.r, r.i
        rr, ii = TM(ctx, r), TM(ctx, i)
        rl, rh, il, ih = _broadcast(rr, ii)
        shape = rl.shape[1:]
        self.r = TM.from_coefficients(ctx, rl, rh, I(np.broadcast_to(rr.rem.l, shape), np.broadcast_to(rr.rem.h, shape)))
        self.i = TM.from_coefficients(ctx, il, ih, I(np.broadcast_to(ii.rem.l, shape), np.broadcast_to(ii.rem.h, shape)))

    def cast(self, x):
        return CT(self.ctx, x)

    def __add__(self, b):
        b = self.cast(b)
        return CT(self.ctx, self.r + b.r, self.i + b.i)

    __radd__ = __add__

    def __neg__(self):
        return CT(self.ctx, -self.r, -self.i)

    def __sub__(self, b):
        return self + -self.cast(b)

    def __rsub__(self, b):
        return self.cast(b) + -self

    def __mul__(self, b):
        if not isinstance(b, (CT, C)):
            return CT(self.ctx, self.r * b, self.i * b)
        b = self.cast(b)
        return CT(self.ctx, self.r * b.r - self.i * b.i, self.r * b.i + self.i * b.r)

    __rmul__ = __mul__

    def __truediv__(self, b):
        if not isinstance(b, (CT, C)):
            return CT(self.ctx, self.r / b, self.i / b)
        b = self.cast(b)
        return self * b.bar() / (b.r * b.r + b.i * b.i)

    def __pow__(self, n: int):
        if n < 0:
            return (self.cast(1) / self) ** (-n)
        out = self.cast(1)
        for _ in range(n):
            out = out * self
        return out

    def bar(self):
        return CT(self.ctx, self.r, -self.i)

    def __getitem__(self, key):
        return CT(self.ctx, self.r[key], self.i[key])

    def reshape(self, *shape):
        return CT(self.ctx, self.r.reshape(*shape), self.i.reshape(*shape))

    def moveaxis(self, a: int, b: int):
        return CT(self.ctx, self.r.moveaxis(a, b), self.i.moveaxis(a, b))

    def range(self):
        return C(self.r.range(), self.i.range())

    def coefficients(self):
        return C(I(self.r.lo, self.r.hi), I(self.i.lo, self.i.hi))

    def remainder(self):
        return C(self.r.rem, self.i.rem)


def stack_t(xs, axis: int = 0):
    ctx = xs[0].ctx
    if isinstance(xs[0], CT):
        return CT(ctx, stack_t([x.r for x in xs], axis), stack_t([x.i for x in xs], axis))
    shape = np.broadcast_shapes(*(x.shape for x in xs))
    n = len(shape)
    ax = axis if axis >= 0 else n + 1 + axis
    los, his, rl, rh = [], [], [], []
    for x in xs:
        co = (ctx.K,) + (1,) * (n - len(x.shape)) + x.shape
        los.append(np.broadcast_to(x.lo.reshape(co), (ctx.K,) + shape))
        his.append(np.broadcast_to(x.hi.reshape(co), (ctx.K,) + shape))
        rl.append(np.broadcast_to(x.rem.l, shape))
        rh.append(np.broadcast_to(x.rem.h, shape))
    return TM.from_coefficients(ctx, np.stack(los, ax + 1), np.stack(his, ax + 1), I(np.stack(rl, ax), np.stack(rh, ax)))


def mat(ctx: Context, rows):
    return stack_t([stack_t([CT(ctx, x) for x in row], -1) for row in rows], -2)


def eye_t(ctx: Context):
    return CT(ctx, np.eye(3))


def star_t(A: CT):
    return A.moveaxis(-1, -2).bar()


def mm_t(A: CT, B: CT):
    X = A[..., :, :, None] * B[..., None, :, :]
    return X[..., :, 0, :] + X[..., :, 1, :] + X[..., :, 2, :]


def cong_t(A: CT, B: CT):
    return mm_t(star_t(B), mm_t(A, B))


def to_model(ctx: Context, P: C, E: C) -> CT:
    """Reassemble a complex Taylor model from stored coefficient and remainder enclosures."""
    return CT(ctx, TM.from_coefficients(ctx, P.r.l, P.r.h, E.r), TM.from_coefficients(ctx, P.i.l, P.i.h, E.i))


@lru_cache(None)
def univariate_weights(N: int):
    """Exact rational power-to-Bernstein conversion matrix on [-1, 1] of degree N."""
    return tuple(
        tuple(
            sum((Q(comb(e, k) * (2**k) * ((-1) ** (e - k)) * comb(j, k), comb(N, k)) for k in range(min(e, j) + 1)), Q(0))
            for e in range(N + 1)
        )
        for j in range(N + 1)
    )


# ---------------------------------------------------------------------------
# Time-form, compact-tail, and mirror-path geometry
# ---------------------------------------------------------------------------


def mv(A: CT, x: CT) -> CT:
    return stack_t([sum((A[..., i, j] * x[..., j] for j in range(3)), CT(A.ctx, 0)) for i in range(3)], -1)


def pairing(A: CT, x: CT, y: CT) -> CT:
    z = mv(A, y)
    return sum((x[..., i].bar() * z[..., i] for i in range(3)), CT(A.ctx, 0))


def form(A: CT, x: CT) -> TM:
    return pairing(A, x, x).r


def outer(x: CT) -> CT:
    return mat(x.ctx, [[x[..., i] * x[..., j].bar() for j in range(3)] for i in range(3)])


def time_form(model):
    if hasattr(model, "time_data"):
        return model.time_data
    ctx = model.ctx
    H, J, P, Dp = model.H, model.J, model.P, model.Dp
    Qm = eye_t(ctx) - P
    x = Qm[:, 0]
    y = Qm[:, 2]
    a = form(H, x)
    b = form(H, y)
    c = pairing(H, x, y).r
    disc = c * c - a * b
    require(c.range().l > 0 and disc.range().l > 0, "time null-vector branch unproved")
    r = -b / (c + disc.sqrt())
    n = y + x * r
    E = outer(mv(H, n))
    jn = form(J, n)
    require(jn.range().l > 0, "time reference norm unproved")
    L = (mm_t(star_t(Dp), E) + mm_t(E, Dp)) / (2 * Q(15, 1600) * jn)
    model.time_data = (
        L,
        {
            "c_lower": float(c.range().l),
            "discriminant_lower": float(disc.range().l),
            "reference_norm_lower": float(jn.range().l),
        },
    )
    return model.time_data


def path_coefficients(model, A: CT, s: int) -> list[TM]:
    ctx = model.ctx
    n = CT(ctx, np.array([1.0, 0.0, 0.0]))
    q = n - model.gens[s][:, 0]
    return [form(A, q), 2 * pairing(A, q, n).r, A[..., 0, 0].r]


def path_bernstein(model, A: CT, s: int, lo=Q(0), hi=Q(3)) -> list[TM]:
    a, b, c = path_coefficients(model, A, s)
    w = hi - lo
    a0 = a + lo * b + lo * lo * c
    b0 = b + 2 * lo * c
    return [a0, a0 + (w / 2) * b0, a0 + w * b0 + w * w * c]


@lru_cache(None)
def tail_weights(zlo: Q, zhi: Q):
    return tuple(
        tuple(
            sum(
                (Q(comb(p, k)) * (zlo ** (p - k)) * ((zhi - zlo) ** k) * Q(comb(j, k), comb(4, k)) for k in range(min(p, j) + 1)),
                Q(0),
            )
            for j in range(5)
        )
        for p in range(5)
    )


def tail_power(model, index: int) -> list[CT]:
    require(type(index) is int and 0 <= index < 90, "invalid compact-tail index")
    if not hasattr(model, "raw_tail_cache"):
        model.raw_tail_cache = {}
        model.tail_cache = {}
    if index in model.tail_cache:
        return model.tail_cache[index]
    nu, e = divmod(index // 15, 2)
    shift = index % 15 - 7
    key = (nu, e)
    ctx = model.ctx
    if key not in model.raw_tail_cache:
        r, A, C0, d = model.pair(nu)
        u = d / 4
        v = 1 - d / 4
        Id = eye_t(ctx)
        G = [C0 + u * Id, -A, v * Id]
        if e:
            G = [mm_t(r, g) for g in G]
        JG = [mm_t(model.J, g) for g in G]
        bs = [u * u, 0, 2 * u * v, 0, v * v]
        fs = []
        for p in range(5):
            M = (
                sum((mm_t(star_t(G[i]), JG[j]) for i in range(3) for j in range(3) if i + j == p), CT(ctx, np.zeros((3, 3))))
                - model.J * bs[p]
            )
            fs.append((M + star_t(M)) / 2)
        model.raw_tail_cache[key] = fs
    _, tn = norms()
    fs = model.raw_tail_cache[key]
    model.tail_cache[index] = [(cong_t(F, model.power(-shift)) if shift else F) / float(tn[index]) for F in fs]
    return model.tail_cache[index]


def tail_bernstein(model, index: int, zlo: Q, zhi: Q) -> list[CT]:
    w = tail_weights(zlo, zhi)
    powers = tail_power(model, index)
    return [sum((powers[p] * w[p][j] for p in range(5)), CT(model.ctx, np.zeros((3, 3)))) for j in range(5)]
