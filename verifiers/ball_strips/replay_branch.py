#!/usr/bin/env python3
"""Branch supplement to cusp certificates: the words that define the preferred interval.

For a triple with certificate (only p, q, n and Ytop are read from it):
  1. symbolic (sympy, modulo s sbar = abc): the six four-letter words i j i k (i, j, k distinct) have
     determinant one, an eigenvalue 1 and trace = trace of the inverse =
         3 + Y            (CSCR, CRCS),
         3 + Y + (c-a)(b-1)   (SRSC, SCSR),
         3 + Y + (c-b)(a-1)   (RSRC, RCRS),          Y = c + ab - 4 - s - sbar;
     so their characteristic polynomial is (t-1)(t^2 - (tr-1) t + 1) and they are loxodromic when tr > 3,
     in particular for Y > 0 (a <= b <= c, a, b > 1).  The six three-letter words with distinct letters have
     trace tau = s + 3 - a - b - c (SRC, RCS, CSR) or its conjugate (CRS, RSC, SCR).
  2. interval arithmetic: Goldman's discriminant g(Y) = f(tau(Y)) is positive on [Ytop, Y_F],
     Y_F = c + ab - 4 + 2 sqrt(abc) the Fuchsian end of the branch.  Together with the cusp strip certificate (B loxodromic on
     (Y_B, Ytop], regular elliptic on [0, Y_B)) this shows: the set of Y in [0, Y_F] at which all twelve words
     are loxodromic is (Y_B, Y_F].
"""
import sys, os, json, math
if not __debug__:
    raise RuntimeError('the checks are assert statements: do not run with python -O')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from flint import arb, ctx
import numpy as np
from domains import require
import strip_engine as CK
from strip_engine import A

_done = []


def words_symbolic():
    import sympy as sp
    a, b, c, s, t = sp.symbols('a b c s t')                    # t = sbar
    D = a * c
    S = sp.Matrix([[1, -1, t / D], [0, -1, 0], [0, 0, -1]])
    R = sp.Matrix([[-1, 0, 0], [-c, 1, -1], [0, 0, -1]])
    C = sp.Matrix([[-1, 0, 0], [0, -1, 0], [s, -a, 1]])
    red = lambda e: sp.simplify(sp.expand(e).subs(t, a * b * c / s))
    Y = c + a * b - 4 - (s + t)
    g = {'S': S, 'R': R, 'C': C}
    four = {'CSCR': 3 + Y, 'CRCS': 3 + Y, 'SRSC': 3 + Y + (c - a) * (b - 1), 'SCSR': 3 + Y + (c - a) * (b - 1),
            'RSRC': 3 + Y + (c - b) * (a - 1), 'RCRS': 3 + Y + (c - b) * (a - 1)}
    require(len(four) == 6)
    for w, tr in four.items():
        require(w[0] == w[2] and len({w[0], w[1], w[3]}) == 3)
        M = g[w[0]] * g[w[1]] * g[w[2]] * g[w[3]]
        Mi = g[w[3]] * g[w[2]] * g[w[1]] * g[w[0]]             # inverse: the generators are involutions
        require(red(M.trace() - tr) == 0 and red(Mi.trace() - tr) == 0, w)
        require(red(M.det() - 1) == 0 and red((M - sp.eye(3)).det()) == 0, w)
    tau = s + 3 - a - b - c
    taub = t + 3 - a - b - c
    for w, tr in {'SRC': tau, 'RCS': tau, 'CSR': tau, 'CRS': taub, 'RSC': taub, 'SCR': taub}.items():
        M = g[w[0]] * g[w[1]] * g[w[2]]
        require(red(M.trace() - tr) == 0, w)
    return True


def verify_meta(meta, log=print):
    if not _done:
        require(words_symbolic())
        _done.append(True)
    p, q, n = meta['p'], meta['q'], meta['n']
    Ytop = Fr(meta['Ytop'])
    require(3 <= p <= q <= n and Ytop > 0)  # a <= b <= c and a, b >= 1: the extra terms are >= 0
    ctx.prec = 128
    a, b, c = CK.cos2(p), CK.cos2(q), CK.cos2(n)
    P = a * b * c
    k = 3 - a - b - c
    L0 = c + a * b - 4
    YF = L0 + 2 * P.sqrt()
    require(YF > A(Ytop))

    def g(Y):
        L = L0 - Y
        m2 = P + k * L + k * k
        return m2 * m2 - 8 * (L * L * L / 2 - 3 * P * L / 2 + 3 * k * (L * L - 2 * P) / 2 + 3 * k * k * L / 2 + k ** 3) + 18 * m2 - 27
    hi = Fr(int(math.ceil(float(YF.upper()) * 2 ** 20)) + 1, 2 ** 20)
    require(A(hi) > YF)
    cnt = [0]

    def dg(Y):
        L = L0 - Y
        return -(2 * k * (P + k * L + k * k) - 12 * L * L + 12 * P - 24 * k * L - 12 * k * k + 18 * k)

    def rec(lo, hi_, depth):
        cnt[0] += 1
        I = arb(A((lo + hi_) / 2), A((hi_ - lo) / 2))
        if g(I) > 0:
            return
        if dg(I) > 0 and g(A(lo)) > 0:                      # increasing on I and positive at its lower end
            return
        require(depth < 60, 'discriminant not positive')
        mid = (lo + hi_) / 2
        rec(lo, mid, depth + 1)
        rec(mid, hi_, depth + 1)
    rec(Ytop, hi, 0)
    rep = dict(triple=(p, q, n), Ytop=str(Ytop), Y_F=str(YF), intervals=cnt[0])
    log('BRANCH VERIFIED ' + str(rep))
    return rep
