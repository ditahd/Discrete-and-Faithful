#!/usr/bin/env python3
"""Replay of a strip certificate (no search, no floating point decisions).

For the triple (p,q,n) and the label set L_M = canonical labels + K-translates of B^m (2 <= |m| <= M), and for
every Y in [0, Ytop] (Ytop >= Y_p(q,n), the lower end of the canonical region):
  1. every pair (x, y), x a representative, y a label, is either
        exact      x^-1 y K in L_M or = K          (identity in W(p,q,n), certified in the Fuchsian group), or
        canonical  x, y canonical and not exact    (covered by the Pillar 1 exact-Bernstein catalogue), or
        certified  by a kernel F_y + al F_x + mu H - sum c_w F_w > 0 with targets w such that (x, w) is exact;
  2. the endpoint-kernel pairs are exact;
  3. F_w(O) > 0 for the representatives (hence for every label: F_{k w k'}(O) = F_w(O));
  4. F_w(Z_c) > 0 for every label outside the template of S (so the face of S is not empty).
Also: (beta, gamma) lies in the strip region Sigma_p certified by Pillar 1 (`exact_obligations.jsonl.gz`),
and all algebraic matrix/trace identities are verified symbolically.
"""
import sys, time, math
if not __debug__:
    raise RuntimeError('the checks are assert statements: do not run with python -O')
from fractions import Fraction as Fr
from flint import ctx
import strip_engine as CK
from strip_engine import Checker, Abstract, A
from domains import Q, require


def structural():
    """Polynomial identities modulo s sbar = abc (sympy):  S, R, C are involutions of determinant one preserving
    H;  tr SR = tr RS = c-1, tr SC = tr CS = b-1, tr RC = tr CR = a-1;  tr B = s+3-a-b-c, tr B^-1 = sbar+3-a-b-c;
    H O = -ac Delta e_1 and O^* H O = -ac(4-a) Delta, R O = C O = -O;  S Z_c = R Z_c = -Z_c and
    Z_c^* H Z_c = -a^2 (4-c) Delta   (Delta = 2a+2b+c-ab-4+Y, s + sbar = c+ab-4-Y)."""
    import sympy as sp
    a, b, c, s, t = sp.symbols('a b c s t')                    # t = sbar
    D = a * c
    S = sp.Matrix([[1, -1, t / D], [0, -1, 0], [0, 0, -1]])
    R = sp.Matrix([[-1, 0, 0], [-c, 1, -1], [0, 0, -1]])
    C = sp.Matrix([[-1, 0, 0], [0, -1, 0], [s, -a, 1]])
    H = sp.Matrix([[2 * D, -D, t], [-D, 2 * a, -a], [s, -a, 2]])
    red = lambda e: sp.simplify(sp.expand(e).subs(t, a * b * c / s))
    zero = lambda Mx: all(red(e) == 0 for e in Mx)
    star = lambda Mx: Mx.T.subs({s: t, t: s}, simultaneous=True)          # conjugate transpose
    for X in (S, R, C):
        require(zero(X * X - sp.eye(3)) and red(X.det() - 1) == 0 and zero(star(X) * H * X - H))
    for X, Y_, m in ((S, R, c), (S, C, b), (R, C, a)):
        require(red((X * Y_).trace() - (m - 1)) == 0 and red((Y_ * X).trace() - (m - 1)) == 0)
    B = S * R * C
    Bi = C * R * S
    require(red(B.trace() - (s + 3 - a - b - c)) == 0 and red(Bi.trace() - (t + 3 - a - b - c)) == 0)
    Yv = c + a * b - 4 - (s + t)
    Delta = 2 * a + 2 * b + c - a * b - 4 + Yv
    O = sp.Matrix([4 - a, 2 * c - s, a * c - 2 * s])
    require(zero(H * O + a * c * Delta * sp.Matrix([1, 0, 0])) and zero(R * O + O) and zero(C * O + O))
    require(red((star(O) * H * O)[0, 0] + a * c * (4 - a) * Delta) == 0)
    Zc = sp.Matrix([a - 2 * t / c, 2 * a - t, a * (4 - c)])
    require(zero(S * Zc + Zc) and zero(R * Zc + Zc))
    require(red((star(Zc) * H * Zc)[0, 0] + a * a * (4 - c) * Delta) == 0)
    return True


# Exact rational enclosure A_p containing a_p = 4cos^2(pi/p)
A_P = {10: (Fr(14819, 4096), Fr(14820, 4096)), 11: (Fr(15083, 4096), Fr(15084, 4096)),
       12: (Fr(15286, 4096), Fr(15287, 4096)), 13: (Fr(15445, 4096), Fr(15446, 4096))}

# Strip-region constants (beta0, g1, g2, beta1 or None, eta) certified by Pillar 1
SIGMA = {10: (Fr(143, 2048), Fr(1523, 1024), Fr(-197, 1024), Fr(455, 2048), Fr(15, 1024)),
         11: (Fr(73, 512), Fr(1537, 1024), Fr(-167, 1024), None, Fr(31, 1024)),
         12: (Fr(203, 1024), Fr(773, 512), Fr(7, 128), None, Fr(19, 512)),
         13: (4 - Fr(15445, 4096), Fr(0), Fr(0), None, Fr(1, 32))}


def in_sigma(p, be, ga):
    """(beta, gamma) in Sigma_p (Arb): beta0 <= beta (<= beta1), max(0,g) <= gamma <= min(beta, g + eta)"""
    if p == 13:
        return False
    b0, g1, g2, b1, eta = SIGMA[p]
    w = be - A(b0)
    g = w * (A(g1) + A(g2) * w)
    ok = (be > A(b0)) and (ga > 0) and (ga > g) and (ga < g + A(eta))      # gamma <= beta because q <= n
    if b1 is not None:
        ok = ok and (be < A(b1))
    return bool(ok)


_structural_done = []


def verify_dict(ct, log=print):
    t0 = time.time()
    if not _structural_done:
        require(structural())
        _structural_done.append(True)
    p, q, n, M = ct['p'], ct['q'], ct['n'], ct['M']
    require(p <= q <= n and M >= 2)
    require((ct['ORD'], ct['DEG'], ct['RHO_FACTOR']) == (CK.ORD, CK.DEG, CK.RHO_FACTOR))
    xlo, xhi, Ytop = Fr(ct['xlo']), Fr(ct['xhi']), Fr(ct['Ytop'])
    require(not ct['failed'], 'certificate file reports failures')
    ctx.prec = 128
    be = 4 - CK.cos2(q)
    ga = 4 - CK.cos2(n)
    qq = [A(v) for v in Q[p]]
    Qv = qq[0] + qq[1] * be + qq[2] * ga + qq[3] * be * be + qq[4] * be * ga + qq[5] * ga * ga
    require(xlo > 0 and A(Ytop) > Qv and xhi * xhi - xlo * xlo >= Ytop, 'parameter range')
    require(in_sigma(p, be, ga), '(beta, gamma) outside the region of the strip catalogue')
    require(A(A_P[p][0]) < CK.cos2(p) < A(A_P[p][1]), 'a outside A_p')
    ck = Checker(p, q, n, M, xlo)
    ab = Abstract(ck)
    reps = set(ck.reps)
    isB = [nm[0] == 'B' for nm in ck.names]
    # 1a. exact pairs
    exact = set()
    neigh = {ix: set() for ix in reps}
    for ix, iy, iv in ct['exact']:
        require(ix in reps and 0 <= iy < ck.N and -1 <= iv < ck.N)
        require(ab.exact(ix, iy, iv) is True, ('exact pair not certified', ck.names[ix], ck.names[iy]))
        exact.add((ix, iy))
        neigh[ix].add(iy)
    # 2. the pairs of (5.3)
    ix_ = ck.index
    special = [(('G', 0, 0), ('G', p - 1, 0)), (('G', 0, 0), ('G', 1, 0)), (('G', 0, 1), ('P', 0, 1)), (('P', 0, 1), ('G', 0, 1))]
    for xn, yn in special:
        require((ix_[xn], ix_[yn]) in exact, ('pair of (5.3) not exact', xn, yn))
    # 1b. pairs that need a kernel
    need = {}
    ncan = 0
    for ix in ck.reps:
        for iy in range(ck.N):
            if (ix, iy) in exact:
                continue
            if isB[ix] or isB[iy]:
                need[(ix, iy)] = []
            else:
                ncan += 1
    nk = 0
    for pc in ct['pieces']:
        lo, hi = Fr(pc['lo']), Fr(pc['hi'])
        require(xlo <= lo < hi <= xhi)
        ck.setup((lo + hi) / 2, (hi - lo) / 2)
        for ix, iy, cert in pc['kern']:
            al, mu, tg = cert
            require(all(iw in neigh[ix] for iw, _ in tg), 'target not adjacent to x')
            require(ck.check_kernel(ix, iy, cert), ('kernel not verified', ck.names[ix], ck.names[iy], float(lo), float(hi)))
            need[(ix, iy)].append((lo, hi))
            nk += 1

    def covers(ivs):
        cur = xlo
        for lo, hi in sorted(ivs):
            if lo > cur:
                return False
            cur = max(cur, hi)
        return cur >= xhi
    for key, ivs in need.items():
        require(covers(ivs), ('pair not covered on the whole strip', ck.names[key[0]], ck.names[key[1]]))
    # 3. O is strictly inside the cell; 4. the common-mirror point Z_c lies in the cell, on the face of S:
    #    F_w(Z_c) > 0 for every label outside the template {(SR)^k K} (those are tied at Z_c: S and R fix Z_c)
    others = [i for i, nm in enumerate(ck.names) if not (nm[0] == 'G' and nm[1] == 0)]
    npt = [0]

    def pointwise(lo, hi, ints, zcs, depth):
        try:
            ck.setup((lo + hi) / 2, (hi - lo) / 2)
            ints = [i for i in ints if not ck.check_interior(i)]
            zcs = [i for i in zcs if not ck.check_Zc(i)]
            npt[0] += 1
        except ArithmeticError:
            pass
        if ints or zcs:
            require(depth < 10, 'pointwise positivity not established')
            mid = (lo + hi) / 2
            pointwise(lo, mid, ints, zcs, depth + 1)
            pointwise(mid, hi, ints, zcs, depth + 1)
    K0 = max(1, math.ceil((xhi - xlo) * 64))
    for i in range(K0):
        pointwise(xlo + (xhi - xlo) * Fr(i, K0), xlo + (xhi - xlo) * Fr(i + 1, K0), list(ck.reps), others, 0)
    rep = dict(triple=(p, q, n), M=M, labels=ck.N, representatives=len(ck.reps), exact_pairs=len(exact),
               canonical_pairs_by_A=ncan, kernel_pairs=len(need), kernels_checked=nk, pieces=len(ct['pieces']), pointwise_pieces=npt[0],
               xlo=str(xlo), xhi=str(xhi), Ytop=str(Ytop), seconds=round(time.time() - t0, 1))
    log('VERIFIED ' + str(rep))
    return rep
