#!/usr/bin/env python3
"""Replay of a cusp certificate for one Type B triple (no search, no floating point decisions).

Label set  L = canonical labels  +  all cosets k B^m K, k in K, |m| >= 2   (B = SRC; infinite, locally finite).
Parameter  r in [1, r_hi]: the modulus of the largest eigenvalue of B; r = 1 is the parabolic point Y = Y_B.
Ordinary labels: the canonical ones and k B^m with 2 <= |m| <= J.  Tails: k B^(sg m), m >= J + 1.

What is established, for every r in [1, r_hi]  (hypotheses of the row criterion for L):
  1. ordinary x ordinary: every pair (x, y), x an ordinary representative, y an ordinary label, is
        exact      x^-1 y K is a label or K   (identity in W(p,q,n), certified in the Fuchsian group), or
        certified  by a kernel F_y + al F_x + mu H - sum c_w F_w > 0 with labels w such that (x, w) is exact.
     Nothing is delegated: canonical x canonical pairs are certified here as well.
  2. tail x ordinary: for sg = +-1 and every ordinary label z outside <B>K:
        F_z + al (w^* w - |zeta2|^2 E) + mu H > 0   on the whole tail box   (al, mu > 0),
     i.e. F_z + (al / S_m^2) F_{B^(sg m)} + mu H > 0 for all m >= J + 1.
  3. tail x tail: for sg, sg' = +-1 and every k in K, k != 1:
        (w'^* w' - |zeta2'|^2 E) + al (w^* w - |zeta2|^2 E) + mu H > 0   on box x box,
     i.e. a two-term kernel for the pair (B^(sg m), k B^(sg' j)) for all m, j >= J + 1.
     Pairs (B^i, B^j K) are exact for all i, j:  B^-i B^j = B^(j-i), and B K, B^-1 K are canonical labels.
  4. F_w(O) > 0 for every label, and |r_w O| >= c S_m with c > 0 for the tails (local finiteness).
  5. F_w(Z_c) > 0 for every label outside the template of S (so the face of S is not empty); H(Z_c) < 0.
  6. Range: Y(r) is continuous, Y(1) = Y_B > 0, Y(r_hi) > Ytop > Q_p(4-b, 4-c) >= Y_p(q,n); one branch of s(r)
     on the whole range; Goldman's discriminant of tr B is negative on [0, Y_B) (B regular elliptic there).
"""
import sys, time, math, os
if not __debug__:
    raise RuntimeError('the checks are assert statements: do not run with python -O')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from flint import arb, acb, acb_mat, ctx
import strip_engine as CK
from strip_engine import A
import cusp_engine as CC
from cusp_engine import CuspChecker, CuspAbstract
from domains import Q, require
from replay_strip import structural

DMAX = Fr(1, 25)


def spectral_identity():
    """Symbolic check (sympy) of the confluent power formula used by the engine, for a generic 3x3 matrix with
    eigenvalues l1, l2, l3 (companion matrix):  with P3 = (B-l1)(B-l2)/((l3-l1)(l3-l2)), Q = 1 - P3,
        B^m = l3^m P3 + l1^m Q + D_m (B - l1) Q,     D_m = (l1^m - l2^m)/(l1 - l2),      m = 0..6,
    and D_m = e^{i(m-1)phi} S_m(r) for l1 = r e^{i phi}, l2 = e^{i phi}/r, S_m = sum_{j<m} r^(m-1-2j)."""
    import sympy as sp
    l1, l2, l3, r, e = sp.symbols('l1 l2 l3 r e')
    e1, e2, e3 = l1 + l2 + l3, l1 * l2 + l1 * l3 + l2 * l3, l1 * l2 * l3
    B = sp.Matrix([[0, 0, e3], [1, 0, -e2], [0, 1, e1]])
    I3 = sp.eye(3)
    P3 = (B - l1 * I3) * (B - l2 * I3) / ((l3 - l1) * (l3 - l2))
    Qm = I3 - P3
    Bm = I3
    for m in range(0, 7):
        Dm = sum(l1 ** (m - 1 - j) * l2 ** j for j in range(m))
        diff = Bm - (l3 ** m * P3 + l1 ** m * Qm + Dm * (B - l1 * I3) * Qm)
        require(all(sp.cancel(sp.together(x)) == 0 for x in diff), m)
        Sm = sum(r ** (m - 1 - 2 * j) for j in range(m))
        require(sp.simplify(Dm.subs({l1: r * e, l2: e / r}) - e ** (m - 1) * Sm) == 0 if m >= 1 else True)
        Bm = Bm * B
    return True


def goldman_negative(ck, YB, log):
    """g(Y) = f(tr B) < 0 for 0 <= Y < Y_B, where f is Goldman's discriminant and YB an enclosure of the zero
    Y_B of g.  g is a cubic polynomial in L = c + ab - 4 - Y.  Bisection: on a subinterval either g < 0, or the
    subinterval lies in a neighbourhood of Y_B on which g' > 0."""
    P = ck.P
    k = ck.k
    L0 = ck.c + ck.a * ck.b - 4

    def g(Y):
        L = L0 - Y
        m2 = P + k * L + k * k
        return m2 * m2 - 8 * (L * L * L / 2 - 3 * P * L / 2 + 3 * k * (L * L - 2 * P) / 2 + 3 * k * k * L / 2 + k ** 3) + 18 * m2 - 27

    def dg(Y):
        L = L0 - Y
        return -(2 * k * (P + k * L + k * k) - 12 * L * L + 12 * P - 24 * k * L - 12 * k * k + 18 * k)
    require(g(YB).contains(0), 'Y_B is not a zero of the discriminant')
    hi = Fr(int(math.ceil(float(YB.upper()) * 2 ** 40)) + 1, 2 ** 40)
    require(A(hi) > YB)
    cnt = [0]

    def rec(lo, hi_, depth):
        I = arb(A((lo + hi_) / 2), A((hi_ - lo) / 2))
        cnt[0] += 1
        if g(I) < 0:
            return
        d = dg(I)
        if d > 0:                           # g increasing on I
            if g(A(hi_)) < 0:
                return
            if dg(I.union(YB)) > 0:         # for Y in I, Y < Y_B:  g(Y) < g(Y_B) = 0
                return
        elif d < 0:                         # g decreasing on I
            if g(A(lo)) < 0:
                return
        require(depth < 60, 'sign of the discriminant not established')
        mid = (lo + hi_) / 2
        rec(lo, mid, depth + 1)
        rec(mid, hi_, depth + 1)
    rec(Fr(0), hi, 0)
    return cnt[0]


def det_identity():
    """det H = -a^2 c Delta modulo s sbar = abc, Delta = 2a + 2b + c - ab - 4 + Y, s + sbar = c + ab - 4 - Y"""
    import sympy as sp
    a, b, c, s, t = sp.symbols('a b c s t')
    D = a * c
    H = sp.Matrix([[2 * D, -D, t], [-D, 2 * a, -a], [s, -a, 2]])
    Delta = 2 * a + 2 * b + c - a * b - 4 + (c + a * b - 4 - s - t)
    require(sp.simplify(sp.expand(H.det() + a * a * c * Delta).subs(t, a * b * c / s)) == 0)
    return True


def tail_rows_consistent(ck):
    """guard against an implementation error: at the centre of the piece the row of B^(sg m), J < m <= M, computed
    as a label row, agrees with S_m (n + zeta1 qt + zeta2 p3) up to a unit factor (forms compared)"""
    r0 = A(ck.x0)
    phi0 = ck.phi_series[0]
    for m in range(ck.J + 1, ck.M + 1):
        Sm = sum(r0 ** (m - 1 - 2 * j) for j in range(m))
        z1 = r0 ** (-m) / Sm
        for sg in (1, -1):
            ang = sg * (3 * m - 1) * phi0
            z2 = acb(ang.cos(), ang.sin()) / Sm
            for ki in (0, 3, ck.p + 1):
                nv, qv, pv = [ck.TV[(sg, ki)][a_][0][0] for a_ in range(3)]
                w = Sm * (nv + z1 * qv + z2 * pv)
                G1 = w.conjugate().transpose() * w
                row = ck.rk[ck.index[('B', sg * m, ki)]][0]
                G2 = row.conjugate().transpose() * row
                for i in range(3):
                    for j in range(3):
                        dlt = G1[i, j] - G2[i, j]
                        require(dlt.contains(0) and dlt.abs_upper() < A(Fr(1, 10 ** 15)) * (1 + G2[i, j].abs_upper()), 'tail rows')


def verify_dict(ct, log=print):
    t0 = time.time()
    require(structural() and spectral_identity() and det_identity())
    p, q, n, J, M = ct['p'], ct['q'], ct['n'], ct['J'], ct['M']
    require(10 <= p <= 13 and p <= q <= n and 2 <= J <= M)
    order = int(ct['ORD'])
    require((ct['DEG'], ct['RHO_FACTOR']) == (CC.DEG, CC.RHO_FACTOR))
    require(CC.DEG + 1 < order <= 2 ** CK.NEWTON_STEPS)
    rhi, Ytop = Fr(ct['rhi']), Fr(ct['Ytop'])
    ctx.prec = 128
    be = 4 - CK.cos2(q)
    ga = 4 - CK.cos2(n)
    qq = [A(v) for v in Q[p]]
    Qv = qq[0] + qq[1] * be + qq[2] * ga + qq[3] * be * be + qq[4] * be * ga + qq[5] * ga * ga
    require(rhi > 1 and A(Ytop) > Qv, 'parameter range')
    ck = CuspChecker(p, q, n, J, ct['phibox'], M, order=order)
    ab = CuspAbstract(ck)
    names = ck.names
    N = ck.N
    reps_ord = list(ck.reps_ord)
    rset = set(reps_ord)
    isord = ck.is_ord
    # ---- 1a. exact pairs
    exact = set()
    neigh = {ix: set() for ix in reps_ord}
    for ix, iy, iv in ct['exact']:
        require(ix in rset and 0 <= iy < N and -1 <= iv < N)
        require(ab.exact(ix, iy, iv) is True, ('exact pair not certified', names[ix], names[iy]))
        exact.add((ix, iy))
        neigh[ix].add(iy)
    # ---- the cosets B K and B^-1 K are the canonical labels S K and T^-1 S K
    iB, iBi = ck.index[('G', 0, 0)], ck.index[('G', p - 1, 0)]
    require(ab.T.same(ab.pts[iB], ab.point_B(1, 0)) is True and ab.T.same(ab.pts[iBi], ab.point_B(-1, 0)) is True)
    inB = {iB, iBi} | {i for i, nm in enumerate(names) if nm[0] == 'B' and nm[2] == 0}
    # ---- obligations
    need = {(ix, iy): [] for ix in reps_ord for iy in range(N) if isord[iy] and (ix, iy) not in exact}
    need1 = {(sg, iz): [] for sg in (1, -1) for iz in range(N) if isord[iz] and iz not in inB}
    need2 = {(sg, sg2, ki): [] for sg in (1, -1) for sg2 in (1, -1) for ki in range(1, 2 * p)}
    nk = n1 = n2 = 0
    ends = {}
    for pc in ct['pieces']:
        lo, hi = Fr(pc['lo']), Fr(pc['hi'])
        require(1 <= lo < hi <= rhi)
        ck.setup((lo + hi) / 2, (hi - lo) / 2)
        # det H = -a^2 c Delta: with H_11 = 2ac > 0, Delta > 0 means that H has signature (2,1); O and Z_c are
        # negative vectors (identities in structural())
        Delta = 2 * ck.a + 2 * ck.b + ck.c - ck.a * ck.b - 4 + ck.Y_low
        require(Delta > 0 and ck.ims_low > 0, 'Delta or Im s not positive on a piece')
        ends[lo] = ck.Y_left
        ends[('hi', hi)] = ck.Y_right
        tail_rows_consistent(ck)
        for ix, iy, cert in pc['kern']:
            al, mu, tg = cert
            require(all(iw in neigh[ix] for iw, _ in tg), 'target not adjacent to x')
            require(ck.check_kernel(ix, iy, cert), ('kernel not verified', names[ix], names[iy], float(lo), float(hi)))
            need[(ix, iy)].append((lo, hi))
            nk += 1
        for sg, iz, cert in pc['t1']:
            require(ck.check_tail1(sg, iz, cert), ('tail kernel not verified', sg, names[iz], float(lo), float(hi)))
            need1[(sg, iz)].append((lo, hi))
            n1 += 1
        for sg, sg2, ki, cert in pc['t2']:
            require(ck.check_tail2(sg, sg2, ki, cert), ('double tail kernel not verified', sg, sg2, ki, float(lo), float(hi)))
            need2[(sg, sg2, ki)].append((lo, hi))
            n2 += 1

    def covers(ivs):
        cur = Fr(1)
        for lo, hi in sorted(ivs):
            if lo > cur:
                return False
            cur = max(cur, hi)
        return cur >= rhi
    for key, ivs in need.items():
        require(covers(ivs), ('pair not covered', names[key[0]], names[key[1]]))
    for key, ivs in need1.items():
        require(covers(ivs), ('tail pair not covered', key[0], names[key[1]]))
    for key, ivs in need2.items():
        require(covers(ivs), ('double tail not covered', key))
    # ---- 4, 5: pointwise conditions, own subdivision
    others = [i for i, nm in enumerate(names) if isord[i] and not (nm[0] == 'G' and nm[1] == 0)]
    tz = [(sg, ki) for sg in (1, -1) for ki in range(2 * p)]
    npt = [0]

    def pointwise(lo, hi, ints, zcs, tis, tzs, depth):
        try:
            ck.setup((lo + hi) / 2, (hi - lo) / 2)
            ints = [i for i in ints if not ck.check_interior(i)]
            zcs = [i for i in zcs if not ck.check_Zc(i)]
            tis = [sg for sg in tis if not ck.check_tail_interior(sg)]
            tzs = [key for key in tzs if not ck.check_tail_Zc(*key)]
            npt[0] += 1
        except ArithmeticError:
            pass
        if ints or zcs or tis or tzs:
            require(depth < 10, 'pointwise positivity not established')
            mid = (lo + hi) / 2
            pointwise(lo, mid, ints, zcs, tis, tzs, depth + 1)
            pointwise(mid, hi, ints, zcs, tis, tzs, depth + 1)
    K0 = max(1, math.ceil((rhi - 1) / (2 * DMAX)))
    for i in range(K0):
        pointwise(1 + (rhi - 1) * Fr(i, K0), 1 + (rhi - 1) * Fr(i + 1, K0), reps_ord, others, [1, -1], tz, 0)
    # ---- 6. range of Y, endpoint
    YB = ck.Y_point(1)
    Yhi = ck.Y_point(rhi)
    require(YB.overlaps(ends[Fr(1)]) and Yhi.overlaps(ends[('hi', rhi)]), 'Y at the ends of the range')
    require(YB > 0 and YB < A(Ytop) and Yhi > A(Ytop), 'range of Y')
    # the branch on [0, Ytop]: s is not real (4abc > L^2, L = c + ab - 4 - Y > 0) and H has signature (2,1)
    # (Delta > 0 at Y = 0, hence for Y >= 0); used for part (a) on [0, Y_B)
    L0 = ck.c + ck.a * ck.b - 4
    require(L0 - A(Ytop) > 0 and L0 * L0 < 4 * ck.P and 2 * ck.a + 2 * ck.b + ck.c - ck.a * ck.b - 4 > 0, 'branch on [0, Ytop]')
    ng = goldman_negative(ck, YB, log)
    rep = dict(triple=(p, q, n), J=J, M=M, labels_with_rows=N, ordinary_representatives=len(reps_ord), exact_pairs=len(exact),
               kernel_pairs=len(need), kernels_checked=nk, tail_pairs=len(need1), tail_kernels_checked=n1,
               double_tails=len(need2), double_tail_kernels_checked=n2, pieces=len(ct['pieces']), pointwise_pieces=npt[0],
               goldman_intervals=ng, Y_B=str(YB), rhi=str(rhi), Ytop=str(Ytop), phibox=[str(v) for v in ct['phibox']],
               seconds=round(time.time() - t0, 1))
    log('VERIFIED ' + str(rep))
    return rep
