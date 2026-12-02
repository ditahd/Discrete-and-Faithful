#!/usr/bin/env python3
"""Replay of a family certificate: one column (p, q), all n >= N at once (p in {10, 11, 12, 13}).

Parameters: gamma = 4 - c in [0, gamma_hi] (every n >= N has gamma(n) = 4 sin^2(pi/n) in this box), r in [1, r_hi].
Label set for each n: canonical labels and all k B^m K, |m| >= 2.  The canonical labels are split into
   finite ones   T^j S, T^j R S, T^j (SR)^(k+1), T^j (RS)^(k+1) (1 <= k <= K0), T^j (SC)^(l+1)   (words independent of n)
   the bulk      T^j (SR)^(k+1), K0 < k < n-2-K0, with chain coordinate in [xi_a, 1 - xi_a].
What is established for every (gamma, r) of the box (hence for every n >= N and every r in [1, r_hi]):
  1. finite x finite pairs with at least one label k B^m (|m| <= J): exact (identity in W(p, q, infinity), hence in
     every W(p, q, n)), or a kernel with targets adjacent to x;
  2. tails (m > J) against every finite ordinary label outside <B>K, and against each other (k != 1);
  3. bulk: for X = B^(+-m) (2 <= m <= J) and X = tail, for every rotation j and every chain coordinate in
     [xi_a, 1 - xi_a]: a kernel for the pair (X, T^j G(xi)); two-term with positive multipliers, except
     (B^m, m > 0, j = 0) and (B^m, m < 0, j = p - 1), where the target S K resp. T^-1 S K may be used (it is adjacent
     to both members of the pair in the orders needed);
  4. point conditions: F_w(O) > 0 and F_w(Z_c) > 0 for finite labels, tails and the bulk (off the template of S);
  5. range: Y(gamma, 1) < 0 and Y(gamma, r_hi) > Q_p(4 - b, gamma) for all gamma of the box; one branch; signature.
Canonical x canonical rows on the family chart A1 (Y >= 0) are certified separately in Pillar 1 (`exact_obligations.jsonl.gz`)."""
import sys, os, json, math, time
if not __debug__:
    raise RuntimeError('the checks are assert statements: do not run with python -O')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
import numpy as np
from flint import arb, acb, ctx
from strip_engine import A, cos2
from domains import Q, require
from replay_strip import structural, SIGMA
from replay_cusp import spectral_identity, det_identity
from family_engine import FamFull, FamAbstract
import family_series as FC

HLEFT = {10: Fr(5, 512), 11: Fr(5, 512), 12: Fr(5, 512), 13: Fr(1, 4096)}     # family chart A1 (p=10..12) and p=13 chart b=a


def chain_identities():
    """Symbolic (sympy, modulo s sbar = abc), with v(x) = (1 - c x^2, 2x - 1, sbar/(ac) - x), h(x) = 1 - c x + c x^2:
       e_1^T R S = -v(0), h(0) = 1;   v(z) R S = c (1 - z)^2 v(z'),  h(z) = c (1 - z)^2 h(z'),  z' = 1/(c (1 - z));
       e_1^T S R = -v(1), h(1) = 1;   v(x) S R = c x^2 v(x''),       h(x) = c x^2 h(x''),       x'' = 1 - 1/(c x).
    Hence  e_1^T (RS)^(k+1) = -v(z_k)/h(z_k)  (row of the label (SR)^(k+1) K)  and
           e_1^T (SR)^(k+1) = -v(1 - z_k)/h(1 - z_k)  (row of (RS)^(k+1) K),   z_0 = 0, z_{k+1} = 1/(c (1 - z_k)).
    Also  v(x) . O = -((4 - a) h(x) + Delta):  F^G_x(O) = Delta (2 (4 - a) h + Delta) / h^2."""
    import sympy as sp
    a, b, c, s, t, z = sp.symbols('a b c s t z')
    D = a * c
    S = sp.Matrix([[1, -1, t / D], [0, -1, 0], [0, 0, -1]])
    R = sp.Matrix([[-1, 0, 0], [-c, 1, -1], [0, 0, -1]])
    red = lambda e: sp.simplify(sp.expand(e).subs(t, a * b * c / s))
    v = lambda x: sp.Matrix([[1 - c * x * x, 2 * x - 1, t / D - x]])
    h = lambda x: 1 - c * x + c * x * x
    e1 = sp.Matrix([[1, 0, 0]])
    require(all(sp.simplify(x) == 0 for x in (e1 * R * S + v(0))) and h(0) == 1)
    require(all(sp.simplify(x) == 0 for x in (e1 * S * R + v(1))) and sp.simplify(h(1) - 1) == 0)
    zp = 1 / (c * (1 - z))
    require(all(sp.simplify(x) == 0 for x in (v(z) * R * S - c * (1 - z) ** 2 * v(zp))))
    require(sp.simplify(h(z) - c * (1 - z) ** 2 * h(zp)) == 0)
    xpp = 1 - 1 / (c * z)
    require(all(sp.simplify(x) == 0 for x in (v(z) * S * R - c * z ** 2 * v(xpp))))
    require(sp.simplify(h(z) - c * z ** 2 * h(xpp)) == 0)
    Yv = c + a * b - 4 - (s + t)
    Delta = 2 * a + 2 * b + c - a * b - 4 + Yv
    O = sp.Matrix([4 - a, 2 * c - s, a * c - 2 * s])
    require(red((v(z) * O)[0, 0] + (4 - a) * h(z) + Delta) == 0)
    return True


def tail_rows_consistent(eng):
    """guard against an implementation error: at the centre of the box the rows of k B^(sg m), J < m <= M,
    computed as label rows agree (as forms) with S_m (n + zeta1 qt + zeta2 p3) k^-1"""
    r0 = A(eng.r0)
    phi0 = eng.phi_jet.c[0][0].real
    for m in range(eng.J + 1, eng.M + 1):
        Sm = sum(r0 ** (m - 1 - 2 * j) for j in range(m))
        z1 = r0 ** (-m) / Sm
        for sg in (1, -1):
            ang = sg * (3 * m - 1) * phi0
            z2 = acb(ang.cos(), ang.sin()) / Sm
            for ki in (0, 3, eng.p + 1):
                nv, qv, pv = [eng.U[('tail', sg, a_, ki)][0][0] for a_ in range(3)]
                w = Sm * (nv + z1 * qv + z2 * pv)
                G1 = w.conjugate().transpose() * w
                row = eng.U[('L', 'B', sg * m, ki)][0][0]
                G2 = row.conjugate().transpose() * row
                for i in range(3):
                    for j in range(3):
                        dlt = G1[i, j] - G2[i, j]
                        require(dlt.contains(0) and dlt.abs_upper() < A(Fr(1, 10 ** 12)) * (1 + G2[i, j].abs_upper()), 'tail rows')


def load(path):
    zf = np.load(path, allow_pickle=False)
    meta = json.loads(str(zf['meta']))
    ct = dict(meta)
    for key in ('gc', 'dg', 'rhi'):
        ct[key] = Fr(meta[key])
    ct['phibox'] = (Fr(meta['phibox'][0]), Fr(meta['phibox'][1]))
    ct['exact'] = [tuple(int(v) for v in r) for r in zf['exact']]
    ix, iy, al, mu, tptr, tw, tc = zf['ix'], zf['iy'], zf['al'], zf['mu'], zf['tptr'], zf['tw'], zf['tc']
    t1, t1m, t2, t2m = zf['t1'], zf['t1m'], zf['t2'], zf['t2m']
    bk, bq, bm = zf['bk'], zf['bq'], zf['bm']
    pieces = []
    k = k1 = k2 = k3 = 0
    for lo, hi, cnt, c1, c2, c3 in meta['pieces']:
        kern = []
        for j in range(k, k + cnt):
            tg = [(int(tw[t_]), float(tc[t_])) for t_ in range(int(tptr[j]), int(tptr[j + 1]))]
            kern.append((int(ix[j]), int(iy[j]), (float(al[j]), float(mu[j]), tg)))
        k += cnt
        l1 = [(int(t1[j, 0]), int(t1[j, 1]), (float(t1m[j, 0]), float(t1m[j, 1]))) for j in range(k1, k1 + c1)]
        k1 += c1
        l2 = [(int(t2[j, 0]), int(t2[j, 1]), int(t2[j, 2]), (float(t2m[j, 0]), float(t2m[j, 1]))) for j in range(k2, k2 + c2)]
        k2 += c2
        lb = []
        for j in range(k3, k3 + c3):
            kind = ('T', int(bk[j, 1])) if bk[j, 0] == 0 else ('B', int(bk[j, 1]))
            x1 = Fr(int(bq[j, 0]), int(bq[j, 1]))
            x2 = Fr(int(bq[j, 2]), int(bq[j, 3]))
            cert = (float(bm[j, 0]), float(bm[j, 1])) if bk[j, 3] < 0 else (float(bm[j, 0]), float(bm[j, 1]), int(bk[j, 3]), float(bm[j, 2]))
            lb.append((kind, int(bk[j, 2]), x1, x2, cert))
        k3 += c3
        pieces.append(dict(lo=Fr(lo), hi=Fr(hi), kern=kern, t1=l1, t2=l2, bulk=lb))
    require(k == len(ix) and k1 == len(t1) and k2 == len(t2) and k3 == len(bk))
    ct['pieces'] = pieces
    return ct


def pack(ct, dst):
    meta = dict(p=ct['p'], q=ct['q'], gc=str(Fr(ct['gc'])), dg=str(Fr(ct['dg'])), J=ct['J'], K0=ct['K0'], M=ct['M'],
                rhi=str(Fr(ct['rhi'])), phibox=[str(Fr(ct['phibox'][0])), str(Fr(ct['phibox'][1]))], xa=str(Fr(ct['xa'])),
                rf=int(ct.get('rf', 16)),
                DG=FC.DG, ORD=FC.ORD,
                pieces=[[str(Fr(pc['lo'])), str(Fr(pc['hi'])), len(pc['kern']), len(pc['t1']), len(pc['t2']), len(pc['bulk'])] for pc in ct['pieces']])
    ix = []
    iy = []
    al = []
    mu = []
    tptr = [0]
    tw = []
    tc = []
    t1 = []
    t1m = []
    t2 = []
    t2m = []
    bk = []
    bq = []
    bm = []
    for pc in ct['pieces']:
        for (x, y, (a_, m_, tg)) in pc['kern']:
            ix.append(x)
            iy.append(y)
            al.append(a_)
            mu.append(m_)
            for w, c in tg:
                tw.append(w)
                tc.append(c)
            tptr.append(len(tw))
        for (sg, iz, (a_, m_)) in pc['t1']:
            t1.append((sg, iz))
            t1m.append((a_, m_))
        for (sg, sg2, ki, (a_, m_)) in pc['t2']:
            t2.append((sg, sg2, ki))
            t2m.append((a_, m_))
        for (kind, j, x1, x2, cert) in pc['bulk']:
            x1, x2 = Fr(x1), Fr(x2)
            bk.append((0 if kind[0] == 'T' else 1, kind[1], j, cert[2] if len(cert) == 4 else -1))
            bq.append((x1.numerator, x1.denominator, x2.numerator, x2.denominator))
            bm.append((cert[0], cert[1], cert[3] if len(cert) == 4 else 0.0))
    np.savez_compressed(dst, meta=np.array(json.dumps(meta)), exact=np.array(ct['exact'], dtype=np.int32).reshape(-1, 3),
                        ix=np.array(ix, dtype=np.int32), iy=np.array(iy, dtype=np.int32), al=np.array(al, dtype=np.float64),
                        mu=np.array(mu, dtype=np.float64), tptr=np.array(tptr, dtype=np.int64), tw=np.array(tw, dtype=np.int32),
                        tc=np.array(tc, dtype=np.float64), t1=np.array(t1, dtype=np.int32).reshape(-1, 2),
                        t1m=np.array(t1m, dtype=np.float64).reshape(-1, 2), t2=np.array(t2, dtype=np.int32).reshape(-1, 3),
                        t2m=np.array(t2m, dtype=np.float64).reshape(-1, 2), bk=np.array(bk, dtype=np.int64).reshape(-1, 4),
                        bq=np.array(bq, dtype=np.int64).reshape(-1, 4), bm=np.array(bm, dtype=np.float64).reshape(-1, 3))


def covers(ivs, lo, hi):
    cur = lo
    for a_, b_ in sorted(ivs):
        if a_ > cur:
            return False
        cur = max(cur, b_)
    return cur >= hi


def verify_dict(ct, log=print):
    t0 = time.time()
    require(structural() and spectral_identity() and det_identity() and chain_identities())
    p, q, J, K0, M = ct['p'], ct['q'], ct['J'], ct['K0'], ct['M']
    require(p in HLEFT and q >= p and 2 <= J <= M and K0 >= 1)
    require((ct['DG'], ct['ORD']) == (FC.DG, FC.ORD))
    gc, dg, rhi, xa = Fr(ct['gc']), Fr(ct['dg']), Fr(ct['rhi']), Fr(ct['xa'])
    require(gc == dg and dg > 0 and rhi > 1 and 0 < xa < Fr(1, 2))
    ghi = gc + dg
    if p == 13:
        require(q == 13 and ghi < Fr(1, 32), 'p=13 family chart is b=a, gamma_hi < 1/32')
    ctx.prec = 128
    # the family: all n >= N with gamma(n) <= gamma_hi (gamma(n) = 4 sin^2(pi/n) decreases)
    N = q
    while not (4 * (arb.pi() / N).sin() ** 2 < A(ghi)):
        N += 1
        require(N < 10 ** 6)
    # family chart A1 certified in Pillar 1: beta0 - HLEFT[p] <= beta <= beta0, 0 < gamma <= g(beta) + eta
    # 0 < gamma <= g(beta) + eta
    b0, g1, g2, b1, eta = SIGMA[p]
    be = 4 - cos2(q)
    w = be - A(b0)
    require(be < A(b0) and be > A(b0 - HLEFT[p]) and A(ghi) < w * (A(g1) + A(g2) * w) + A(eta), 'outside the family chart A1')
    from replay_strip import A_P
    require(A(A_P[p][0]) < cos2(p) < A(A_P[p][1]), 'a outside A_p')
    rf = int(ct.get('rf', 16))
    require(rf in (8, 16))
    eng = FamFull(p, q, gc, dg, J=J, K0=K0, M=M, rhog_factor=rf, phibox=ct['phibox'])
    ab = FamAbstract(eng)
    names = eng.names
    Nl = eng.N
    reps = list(eng.reps)
    rset = set(reps)
    isB, isord = eng.isB, eng.is_ord
    exact = set()
    neigh = {ix: set() for ix in reps}
    for ix, iy, iv in ct['exact']:
        require(ix in rset and 0 <= iy < Nl and -1 <= iv < Nl)
        require(ab.exact(ix, iy, iv) is True, ('exact pair not certified', names[ix], names[iy]))
        exact.add((ix, iy))
        neigh[ix].add(iy)
    idx = eng.index
    iS, iSi = idx[('S', 0, 0)], idx[('S', p - 1, 0)]
    T = ab.T
    old = ctx.prec
    ctx.prec = T.prec
    Bv = T.gen['S'] * T.gen['R'] * T.gen['C'] * T.v
    Biv = T.gen['C'] * T.gen['R'] * T.gen['S'] * T.v
    ctx.prec = old
    require(T.same(ab.pts[iS], Bv) is True and T.same(ab.pts[iSi], Biv) is True)  # B K = S K, B^-1 K = T^-1 S K
    # endpoint-kernel pairs are exact in W(p, q, infinity)
    for xn, yn in [(('S', 0, 0), ('S', p - 1, 0)), (('S', 0, 0), ('S', 1, 0)), (('G', 0, 1), ('P', 0, 1)), (('P', 0, 1), ('G', 0, 1))]:
        require((idx[xn], idx[yn]) in exact, ('pair of (5.3) not exact', xn, yn))
    inB = {iS, iSi} | {i for i, nm in enumerate(names) if nm[0] == 'B' and nm[2] == 0}
    need = {}
    for ix in reps:
        for iy in range(Nl):
            if not isord[iy] or (ix, iy) in exact:
                continue
            if isB[ix] and names[iy][0] == 'B' and names[iy][2] == 0:
                continue                                    # B^-i B^j = B^(j-i): exact for all i, j
            if isB[ix] or isB[iy]:
                need[(ix, iy)] = []
    need1 = {(sg, iz): [] for sg in (1, -1) for iz in range(Nl) if isord[iz] and iz not in inB}
    need2 = {(sg, sg2, ki): [] for sg in (1, -1) for sg2 in (1, -1) for ki in range(1, 2 * p)}
    Breps = [ix for ix in reps if isB[ix]]
    needb = {(kind, j): [] for kind in ([('T', 1), ('T', -1)] + [('B', ix) for ix in Breps]) for j in range(p)}
    nk = n1 = n2 = nb = 0
    npt = 0
    for pc in ct['pieces']:
        lo, hi = pc['lo'], pc['hi']
        require(1 <= lo < hi <= rhi)
        eng.setup((lo + hi) / 2, (hi - lo) / 2, Ng=48, Nt=32)
        require(eng.check_branch(), 'branch')
        Ylow = eng.Y_low()
        Delta = 2 * eng.a + 2 * eng.b + (4 - A(ghi)) - eng.a * eng.b - 4 + Ylow
        require(Delta > 0 and eng.ims_low > 0, 'signature or Im s')
        require(eng.zbulk_low > A(xa), 'bulk interval')
        tail_rows_consistent(eng)
        if lo == 1:
            require(eng.Y_edge(-1)[1] < 0, 'Y(gamma, 1) < 0')
        if hi == rhi:
            qq = [A(v) for v in Q[p]]
            minus = [qq[0] + qq[1] * be + qq[3] * be * be, qq[2] + qq[4] * be, qq[5]]
            require(eng.Y_edge(1, minus)[0] > 0, 'Y(gamma, r_hi) > Q_p')
        for ix, iy, cert in pc['kern']:
            require(all(iw in neigh[ix] for iw, _ in cert[2]), 'target not adjacent')
            require(eng.check_kernel(ix, iy, cert), ('kernel', names[ix], names[iy], float(lo)))
            need[(ix, iy)].append((lo, hi))
            nk += 1
        for sg, iz, cert in pc['t1']:
            require(eng.check_tail1(sg, iz, cert), ('tail', sg, names[iz], float(lo)))
            need1[(sg, iz)].append((lo, hi))
            n1 += 1
        for sg, sg2, ki, cert in pc['t2']:
            require(eng.check_tail2(sg, sg2, ki, cert), ('double tail', sg, sg2, ki, float(lo)))
            need2[(sg, sg2, ki)].append((lo, hi))
            n2 += 1
        bx = {}
        for kind, j, x1, x2, cert in pc['bulk']:
            require(0 <= j < p and 0 <= x1 < x2 <= 1)
            if kind[0] == 'T':
                require(kind[1] in (1, -1) and len(cert) == 2)
                require(eng.check_bulk_tail(j, kind[1], x1, x2, *cert), ('bulk tail', kind, j, float(lo)))
            else:
                require(kind[1] in Breps)
                if len(cert) == 4:
                    m = names[kind[1]][1]
                    require((m > 0 and j == 0 and cert[2] == iS) or (m < 0 and j == p - 1 and cert[2] == iSi), 'bulk target')
                require(eng.check_bulk_B(kind[1], j, x1, x2, *cert), ('bulk B', names[kind[1]], j, float(lo)))
            bx.setdefault((kind, j), []).append((x1, x2))
            nb += 1
        for key, ivs in bx.items():
            if covers(ivs, xa, 1 - xa):
                needb[key].append((lo, hi))
        # point conditions on this piece
        for ix in reps:
            require(eng.check_point(ix, 'O'), ('F_w(O)', names[ix]))
        for i, nm in enumerate(names):
            if isord[i] and not (nm[0] in ('S', 'G', 'Ge') and nm[1] == 0):
                require(eng.check_point(i, 'Zc'), ('F_w(Zc)', nm, float(lo)))
        for sg in (1, -1):
            require(eng.check_tail_point(sg, 0, 'O'), ('tail at O', sg))
            for ki in range(2 * p):
                require(eng.check_tail_point(sg, ki, 'Zc'), ('tail at Zc', sg, ki))
        for j in range(1, p):
            ok = all(eng.check_bulk_Zc(j, xa + (1 - 2 * xa) * Fr(i, 4), xa + (1 - 2 * xa) * Fr(i + 1, 4)) for i in range(4))
            require(ok, ('bulk at Zc', j, float(lo)))
        npt += 1
    for key, ivs in need.items():
        require(covers(ivs, Fr(1), rhi), ('pair not covered', names[key[0]], names[key[1]]))
    for key, ivs in need1.items():
        require(covers(ivs, Fr(1), rhi), ('tail pair not covered', key[0], names[key[1]]))
    for key, ivs in need2.items():
        require(covers(ivs, Fr(1), rhi), ('double tail not covered', key))
    for key, ivs in needb.items():
        require(covers(ivs, Fr(1), rhi), ('bulk not covered', key))
    # a cover of [1, r_hi] by pieces on which the point conditions were checked: all pieces were
    require(covers([(pc['lo'], pc['hi']) for pc in ct['pieces']], Fr(1), rhi))
    rep = dict(column=(p, q), N=N, gamma_hi=str(ghi), rhi=str(rhi), J=J, K0=K0, M=M, finite_labels=Nl, representatives=len(reps),
               exact_pairs=len(exact), kernel_pairs=len(need), kernels_checked=nk, tail_pairs=len(need1), tail_kernels_checked=n1,
               double_tails=len(need2), double_tail_kernels_checked=n2, bulk_families=len(needb), bulk_kernels_checked=nb,
               pieces=len(ct['pieces']), seconds=round(time.time() - t0, 1))
    log('FAMILY VERIFIED ' + str(rep))
    return rep
