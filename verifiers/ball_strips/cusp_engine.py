#!/usr/bin/env python3
"""Rigorous engine for the strip of a Type B triple, parabolic endpoint included (Arb balls, python-flint).

Label set: the canonical labels and ALL K-translates k B^m, |m| >= 2, of powers of B = SRC.

Parameter: r >= 1, the modulus of the largest eigenvalue of B.  The eigenvalues are
      l1 = r e^{i phi},   l2 = e^{i phi}/r,   l3 = e^{-2 i phi},
phi = phi(r) being determined by |tr B - k|^2 = abc, k = 3-a-b-c  (tr B = s + k, s sbar = abc):
      F(phi) = R^2 + 1 + 2R cos 3phi - 2k (R cos phi + cos 2phi) + k^2 - abc = 0,      R = r + 1/r,
on the branch Im s > 0.  Then s = tr B - k, sbar = conj, Y = c + ab - 4 - (s + sbar); r = 1 is the parabolic
point Y = Y_B.  With P3 = (B-l1)(B-l2)/((l3-l1)(l3-l2)), Q = 1 - P3 and S_m(r) = sum_{j<m} r^(m-1-2j),
      B^m  = l3^m  P3 + l1^m  Q + e^{ i(m-1)phi} S_m (B - l1) Q
           = l3^m  P3 + l2^m  Q + e^{ i(m-1)phi} S_m (B - l2) Q,
      B^-m = l3^-m P3 + l1^-m Q + e^{-i(m-1)phi} S_m (B^-1 - 1/l1) Q                  (m >= 1),
with no difference l1 - l2 in a denominator: nothing degenerates at r = 1.

Ordinary labels: canonical ones and k B^j, 2 <= |j| <= J (rows also for J < |j| <= Jext, used as targets).
Tail labels: k B^(sg m), m >= m1 = J + 1.  Their row vectors are
      e_1 (k B^(sg m))^-1 = (unit complex number) S_m [ n + zeta1 qt + zeta2 p3 ] k^-1,
      sg = +1:  n = e_1 (B^-1 - 1/l1) Q,   qt = e^{-i phi} e_1 Q,   p3 = e_1 P3,
      sg = -1:  n = e_1 (B - l2) Q,        qt = e^{+i phi} e_1 Q,   p3 = e_1 P3,
      zeta1 = r^-m / S_m in (0, eps1],  zeta2 = e^{+-i(3m-1)phi} / S_m,  |zeta2| = 1/S_m <= eps1 := 1/S_m1(r_lo),
so that  F_{k B^(sg m)} = S_m^2 [ w^* w - |zeta2|^2 E ],  w = (n + zeta1 qt + zeta2 p3) k^-1.
A tail kernel is certified for all (zeta1, zeta2) in the box [0, eps1] x ([-eps1, eps1] + i[-eps1, eps1]), which
contains the parameters of every m >= m1 at every r of the piece.
"""
import sys
from flint import arb, acb, acb_mat, arb_mat, arb_series, acb_series, ctx, fmpq
from fractions import Fraction as Fr
import numpy as np
import math
from domains import require
import strip_engine as CK
from strip_engine import (A, fq, cos2, power_coeffs, mmul, madd, mscale, mlin, up, vnorm_upper, Checker, Tits,
                   label_names, rep_names)

if not __debug__:
    raise RuntimeError('the checks are assert statements: do not run with python -O')

PREC = CK.PREC
ORD = CK.ORD
DEG = CK.DEG
RHO_FACTOR = CK.RHO_FACTOR
NARC_MIN = CK.NARC_MIN
HTARGET = Fr(1, 128)             # half side of the squares covering the circle (only suprema are taken on them)


class CuspChecker(Checker):
    def __init__(self, p, q, n, J, phibox, Jext=None, order=ORD):
        """phibox = (phi_a, phi_b), rationals: on every piece it is checked that F(.; r) has exactly one zero in
        [phi_a, phi_b] and that this zero is the function phi(r) used on the piece.  This makes s = s(r) a single
        function on the whole parameter range, independently of the subdivision into pieces."""
        require(isinstance(order, int) and DEG + 1 < order <= 2 ** CK.NEWTON_STEPS)
        self.order = order
        ctx.prec = PREC
        self.p, self.q, self.n, self.J = p, q, n, J
        self.phibox = (Fr(phibox[0]), Fr(phibox[1]))
        require(self.phibox[0] < self.phibox[1])
        self.M = Jext if Jext is not None else 2 * J + 1          # rows are computed for |m| <= M
        require(self.M >= J >= 2)
        self.m1 = J + 1
        self.a, self.b, self.c = cos2(p), cos2(q), cos2(n)
        self.P = self.a * self.b * self.c
        self.D = self.a * self.c
        self.k = 3 - self.a - self.b - self.c
        self.names = label_names(p, q, n, self.M)
        self.index = {nm: i for i, nm in enumerate(self.names)}
        self.N = len(self.names)
        self.reps = [self.index[nm] for nm in rep_names(p, q, n, self.M)]
        self.is_ord = [nm[0] != 'B' or abs(nm[1]) <= J for nm in self.names]
        self.reps_ord = [i for i in self.reps if self.is_ord[i]]
        self.tp = power_coeffs(p, p)
        self.gp = power_coeffs(n, n)
        self.pp = power_coeffs(q, q)

    # ------------------------------------------------------------ phi(r)
    def _Fphi(self, phi, R):
        k = self.k
        return R * R + 1 + 2 * R * (3 * phi).cos() - 2 * k * (R * phi.cos() + (2 * phi).cos()) + k * k - self.P

    def _Fc(self, phi, R):
        """F(phi; R) for a ball R: mean value form in R about its midpoint (dF/dR = 2R + 2cos 3phi - 2k cos phi)"""
        if isinstance(R, acb):
            Rm = acb(R.real.mid(), R.imag.mid())
        else:
            Rm = arb(R.mid())
        return self._Fphi(phi, Rm) + (2 * R + 2 * (3 * phi).cos() - 2 * self.k * phi.cos()) * (R - Rm)

    def _dF(self, phi, R):
        k = self.k
        return -6 * R * (3 * phi).sin() + 2 * k * (R * phi.sin() + 2 * (2 * phi).sin())

    def phi_float(self, r):
        """float solution of F(phi) = 0 with Im s > 0 and the smallest Y >= 0 (the branch through Y_B)"""
        a, b, c = float(self.a.mid()), float(self.b.mid()), float(self.c.mid())
        k = 3 - a - b - c
        R = r + 1 / r
        best = None
        for ph0 in np.linspace(0.02, math.pi - 0.02, 600):
            ph = ph0
            for _ in range(60):
                F = R * R + 1 + 2 * R * math.cos(3 * ph) - 2 * k * (R * math.cos(ph) + math.cos(2 * ph)) + k * k - a * b * c
                dF = -6 * R * math.sin(3 * ph) + 2 * k * (R * math.sin(ph) + 2 * math.sin(2 * ph))
                if dF == 0:
                    break
                step = F / dF
                ph -= step
                if abs(step) < 1e-15:
                    break
            if not (0 < ph < math.pi):
                continue
            F = R * R + 1 + 2 * R * math.cos(3 * ph) - 2 * k * (R * math.cos(ph) + math.cos(2 * ph)) + k * k - a * b * c
            if abs(F) > 1e-9:
                continue
            tau = complex(math.cos(ph), math.sin(ph)) * R + complex(math.cos(2 * ph), -math.sin(2 * ph))
            s = tau - k
            Y = c + a * b - 4 - 2 * s.real
            if s.imag <= 0 or Y < -1e-9:
                continue
            if best is None or Y < best[1]:
                best = (ph, Y)
        return best

    @staticmethod
    def _Rball(Z):
        """enclosure of z + 1/z on the ball Z (real, or complex and convex), mean value form about the midpoint"""
        if isinstance(Z, acb):
            zm = acb(Z.real.mid(), Z.imag.mid())
        else:
            zm = arb(Z.mid())
        return zm + 1 / zm + (1 - 1 / (Z * Z)) * (Z - zm)

    def _phi_ball(self, rball, m):
        """enclosure of the root phi near the number m of F(.; r) for all r in rball (arb or acb):
        interval Newton about m with a centred enclosure of the derivative"""
        cplx = isinstance(rball, acb)
        R = self._Rball(rball)
        mm = acb(m) if cplx else arb(m)
        fm = self._Fc(mm, R)
        d0 = self._dF(mm, R)
        if d0.contains(0):
            raise ArithmeticError('phi not isolated: derivative')
        est = fm.abs_upper() / d0.abs_lower()
        rad = up(est * A(Fr(5, 4)) + arb(2) ** (-60))
        for _ in range(12):
            X = acb(arb(mm.real, rad), arb(mm.imag, rad)) if cplx else arb(mm, rad)
            d2 = -18 * R * (3 * X).cos() + 2 * self.k * (R * X.cos() + 4 * (2 * X).cos())       # F''
            dX = d0 + d2 * (X - mm)
            if not dX.contains(0):
                Nw = mm - fm / dX
                if X.contains_interior(Nw):
                    if not cplx:
                        # real parameter ball: for every r in it the zero lies in Nw, and for any exact point
                        # m2 of Nw it equals m2 - F(m2; r)/D with D in the enclosure F'(Nw; r); recentre.
                        for _ in range(4):
                            m2 = arb(Nw.mid())
                            d2_ = self._dF(Nw, R)
                            if d2_.contains(0):
                                break
                            N2 = m2 - self._Fc(m2, R) / d2_
                            if not (N2.rad() < Nw.rad()):
                                break
                            Nw = N2
                    return Nw
            rad = rad * A(Fr(3, 2))
        raise ArithmeticError('phi not isolated')

    @staticmethod
    def _disc_cover(r0, rho, grid):
        """complex balls (squares) whose union contains the closed disc |z - r0| <= rho"""
        rhu = up(rho)
        h = rhu / grid
        sq = []
        for i in range(grid):
            for j in range(grid):
                cx = -rhu + (2 * i + 1) * h
                cy = -rhu + (2 * j + 1) * h
                # skip a square only if it certainly does not meet the disc (ball arithmetic, no floats):
                # its distance to the centre is at least sqrt(dx^2 + dy^2), dx = max(|cx| - h, 0)
                dx = (abs(cx) - h).lower()
                dy = (abs(cy) - h).lower()
                dx = dx if dx > 0 else arb(0)
                dy = dy if dy > 0 else arb(0)
                if dx * dx + dy * dy > rhu * rhu:
                    continue
                sq.append(acb(arb(A(r0) + cx.mid(), h + cx.rad()), arb(cy.mid(), h + cy.rad())))
        return sq

    def _phi_disc(self, r0, rho, phi0, grid=1):
        """a ball X about phi0 such that F(.; z) has exactly one zero in X for every z of the closed disc
        |z - r0| <= rho.  The disc is covered by grid^2 squares Z; for each of them the interval Newton operator
        about the centre m of the one ball X,
              N = m - F(m; Z) / F'(X; Z),        F'(X; Z) contained in F'(m; Z) + F''(X; Z)(X - m),
        is defined and maps into the interior of X.  The zero is then a holomorphic function of z on the disc
        (implicit function theorem; uniqueness in the fixed ball X glues the squares)."""
        mm = acb(phi0.mid())
        sq = self._disc_cover(r0, rho, grid)
        data = []
        est = arb(0)
        for Z in sq:
            if Z.contains(0):
                raise ArithmeticError('phi on the disc: z = 0')
            R = self._Rball(Z)
            fm = self._Fc(mm, R)
            d0 = self._dF(mm, R)
            if d0.contains(0):
                raise ArithmeticError('phi not isolated on the disc: derivative')
            data.append((R, fm, d0))
            est = est.max(up(fm.abs_upper() / d0.abs_lower()))
        rad = up(est * A(Fr(5, 4)) + arb(2) ** (-60))
        for _ in range(10):
            X = acb(arb(mm.real, rad), arb(mm.imag, rad))
            ok = True
            for R, fm, d0 in data:
                d2 = -18 * R * (3 * X).cos() + 2 * self.k * (R * X.cos() + 4 * (2 * X).cos())       # F''
                dX = d0 + d2 * (X - mm)
                if dX.contains(0) or not X.contains_interior(mm - fm / dX):
                    ok = False
                    break
            if ok:
                return X, sq
            rad = rad * A(Fr(3, 2))
        raise ArithmeticError('phi not isolated on the disc')

    def _check_branch(self, r0p, delta, phi0):
        """for every r of the piece F(.; r) is strictly monotone on [phi_a, phi_b] and changes sign there; the
        zero at the centre of the piece lies inside.  Hence the continuous zero phi(r), r in the piece, is the
        unique zero in [phi_a, phi_b]."""
        pa, pb = self.phibox
        Rp = self._Rball(arb(A(r0p), A(delta)))
        Fa = self._Fc(A(pa), Rp)
        Fb = self._Fc(A(pb), Rp)
        if not ((Fa > 0 and Fb < 0) or (Fa < 0 and Fb > 0)):
            raise ArithmeticError('branch box: no sign change')
        NS = 8
        for i in range(NS):
            lo = pa + (pb - pa) * Fr(i, NS)
            hi = pa + (pb - pa) * Fr(i + 1, NS)
            Phi = arb(A((lo + hi) / 2), A((hi - lo) / 2))
            if self._dF(Phi, Rp).contains(0):
                raise ArithmeticError('branch box: derivative')
        if not (A(pa) < phi0 and phi0 < A(pb)):
            raise ArithmeticError('branch box: centre')

    def Y_point(self, r):
        """enclosure of Y at the rational parameter r >= 1, on the branch fixed by the box (phi_a, phi_b)"""
        ctx.prec = PREC
        r = Fr(r)
        require(r >= 1)
        pf = self.phi_float(float(r))
        if pf is None:
            raise ArithmeticError('no branch for phi')
        phi = self._phi_ball(A(r), pf[0])
        pa, pb = self.phibox
        R = A(r) + 1 / A(r)
        Fa = self._Fphi(A(pa), R)
        Fb = self._Fphi(A(pb), R)
        require((Fa > 0 and Fb < 0) or (Fa < 0 and Fb > 0), 'branch box: no sign change')
        NS = 8
        for i in range(NS):
            lo = pa + (pb - pa) * Fr(i, NS)
            hi = pa + (pb - pa) * Fr(i + 1, NS)
            require(not self._dF(arb(A((lo + hi) / 2), A((hi - lo) / 2)), R).contains(0), 'branch box: derivative')
        require(A(pa) < phi and phi < A(pb), 'branch box: value')
        res = 2 * (R * phi.cos() + (2 * phi).cos() - self.k)                # s + sbar
        return self.c + self.a * self.b - 4 - res

    # ------------------------------------------------------------ the model over a ring
    def _spectral_model(self, rr, e1p, e1m, one):
        """rr: the parameter; e1p = e^{i phi}, e1m = e^{-i phi} (ring elements)"""
        R = rr + 1 / rr
        e2p = e1p * e1p
        e2m = e1m * e1m
        tau = e1p * R + e2m
        taut = e1m * R + e2p
        s = tau - self.k
        st = taut - self.k
        md = self._model(s, st, one)
        ri = 1 / rr
        l1 = rr * e1p
        l1i = ri * e1m
        l2 = e1p * ri
        l3 = e2m
        B = md['SRC']
        I3 = md['I3']
        Bi = mmul(md['C'], mmul(md['R'], md['S']))
        den = (l3 - l1) * (l3 - l2)
        P3 = mscale(1 / den, mmul(madd(B, mscale(-l1, I3)), madd(B, mscale(-l2, I3))))
        Q = madd(I3, mscale(-one, P3))
        BQ = mmul(madd(B, mscale(-l1, I3)), Q)                 # (B - l1) Q
        BiQ = mmul(madd(Bi, mscale(-l1i, I3)), Q)              # (B^-1 - 1/l1) Q
        B2Q = madd(BQ, mscale(l1 - l2, Q))                     # (B - l2) Q
        M = self.M
        rp = [one]
        rm = [one]
        ep = [one]
        em = [one]
        for _ in range(2 * M + 2):
            rp.append(rp[-1] * rr)
            rm.append(rm[-1] * ri)
            ep.append(ep[-1] * e1p)
            em.append(em[-1] * e1m)

        def Bpow(m):
            mm_ = abs(m)
            Sm = None
            for j in range(mm_):
                e = mm_ - 1 - 2 * j
                term = rp[e] if e >= 0 else rm[-e]
                Sm = term if Sm is None else Sm + term
            if m > 0:
                l1m = rp[mm_] * ep[mm_]
                l3m = em[2 * mm_]
                Dm = ep[mm_ - 1] * Sm
                return madd(madd(mscale(l3m, P3), mscale(l1m, Q)), mscale(Dm, BQ))
            l1m = rm[mm_] * em[mm_]
            l3m = ep[2 * mm_]
            Dm = em[mm_ - 1] * Sm
            return madd(madd(mscale(l3m, P3), mscale(l1m, Q)), mscale(Dm, BiQ))
        md['s'] = s
        md['st'] = st
        e1Q = [Q[0]]
        e1P3 = [P3[0]]
        md['tail'] = {+1: ([BiQ[0]], mscale(e1m, e1Q), e1P3),            # (n, qt, p3) as 1x3 matrices
                      -1: ([B2Q[0]], mscale(e1p, e1Q), e1P3)}
        return md, Bpow

    def _kinv_rows(self, md, v):
        """v k^-1 for all k in K (index ki as in the labels): list of 2p row vectors (1x3 over the ring)"""
        p = self.p
        vR = mmul(v, md['R'])
        base = [[mmul(v, md['powCR'][j]) for j in range(3)], [mmul(vR, md['powCR'][j]) for j in range(3)]]
        out = []
        for ki in range(2 * p):
            refl = 1 if ki >= p else 0
            t = self.tp[ki - p * refl]
            out.append(mlin([(t[jj], base[refl][jj]) for jj in range(3)]))
        return out

    def _labels(self, md, Bpow, want_reps):
        p, M = self.p, self.M
        one = md['one']
        e1 = [[one, one * 0, one * 0]]
        VG = [[mmul(mmul(e1, md['powRS'][i]), md['powCR'][j]) for j in range(3)] for i in range(3)]
        VP = [[mmul(mmul(e1, md['powCS'][i]), md['powCR'][j]) for j in range(3)] for i in range(3)]
        rows = [None] * self.N
        Bm = {}
        XB = {}
        for m in range(2, M + 1):
            for sg in (1, -1):
                Bm[sg * m] = Bpow(sg * m)
        for m in range(2, M + 1):
            for sg in (1, -1):
                x = mmul(e1, Bm[-sg * m])                        # e1 (k B^{sg m})^-1 = e1 B^{-sg m} k^-1
                xR = mmul(x, md['R'])
                XB[(sg * m, 0)] = [mmul(x, md['powCR'][j]) for j in range(3)]
                XB[(sg * m, 1)] = [mmul(xR, md['powCR'][j]) for j in range(3)]
        for i, nm in enumerate(self.names):
            if nm[0] == 'G':
                g = self.gp[nm[2] + 1]
                t = self.tp[nm[1]]
                rows[i] = mlin([(g[ii] * t[jj], VG[ii][jj]) for ii in range(3) for jj in range(3)])[0]
            elif nm[0] == 'P':
                g = self.pp[nm[2] + 1]
                t = self.tp[nm[1]]
                rows[i] = mlin([(g[ii] * t[jj], VP[ii][jj]) for ii in range(3) for jj in range(3)])[0]
            else:
                ki = nm[2]
                refl = 1 if ki >= p else 0
                t = self.tp[ki - p * refl]
                rows[i] = mlin([(t[jj], XB[(nm[1], refl)][jj]) for jj in range(3)])[0]
        X = {}
        if want_reps:
            for ix in self.reps:
                nm = self.names[ix]
                if nm[0] == 'G':
                    g = self.gp[nm[2] + 1]
                    X[ix] = mlin([(g[ii], md['powSR'][ii]) for ii in range(3)])
                elif nm[0] == 'P':
                    g = self.pp[nm[2] + 1]
                    X[ix] = mlin([(g[ii], md['powSC'][ii]) for ii in range(3)])
                else:
                    X[ix] = Bm[nm[1]]
        # tail vectors for all k: TV[(sg, ki)] = (n k^-1, qt k^-1, p3 k^-1)
        TV = {}
        for sg in (1, -1):
            n_, qt_, p3_ = md['tail'][sg]
            nk = self._kinv_rows(md, n_)
            qk = self._kinv_rows(md, qt_)
            pk = self._kinv_rows(md, p3_)
            for ki in range(2 * p):
                TV[(sg, ki)] = (nk[ki][0], qk[ki][0], pk[ki][0])
        return rows, X, TV

    # ------------------------------------------------------------ Taylor models on a piece of r
    def setup(self, r0p, delta):
        """piece [r0p - delta, r0p + delta] of the parameter r (exact rationals), r0p - delta >= 1"""
        ord_ = self.order
        ctx.prec = PREC
        ctx.cap = ord_
        r0p = Fr(r0p)
        delta = Fr(delta)
        require(r0p - delta >= 1 and delta > 0)
        self.x0, self.delta = r0p, delta
        d = self.d = A(delta)
        rho = A(RHO_FACTOR) * d
        q_ = up(d / rho)
        self.tail = up(q_ ** ord_ / (1 - q_))
        dpow = [d ** k for k in range(ord_)]
        a, c, D = self.a, self.c, self.D
        iu = acb(0, 1)
        # eps1 = 1 / S_m1(r_lo), exact
        rlo = r0p - delta
        self.eps1 = 1 / sum(rlo ** (self.m1 - 1 - 2 * j) for j in range(self.m1))
        # ---- point r0p: power series in t = r - r0p
        pf = self.phi_float(float(r0p))
        if pf is None:
            raise ArithmeticError('no branch for phi')
        phi0 = self._phi_ball(A(r0p), pf[0])
        self._check_branch(r0p, delta, phi0)
        # the closed disc |z - r0p| <= rho: phi extends to a holomorphic function with values in X, the
        # denominator of the projector P3 does not vanish, z != 0
        Xd = None
        for grid in (1, 4, 8):
            try:
                Xd, squares = self._phi_disc(r0p, rho, phi0, grid)
                break
            except ArithmeticError:
                pass
        if Xd is None:
            raise ArithmeticError('phi not isolated on the disc')
        if not Xd.contains(acb(phi0)):
            raise ArithmeticError('centre value outside the disc ball')
        eX = (iu * Xd).exp()
        eXm = (-iu * Xd).exp()
        for Dz in self._disc_cover(r0p, rho, 8):
            # lambda3 - lambda1, lambda3 - lambda2 and z do not vanish for z in the disc, phi in X
            if Dz.contains(0) or (eXm * eXm - Dz * eX).contains(0) or (eXm * eXm - eX / Dz).contains(0):
                raise ArithmeticError('projector denominator on the disc')
        self.Xdisc = Xd
        rs = arb_series([A(r0p), 1])
        Rs = rs + 1 / rs
        # Taylor coefficients of phi one at a time: if ph is correct below order k, the coefficient of t^k in
        # F(ph, R) equals -F'(phi0) phi_k
        dF0 = self._dF(phi0, A(r0p) + 1 / A(r0p))
        if dF0.contains(0):
            raise ArithmeticError('phi not isolated at the centre')
        coeffs = [phi0]
        for k in range(1, ord_):
            ph = arb_series(coeffs)
            coeffs.append(-self._Fphi(ph, Rs)[k] / dF0)
        ph = arb_series(coeffs)
        self.phi_series = ph
        cs, sn = ph.cos(), ph.sin()
        e1p = acb_series(cs) + iu * acb_series(sn)
        e1m = acb_series(cs) - iu * acb_series(sn)
        one = acb_series([acb(1)])
        md, Bpow = self._spectral_model(acb_series(rs), e1p, e1m, one)
        s, st = md['s'], md['st']
        rows, X, TV = self._labels(md, Bpow, True)
        # ---- suprema on the circle |z - r0p| = rho
        NARC = max(NARC_MIN, int(math.ceil(float(RHO_FACTOR * delta) * math.pi / float(HTARGET))))
        hh = up(rho * arb.pi() / NARC * A(Fr(101, 100)))
        sup_rows = [arb(0)] * self.N
        sup_TV = {key: [arb(0)] * 3 for key in TV}
        sup_s = arb(0)
        sup_st = arb(0)
        phc = [float(ph[k].mid()) for k in range(ord_)]
        for j in range(NARC):
            ang = 2 * arb.pi() * j / NARC
            zc = A(r0p) + rho * acb(ang.cos(), ang.sin())
            Z = acb(arb(zc.real.mid(), hh + zc.real.rad()), arb(zc.imag.mid(), hh + zc.imag.rad()))
            tc = complex(float(zc.real.mid()) - float(r0p), float(zc.imag.mid()))
            guess = sum(phc[k] * tc ** k for k in range(ord_))
            phz = self._phi_ball(Z, acb(guess.real, guess.imag))
            if not Xd.contains(phz):
                raise ArithmeticError('circle value of phi outside the disc ball')
            ez = (iu * phz).exp()
            ezm = (-iu * phz).exp()
            mz, Bpz = self._spectral_model(Z, ez, ezm, acb(1))
            rowsz, _, TVz = self._labels(mz, Bpz, False)
            for i in range(self.N):
                sup_rows[i] = sup_rows[i].max(vnorm_upper(rowsz[i]))
            for key in TV:
                for a_ in range(3):
                    sup_TV[key][a_] = sup_TV[key][a_].max(vnorm_upper(TVz[key][a_]))
            sup_s = sup_s.max(up(mz['s'].abs_upper()))
            sup_st = sup_st.max(up(mz['st'].abs_upper()))

        def model_of(row, sp):
            cf = [[row[jx][k] for jx in range(3)] for k in range(ord_)]
            nk = [vnorm_upper(v) for v in cf]
            eps = sp * self.tail
            for k in range(DEG + 1, ord_):
                eps = eps + nk[k] * dpow[k]
            eps = up(eps)
            tot = eps
            for k in range(DEG + 1):
                tot = tot + nk[k] * dpow[k]
            return [acb_mat(1, 3, cf[k]) for k in range(DEG + 1)], eps, nk[0], up(tot)
        self.rk = []
        self.eps = []
        self.theta = []
        self.nrm = []
        self.sup = []
        for i in range(self.N):
            rk, eps, n0, tot = model_of(rows[i], up(sup_rows[i]))
            self.rk.append(rk)
            self.eps.append(eps)
            th = math.sqrt(float(eps.upper()) / float(n0.upper()))
            self.theta.append(Fr(min(0.25, max(th, 2.0 ** -30))))
            self.nrm.append((n0, tot))
            self.sup.append(up(sup_rows[i]))
        self.TV = {key: [model_of(TV[key][a_], up(sup_TV[key][a_])) for a_ in range(3)] for key in TV}
        nB = 2 * DEG
        self.bern = [[sum(Fr(math.comb(i, j), math.comb(nB, j)) * math.comb(k, j) * 2 ** j * (-1) ** (k - j)
                          for j in range(min(i, k) + 1)) * delta ** k for k in range(nB + 1)] for i in range(nB + 1)]
        self.Xmat = {ix: acb_mat(3, 3, [X[ix][i][j][0] for i in range(3) for j in range(3)]) for ix in X}
        H = md['H']
        self.H0 = acb_mat(3, 3, [H[i][j][0] for i in range(3) for j in range(3)])
        self.H1 = acb_mat(3, 3, [H[i][j][1] for i in range(3) for j in range(3)])

        def srem(ser, zsup, start=2):
            tot = zsup * self.tail
            for k in range(start, ord_):
                tot = tot + ser[k].abs_upper() * dpow[k]
            return tot
        self.rhoH = up((srem(s, sup_s) ** 2 + srem(st, sup_st) ** 2).sqrt())
        O = md['O']
        self.O0 = acb_mat(3, 1, [O[j][0] for j in range(3)])
        o0 = vnorm_upper([O[j][0] for j in range(3)])
        var = up(arb(5).sqrt() * (srem(s, sup_s) + s[1].abs_upper() * d))
        self.Onrm = (o0, up(o0 + var))
        st0 = st[0]
        self.Zc0 = acb_mat(3, 1, [a - 2 * st0 / c, 2 * a - st0, a * (4 - c)])
        dst = srem(st, sup_st) + st[1].abs_upper() * d
        z0 = vnorm_upper(self.Zc0.entries())
        self.Zcnrm = (z0, up(z0 + (4 / (c * c) + 1).sqrt() * dst))
        self.Zc1max = up((a - 2 * st0 / c).abs_upper() + 2 / c * dst)
        self._F = {}
        self._tC = {}
        self.E = acb_mat(3, 3, [1, 0, 0, 0, 0, 0, 0, 0, 0])
        self.I3 = acb_mat(3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1])
        # ---- Y and Im s at the two ends of the piece and on the piece
        ys = [-(s[k] + st[k]).real for k in range(ord_)]
        ys[0] = ys[0] + c + a * self.b - 4
        yrem = (sup_s + sup_st) * self.tail

        def Yat(tt):
            tot = arb(0)
            for k in range(ord_):
                tot = tot + ys[k] * tt ** k
            return tot + arb(0, yrem.upper())
        self.Y_left = Yat(-d)
        self.Y_right = Yat(d)
        var = yrem
        for k in range(1, ord_):
            var = var + ys[k].abs_upper() * dpow[k]
        self.Y_low = ys[0] - var                                # lower bound of Y on the piece
        ims_low = s[0].imag - srem(s, sup_s, 1)                 # lower bound of Im s on the piece
        self.ims_low = ims_low
        self.Hb = [self.H0 + A(Fr(2 * b_, nB) - 1) * d * self.H1 - self.rhoH * self.I3 for b_ in range(nB + 1)]

    # ------------------------------------------------------------ tails
    def _gram(self, u, v):
        """Bernstein coefficient matrices on [-d, d] (degree 2 DEG) of u(t)^* v(t), u, v lists of 1x3 matrices"""
        us = [x.conjugate().transpose() for x in u]
        U = []
        for k in range(2 * DEG + 1):
            acc = None
            for a_ in range(max(0, k - DEG), min(DEG, k) + 1):
                term = us[a_] * v[k - a_]
                acc = term if acc is None else acc + term
            U.append(acc)
        return [sum((A(self.bern[b][k]) * U[k] for k in range(1, 2 * DEG + 1)), A(self.bern[b][0]) * U[0])
                for b in range(2 * DEG + 1)]

    def tailC(self, sg, ki):
        """C[b][(i,j,k)]: Bernstein coefficient matrices in (t; zeta1, x, y), zeta2 = x + iy, of a lower bound of
        w^* w - |zeta2|^2 E,   w = (n + zeta1 qt + zeta2 p3) k^-1,  on  piece x [0,eps1] x [-eps1,eps1]^2"""
        key = (sg, ki)
        if key in self._tC:
            return self._tC[key]
        (nv, en, n0, _), (qv, eq, _, _), (pv, ep_, _, _) = self.TV[key]
        e1 = A(self.eps1)
        epsw = up(en + e1 * eq + e1 * A(Fr(3, 2)) * ep_)             # |zeta2| <= sqrt2 eps1 on the square
        th = Fr(min(0.25, max(math.sqrt(float(epsw.upper()) / float(n0.upper())), 2.0 ** -30)))
        iu = acb(0, 1)
        Gnn = self._gram(nv, nv)
        Gqq = self._gram(qv, qv)
        Gpp = self._gram(pv, pv)
        Gnq = self._gram(nv, qv)
        Gnp = self._gram(nv, pv)
        Gqp = self._gram(qv, pv)
        ct = lambda Mx: Mx.conjugate().transpose()
        nb = 2 * DEG + 1
        z1 = [arb(0), e1 / 2, e1]
        z1s = [arb(0), arb(0), e1 * e1]
        xs = [-e1, arb(0), e1]
        x2 = [e1 * e1, -e1 * e1, e1 * e1]
        err = A(1 / th - 1) * epsw * epsw
        fac = A(1 - th)
        out = []
        for b in range(nb):
            Hnq = Gnq[b] + ct(Gnq[b])
            Hnp = Gnp[b] + ct(Gnp[b])
            Hqp = Gqp[b] + ct(Gqp[b])
            Inp = iu * Gnp[b] - iu * ct(Gnp[b])
            Iqp = iu * Gqp[b] - iu * ct(Gqp[b])
            d_ = {}
            for i in range(3):
                Ai = Gnn[b] + z1[i] * Hnq + z1s[i] * Gqq[b]
                for j in range(3):
                    Aij = Ai + xs[j] * Hnp + (z1[i] * xs[j]) * Hqp
                    for k in range(3):
                        xy2 = x2[j] + x2[k]
                        W = Aij + xs[k] * Inp + (z1[i] * xs[k]) * Iqp + xy2 * Gpp[b]
                        d_[(i, j, k)] = fac * W - xy2 * self.E - up(err) * self.I3
            out.append(d_)
        self._tC[key] = out
        return out

    def check_tail1(self, sg, iz, cert):
        """F_z + al F_{B^(sg m)} / S_m^2 + mu H > 0 on the piece, for all m >= m1 (z a label with a row)"""
        al, mu = cert
        if not (al > 0 and mu > 0 and 0 <= iz < self.N):
            return False
        C = self.tailC(sg, 0)
        Pz = self.Pmodel(iz)
        th = self.theta[iz]
        errz = up(A(1 / th - 1) * self.eps[iz] * self.eps[iz])
        alA, muA = A(Fr(al)), A(Fr(mu))
        fz = A(1 - th)
        for b in range(2 * DEG + 1):
            base = fz * Pz[b] - self.E - errz * self.I3 + muA * self.Hb[b]
            for key, Cm in C[b].items():
                if not self._posdef(base + alA * Cm):
                    return False
        return True

    def check_tail2(self, sg, sg2, ki, cert):
        """F_{k B^(sg2 j)} / S_j^2 + al F_{B^(sg m)} / S_m^2 + mu H > 0 on the piece, all m, j >= m1"""
        al, mu = cert
        if not (al > 0 and mu > 0 and 1 <= ki < 2 * self.p):
            return False
        C1 = self.tailC(sg, 0)
        C2 = self.tailC(sg2, ki)
        alA, muA = A(Fr(al)), A(Fr(mu))
        for b in range(2 * DEG + 1):
            hb = muA * self.Hb[b]
            for Cm2 in C2[b].values():
                base = Cm2 + hb
                for Cm1 in C1[b].values():
                    if not self._posdef(base + alA * Cm1):
                        return False
        return True

    def _tail_low(self, sg, ki, v0, vn0, vntot):
        """lower bound of |w v| on the piece and the box, v a vector function with v(0) = v0, |v(0)| <= vn0,
        |v| <= vntot"""
        (nv, en, n0, ntot), (qv, eq, q0, qtot), (pv, ep_, p0, ptot) = self.TV[(sg, ki)]
        c0 = (nv[0] * v0)[0, 0]
        e1 = A(self.eps1)
        return c0.abs_lower() - (ntot * vntot - n0 * vn0) - e1 * (qtot + A(Fr(3, 2)) * ptot) * vntot

    def check_tail_interior(self, sg):
        """F_{k B^(sg m)}(O) > 0 for all m >= m1, with a positive lower bound of |r O| / S_m (local finiteness)"""
        low = self._tail_low(sg, 0, self.O0, self.Onrm[0], self.Onrm[1])
        return bool(low > 0) and bool(low / A(self.eps1) > 4 - self.a)

    def check_tail_Zc(self, sg, ki):
        """F_{k B^(sg m)}(Z_c) > 0 for all m >= m1"""
        low = self._tail_low(sg, ki, self.Zc0, self.Zcnrm[0], self.Zcnrm[1])
        return bool(low / A(self.eps1) > self.Zc1max)

    # ------------------------------------------------------------ float export
    def export(self):
        out = Checker.export(self)

        def cv(Mx):
            return np.array([complex(e) for e in Mx.entries()], dtype=complex).reshape(Mx.nrows(), Mx.ncols())
        out['TV'] = {key: [[cv(m_)[0] for m_ in mod[0]] for mod in self.TV[key]] for key in self.TV}
        out['eps1'] = float(self.eps1)
        return out


# ====================================================================================================
class CuspAbstract:
    """orbit points in the Fuchsian triangle group; targets may be powers of B with any exponent"""

    def __init__(self, ck):
        self.ck = ck
        p = ck.p
        self.T = Tits(ck.p, ck.q, ck.n)
        old = ctx.prec
        ctx.prec = self.T.prec
        T = self.T
        gen = T.gen

        def powers(Mx, k):
            out = [T.I3]
            for _ in range(k):
                out.append(out[-1] * Mx)
            return out
        RC = gen['R'] * gen['C']
        self.pT = powers(RC, p)
        pSR = powers(gen['S'] * gen['R'], ck.n)
        pSC = powers(gen['S'] * gen['C'], ck.q)
        pRS = powers(gen['R'] * gen['S'], ck.n)
        pCS = powers(gen['C'] * gen['S'], ck.q)
        self.B = gen['S'] * RC
        self.Bi = gen['C'] * gen['R'] * gen['S']
        self.pB = [T.I3]
        self.pBi = [T.I3]
        self.genR = gen['R']
        self.inv = {}
        self.pts = []
        for i, nm in enumerate(ck.names):
            if nm[0] == 'G':
                Mx = self.pT[nm[1]] * pSR[nm[2] + 1]
                self.pts.append(Mx * T.v)
            elif nm[0] == 'P':
                Mx = self.pT[nm[1]] * pSC[nm[2] + 1]
                self.pts.append(Mx * T.v)
            else:
                self.pts.append(self.point_B(nm[1], nm[2]))
        for ix in ck.reps:
            nm = ck.names[ix]
            if nm[0] == 'G':
                self.inv[ix] = pRS[nm[2] + 1]
            elif nm[0] == 'P':
                self.inv[ix] = pCS[nm[2] + 1]
            else:
                self.inv[ix] = self.Bpower(-nm[1])
        ctx.prec = old

    def Bpower(self, m):
        old = ctx.prec
        ctx.prec = self.T.prec
        lst, g = (self.pB, self.B) if m >= 0 else (self.pBi, self.Bi)
        while len(lst) <= abs(m):
            lst.append(lst[-1] * g)
        ctx.prec = old
        return lst[abs(m)]

    def point_B(self, m, ki):
        """orbit point of k B^m, any integer m"""
        old = ctx.prec
        ctx.prec = self.T.prec
        p = self.ck.p
        k = self.pT[ki] if ki < p else self.pT[ki - p] * self.genR
        pt = k * self.Bpower(m) * self.T.v
        ctx.prec = old
        return pt

    def exact(self, ix, iy, tgt):
        """is x^-1 y K = v K?  tgt: label index, -1 (v = e), or ('B', m, ki) with any m"""
        old = ctx.prec
        ctx.prec = self.T.prec
        pt = self.inv[ix] * self.pts[iy]
        ctx.prec = old
        if isinstance(tgt, tuple):
            require(tgt[0] == 'B' and 0 <= tgt[2] < 2 * self.ck.p)
            tp_ = self.point_B(int(tgt[1]), int(tgt[2]))
        else:
            tp_ = self.T.v if tgt < 0 else self.pts[tgt]
        return self.T.same(pt, tp_)
