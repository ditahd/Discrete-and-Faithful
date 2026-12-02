#!/usr/bin/env python3
"""Bivariate (gamma, r) Taylor-series core and G-chain bulk bounds for infinite family certificates.

Encloses all group matrices, spectral functions, powers of B, tail vectors, and
chain vectors on a parameter box gamma = 4 - c in [gc - dg, gc + dg], r >= 1
using polynomials of degree DG in g = gamma - gc with power-series coefficients
in t = r - r0 and Cauchy polydisc remainders (Arb/Acb ball arithmetic).

Also encloses the uniform two-term tail-versus-chain-bulk kernels on
gamma-box x r-piece x [xi1, xi2] x tail-box via tensor Bernstein bounds.
"""
import math
import sys
import time
from fractions import Fraction as Fr

from flint import acb, acb_mat, acb_series, arb, arb_series, ctx
import numpy as np

from domains import require
from strip_engine import A, cos2, madd, mlin, mmul, mscale, power_coeffs, up, vnorm_upper

PREC = 128
ORD = 20
DG = 6                         # degree in g kept in the jets


class GP:
    """truncated polynomial in g of degree <= DG; coefficients in a commutative ring (acb_series or acb)"""
    __slots__ = ('c',)

    def __init__(self, c):
        self.c = list(c)
        require(len(self.c) == DG + 1)

    @staticmethod
    def const(x, zero):
        return GP([x] + [zero] * DG)

    def _lift(self, o):
        if isinstance(o, GP):
            return o
        z = self.c[0] * 0
        return GP([z + o] + [z] * DG)

    def __add__(self, o):
        o = self._lift(o)
        return GP([x + y for x, y in zip(self.c, o.c)])
    __radd__ = __add__

    def __neg__(self):
        return GP([-x for x in self.c])

    def __sub__(self, o):
        o = self._lift(o)
        return GP([x - y for x, y in zip(self.c, o.c)])

    def __rsub__(self, o):
        return self._lift(o) - self

    def __mul__(self, o):
        if not isinstance(o, GP):
            return GP([x * o for x in self.c])
        out = []
        for k in range(DG + 1):
            acc = self.c[0] * o.c[k]
            for i in range(1, k + 1):
                acc = acc + self.c[i] * o.c[k - i]
            out.append(acc)
        return GP(out)
    __rmul__ = __mul__

    def inv(self):
        b0i = 1 / self.c[0]
        out = [b0i]
        for k in range(1, DG + 1):
            acc = self.c[1] * out[k - 1]
            for i in range(2, k + 1):
                acc = acc + self.c[i] * out[k - i]
            out.append(-(b0i * acc))
        return GP(out)

    def __truediv__(self, o):
        if isinstance(o, GP):
            return self * o.inv()
        return GP([x / o for x in self.c])

    def __rtruediv__(self, o):
        return self.inv() * o

    def expi(self, sign=1):
        """exp(sign * i * self)"""
        iu = acb(0, sign)
        e0 = (self.c[0] * iu).exp()
        nu = GP([self.c[0] * 0] + [x * iu for x in self.c[1:]])
        term = GP.const(self.c[0] * 0 + 1, self.c[0] * 0)
        tot = term
        for k in range(1, DG + 1):
            term = term * nu / k
            tot = tot + term
        return tot * e0


class FamCore:
    def __init__(self, p, q, gam_c, dg, rhog_factor=6, phibox=(Fr(187, 100), Fr(192, 100))):
        """gamma in [gam_c - dg, gam_c + dg] (rationals); phibox: the branch (the zero of F in this interval)"""
        ctx.prec = PREC
        self.p, self.q = p, q
        self.phibox = (Fr(phibox[0]), Fr(phibox[1]))
        self.gc, self.dg = Fr(gam_c), Fr(dg)
        self.rhog = Fr(rhog_factor) * self.dg
        self.a, self.b = cos2(p), cos2(q)
        self.tp = power_coeffs(p, p)
        self.pp = power_coeffs(q, q)

    # ------------------------------------------------------------ scalar equation
    def _F(self, E, Ei, R, c):
        """F(phi; R, c) with E = e^{i phi}, Ei = e^{-i phi}: any ring"""
        k = 3 - self.a - self.b - c
        c1 = (E + Ei) / 2
        c2 = (E * E + Ei * Ei) / 2
        c3 = (E * E * E + Ei * Ei * Ei) / 2
        return R * R + 1 + 2 * R * c3 - 2 * k * (R * c1 + c2) + k * k - self.a * self.b * c

    def _dF(self, E, Ei, R, c):
        k = 3 - self.a - self.b - c
        iu = acb(0, 1)
        s1 = (E - Ei) / (2 * iu)
        s2 = (E * E - Ei * Ei) / (2 * iu)
        s3 = (E * E * E - Ei * Ei * Ei) / (2 * iu)
        return -6 * R * s3 + 2 * k * (R * s1 + 2 * s2)

    def Fnum(self, phi, R, c):
        """arb / acb version"""
        k = 3 - self.a - self.b - c
        return R * R + 1 + 2 * R * (3 * phi).cos() - 2 * k * (R * phi.cos() + (2 * phi).cos()) + k * k - self.a * self.b * c

    def dFnum(self, phi, R, c):
        k = 3 - self.a - self.b - c
        return -6 * R * (3 * phi).sin() + 2 * k * (R * phi.sin() + 2 * (2 * phi).sin())

    def d2Fnum(self, phi, R, c):
        k = 3 - self.a - self.b - c
        return -18 * R * (3 * phi).cos() + 2 * k * (R * phi.cos() + 4 * (2 * phi).cos())

    def Fc(self, phi, R, c):
        """F(phi; R, c) for balls R, c and a point phi: mean value form about the midpoints.
        dF/dR = 2R + 2cos3phi - 2k cos phi;   dF/dc = 2(R cos phi + cos 2phi) - 2k - ab   (k = 3 - a - b - c)"""
        mid = lambda x: acb(x.real.mid(), x.imag.mid()) if isinstance(x, acb) else arb(x.mid())
        Rm, cm = mid(R), mid(c)
        k = 3 - self.a - self.b - c
        dR = 2 * R + 2 * (3 * phi).cos() - 2 * k * phi.cos()
        dc = 2 * (R * phi.cos() + (2 * phi).cos()) - 2 * k - self.a * self.b
        return self.Fnum(phi, Rm, cm) + dR * (R - Rm) + dc * (c - cm)

    @staticmethod
    def Rball(Z):
        zm = acb(Z.real.mid(), Z.imag.mid()) if isinstance(Z, acb) else arb(Z.mid())
        return zm + 1 / zm + (1 - 1 / (Z * Z)) * (Z - zm)

    def phi_float(self, r, gam):
        """float zero with Im s > 0 and the smallest |Y| (Type A: Y may be negative near r = 1)"""
        a, b = float(self.a.mid()), float(self.b.mid())
        c = 4 - gam
        k = 3 - a - b - c
        R = r + 1 / r
        best = None
        for ph0 in np.linspace(0.02, math.pi - 0.02, 400):
            ph = ph0
            for _ in range(60):
                F = R * R + 1 + 2 * R * math.cos(3 * ph) - 2 * k * (R * math.cos(ph) + math.cos(2 * ph)) + k * k - a * b * c
                dF = -6 * R * math.sin(3 * ph) + 2 * k * (R * math.sin(ph) + 2 * math.sin(2 * ph))
                if dF == 0:
                    break
                st = F / dF
                ph -= st
                if abs(st) < 1e-15:
                    break
            if not (float(self.phibox[0]) < ph < float(self.phibox[1])):
                continue
            F = R * R + 1 + 2 * R * math.cos(3 * ph) - 2 * k * (R * math.cos(ph) + math.cos(2 * ph)) + k * k - a * b * c
            if abs(F) > 1e-9:
                continue
            tau = complex(math.cos(ph), math.sin(ph)) * R + complex(math.cos(2 * ph), -math.sin(2 * ph))
            s = tau - k
            Y = c + a * b - 4 - 2 * s.real
            best = (ph, Y)
        return best

    def phi_ball(self, Z, G, m):
        """enclosure of the zero near the number m for all (z, c) in Z x (4 - G) (real or complex balls)"""
        cplx = isinstance(Z, acb) or isinstance(G, acb)
        R = self.Rball(Z)
        c = 4 - G
        mm = acb(m) if cplx else arb(m)
        fm = self.Fc(mm, R, c)
        d0 = self.dFnum(mm, R, c)
        if d0.contains(0):
            raise ArithmeticError('phi: derivative')
        rad = up(fm.abs_upper() / d0.abs_lower() * A(Fr(5, 4)) + arb(2) ** (-60))
        for _ in range(12):
            X = acb(arb(mm.real, rad), arb(mm.imag, rad)) if cplx else arb(mm, rad)
            dX = d0 + self.d2Fnum(X, R, c) * (X - mm)
            if not dX.contains(0):
                Nw = mm - fm / dX
                if X.contains_interior(Nw):
                    return Nw
            rad = rad * A(Fr(3, 2))
        raise ArithmeticError('phi not isolated')

    # ------------------------------------------------------------ model over a ring
    def model(self, s, st, c, one):
        a = self.a
        D = a * c
        z = one * 0
        S = [[one, -one, st / D], [z, -one, z], [z, z, -one]]
        R = [[-one, z, z], [-(c * one), one, -one], [z, z, -one]]
        C = [[-one, z, z], [z, -one, z], [s, -(a * one), one]]
        H = [[2 * D * one, -(D * one), st], [-(D * one), 2 * a * one, -(a * one)], [s, -(a * one), 2 * one]]
        I3 = [[one, z, z], [z, one, z], [z, z, one]]
        CS, CR = mmul(C, S), mmul(C, R)
        SRC = mmul(S, mmul(R, C))
        CRS = mmul(C, mmul(R, S))
        return dict(S=S, R=R, C=C, H=H, I3=I3, one=one, powCR=[I3, CR, mmul(CR, CR)], powCS=[I3, CS, mmul(CS, CS)],
                    B=SRC, Bi=CRS, s=s, st=st, c=c)

    def vectors(self, rr, E, Ei, c, one, M):
        """rows (1x3 over the ring) of everything the family engine needs.  E = e^{i phi}, Ei = e^{-i phi}."""
        R = rr + 1 / rr
        k = 3 - self.a - self.b - c
        E2 = E * E
        Ei2 = Ei * Ei
        s = E * R + Ei2 - k
        st = Ei * R + E2 - k
        md = self.model(s, st, c, one)
        ri = 1 / rr
        l1 = rr * E
        l1i = ri * Ei
        l2 = E * ri
        l3 = Ei2
        B, Bi, I3 = md['B'], md['Bi'], md['I3']
        den = (l3 - l1) * (l3 - l2)
        P3 = mscale(1 / den, mmul(madd(B, mscale(-l1, I3)), madd(B, mscale(-l2, I3))))
        Q = madd(I3, mscale(-one, P3))
        BQ = mmul(madd(B, mscale(-l1, I3)), Q)
        BiQ = mmul(madd(Bi, mscale(-l1i, I3)), Q)
        B2Q = madd(BQ, mscale(l1 - l2, Q))
        rp = [one]
        rm = [one]
        ep = [one]
        em = [one]
        for _ in range(2 * M + 2):
            rp.append(rp[-1] * rr)
            rm.append(rm[-1] * ri)
            ep.append(ep[-1] * E)
            em.append(em[-1] * Ei)
        out = {}
        e1 = [[one, one * 0, one * 0]]
        for m in range(2, M + 1):
            Sm = None
            for j in range(m):
                e = m - 1 - 2 * j
                term = rp[e] if e >= 0 else rm[-e]
                Sm = term if Sm is None else Sm + term
            Bm = madd(madd(mscale(em[2 * m], P3), mscale(rp[m] * ep[m], Q)), mscale(ep[m - 1] * Sm, BQ))
            Bmi = madd(madd(mscale(ep[2 * m], P3), mscale(rm[m] * em[m], Q)), mscale(em[m - 1] * Sm, BiQ))
            out[('B', m)] = mmul(e1, Bmi)[0]          # row of B^m: e1 B^-m
            out[('B', -m)] = mmul(e1, Bm)[0]
        out[('tail', 1, 0)] = BiQ[0]
        out[('tail', 1, 1)] = mscale(Ei, [Q[0]])[0]
        out[('tail', 1, 2)] = P3[0]
        out[('tail', -1, 0)] = B2Q[0]
        out[('tail', -1, 1)] = mscale(E, [Q[0]])[0]
        out[('tail', -1, 2)] = P3[0]
        # chain vectors: v(xi) = V0 + xi V1 + xi^2 V2,  V0 = (1, -1, sbar/(ac)), V1 = (0, 2, -1), V2 = (-c, 0, 0)
        z = one * 0
        out[('V', 0)] = [one, -one, st / (self.a * c)]
        out[('V', 1)] = [z, 2 * one, -one]
        out[('V', 2)] = [-(c * one), z, z]
        out['s'] = s
        out['st'] = st
        return out, md

    # ------------------------------------------------------------ jets and remainders on a box
    def setup(self, r0, d, M=9, Ng=8, Nt=24, rho_factor=3):
        ctx.prec = PREC
        ctx.cap = ORD
        r0, d = Fr(r0), Fr(d)
        self.r0, self.d = r0, d
        rho = Fr(rho_factor) * d
        iu = acb(0, 1)
        # ---- centre and jets
        pf = self.phi_float(float(r0), float(self.gc))
        if pf is None:
            raise ArithmeticError('no zero of F in the branch interval (float)')
        phi0 = self.phi_ball(A(r0), A(self.gc), pf[0])
        zs = acb_series([acb(0)])
        tser = acb_series([acb(A(r0)), acb(1)])
        rr = GP.const(tser, zs)
        gser = GP([acb_series([acb(A(self.gc))]), acb_series([acb(1)])] + [zs] * (DG - 1))      # gamma = gc + g
        c = 4 - gser
        Rr = rr + 1 / rr
        one = GP.const(acb_series([acb(1)]), zs)
        ph = GP.const(acb_series([acb(phi0)]), zs)
        # Newton in the jet ring (graded by total degree in (g, t)): each step doubles the order of agreement
        for _ in range(6):
            E = ph.expi(1)
            Ei = ph.expi(-1)
            ph = ph - self._F(E, Ei, Rr, c) / self._dF(E, Ei, Rr, c)
        require(2 ** 6 > DG + ORD)
        self.phi_jet = ph
        E = ph.expi(1)
        Ei = ph.expi(-1)
        vec, md = self.vectors(rr, E, Ei, c, one, M)
        self.jets = vec
        # ---- holomorphy on the polydisc |g| <= rhog, |z - r0| <= rho: one ball X for phi
        rhg = A(self.rhog)
        rht = A(rho)

        def cover(centre, radius, grid):
            h = radius / grid
            return [acb(arb(centre + (-radius + (2 * i + 1) * h).mid(), h + (-radius + (2 * i + 1) * h).rad()),
                        arb((-radius + (2 * j + 1) * h).mid(), h + (-radius + (2 * j + 1) * h).rad()))
                    for i in range(grid) for j in range(grid)]
        Gs = cover(A(self.gc), rhg, 4)
        Zs = cover(A(r0), rht, 4)
        mm = acb(phi0.mid())
        data = []
        est = arb(0)
        for Gb in Gs:
            for Zb in Zs:
                R = self.Rball(Zb)
                cb = 4 - Gb
                fm = self.Fc(mm, R, cb)
                d0 = self.dFnum(mm, R, cb)
                if d0.contains(0):
                    raise ArithmeticError('polydisc: derivative')
                data.append((R, cb, fm, d0))
                est = est.max(up(fm.abs_upper() / d0.abs_lower()))
        rad = up(est * A(Fr(5, 4)) + arb(2) ** (-60))
        X = None
        for _ in range(10):
            Xc = acb(arb(mm.real, rad), arb(mm.imag, rad))
            ok = True
            for R, cb, fm, d0 in data:
                dX = d0 + self.d2Fnum(Xc, R, cb) * (Xc - mm)
                if dX.contains(0) or not Xc.contains_interior(mm - fm / dX):
                    ok = False
                    break
            if ok:
                X = Xc
                break
            rad = rad * A(Fr(3, 2))
        if X is None:
            raise ArithmeticError('phi not isolated on the polydisc')
        if not X.contains(acb(phi0)):
            raise ArithmeticError('centre value outside the polydisc ball')
        self.X = X
        eX = (iu * X).exp()
        eXm = (-iu * X).exp()
        for Zb in cover(A(r0), rht, 8):
            if Zb.contains(0) or (eXm * eXm - Zb * eX).contains(0) or (eXm * eXm - eX / Zb).contains(0):
                raise ArithmeticError('projector denominator on the polydisc')
        for Gb in cover(A(self.gc), rhg, 4):
            if (4 - Gb).contains(0):
                raise ArithmeticError('c = 0 on the polydisc')
        # ---- suprema on the torus |g| = rhog, |z - r0| = rho
        hg = up(rhg * arb.pi() / Ng * A(Fr(101, 100)))
        ht = up(rht * arb.pi() / Nt * A(Fr(101, 100)))
        sup = {key: arb(0) for key in vec if isinstance(key, tuple)}
        phg = [[complex(ph.c[i][k]) for k in range(ORD)] for i in range(DG + 1)]
        for ig in range(Ng):
            ang = 2 * arb.pi() * ig / Ng
            gcen = A(self.gc) + rhg * acb(ang.cos(), ang.sin())
            Gb = acb(arb(gcen.real.mid(), hg + gcen.real.rad()), arb(gcen.imag.mid(), hg + gcen.imag.rad()))
            gz = complex(float(gcen.real.mid()) - float(self.gc), float(gcen.imag.mid()))
            for it in range(Nt):
                ang2 = 2 * arb.pi() * it / Nt
                zcen = A(r0) + rht * acb(ang2.cos(), ang2.sin())
                Zb = acb(arb(zcen.real.mid(), ht + zcen.real.rad()), arb(zcen.imag.mid(), ht + zcen.imag.rad()))
                tz = complex(float(zcen.real.mid()) - float(r0), float(zcen.imag.mid()))
                guess = sum(phg[i][k] * gz ** i * tz ** k for i in range(DG + 1) for k in range(ORD))
                phz = self.phi_ball(Zb, Gb, acb(guess.real, guess.imag))
                if not X.contains(phz):
                    raise ArithmeticError('torus value of phi outside the ball')
                vz, _ = self.vectors(Zb, (iu * phz).exp(), (-iu * phz).exp(), 4 - Gb, acb(1), M)
                for key in sup:
                    sup[key] = sup[key].max(vnorm_upper(vz[key]))
        # ---- models: polynomial part (degree DG in g, degree 2 in t) and error
        dgA, dA = A(self.dg), A(d)
        qg = up(dgA / rhg)
        qt = up(dA / rht)
        tailfac = up((qg ** (DG + 1) + qt ** ORD) / ((1 - qg) * (1 - qt)))
        self.tailfac = tailfac
        self.eps = {}
        self.norm0 = {}
        self.sup = sup
        for key in sup:
            row = vec[key]
            e = sup[key] * tailfac
            for i in range(DG + 1):
                for k in range(3, ORD):
                    e = e + vnorm_upper([row[j].c[i][k] for j in range(3)]) * dgA ** i * dA ** k
            self.eps[key] = up(e)
            self.norm0[key] = vnorm_upper([row[j].c[0][0] for j in range(3)])
        return self

    def eval_poly(self, key, g, t):
        """float value of the kept polynomial part (degree DG in g, 2 in t) at the offsets (g, t)"""
        row = self.jets[key]
        return np.array([sum(complex(row[j].c[i][k]) * g ** i * t ** k for i in range(DG + 1) for k in range(3)) for j in range(3)])


# ---------------------------------------------------------------------------
# Uniform G-chain bulk enclosure against infinite tails
# ---------------------------------------------------------------------------

GK = 2                         # degree in g of the polynomial parts


def bern_matrix(deg, lo, hi):
    """M[i][k] = i-th Bernstein coefficient (degree deg, interval [lo, hi]) of the monomial x^k, exact rationals"""
    lo, hi = Fr(lo), Fr(hi)
    out = [[Fr(0)] * (deg + 1) for _ in range(deg + 1)]
    for k in range(deg + 1):
        # x^k = sum_j C(k,j) lo^(k-j) (hi-lo)^j u^j,   u^j has Bernstein coefficients C(i,j)/C(deg,j), i >= j
        for j in range(k + 1):
            cf = math.comb(k, j) * lo ** (k - j) * (hi - lo) ** j
            for i in range(j, deg + 1):
                out[i][k] += cf * Fr(math.comb(i, j), math.comb(deg, j))
    return out


class FamBulk(FamCore):
    def vectors(self, rr, E, Ei, c, one, M):
        out, md = FamCore.vectors(self, rr, E, Ei, c, one, M)
        # chain coefficient vectors times (CR)^j, j = 0..p-1 (constants of Cayley-Hamilton for the order p)
        for a_ in range(3):
            base = [mmul([out[('V', a_)]], md['powCR'][i]) for i in range(3)]
            for j in range(self.p):
                t = self.tp[j]
                out[('V', a_, j)] = mlin([(t[i], base[i]) for i in range(3)])[0]
        z = one * 0
        out[('s',)] = [out['s'], out['st'], z]
        return out, md

    def setup(self, r0, d, J=7, **kw):
        FamCore.setup(self, r0, d, **kw)
        self.J = J
        dgA, dA = A(self.dg), A(self.d)
        # polynomial parts of degree GK in g and 2 in t; the terms g^i t^k, GK < i <= DG, k <= 2, go to the error
        self.U = {}
        self.err = {}
        for key in self.sup:
            row = self.jets[key]
            e = self.eps[key]
            for i in range(GK + 1, DG + 1):
                for k in range(3):
                    e = e + vnorm_upper([row[j].c[i][k] for j in range(3)]) * dgA ** i * dA ** k
            self.err[key] = up(e)
            self.U[key] = [[acb_mat(1, 3, [row[j].c[i][k] for j in range(3)]) for k in range(3)] for i in range(GK + 1)]
        # Bernstein conversion in g (degree 2 GK on [-dg, dg]) and t (degree 4 on [-d, d])
        self.Bg = bern_matrix(2 * GK, -self.dg, self.dg)
        self.Bt = bern_matrix(4, -self.d, self.d)
        self.E = acb_mat(3, 3, [1, 0, 0, 0, 0, 0, 0, 0, 0])
        self.I3 = acb_mat(3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1])
        self.Z3 = acb_mat(3, 3, [0] * 9)
        # eps1: S_{J+1} at the left end of the piece
        rlo = self.r0 - self.d
        require(rlo >= 1)
        self.eps1 = 1 / sum(rlo ** (J - 2 * j) for j in range(J + 1))
        # H: polynomial part (degree GK in g, 2 in t) and remainder
        a = self.a
        sU = self.U[('s',)]
        self.Hc = {}
        for i in range(GK + 1):
            for k in range(3):
                s_ = sU[i][k][0, 0]
                st_ = sU[i][k][0, 1]
                # c = 4 - gc - g:  D = a c
                c_ik = (4 - A(self.gc)) if (i, k) == (0, 0) else (arb(-1) if (i, k) == (1, 0) else arb(0))
                D = a * c_ik
                cst = lambda v: v if (i, k) == (0, 0) else arb(0)
                self.Hc[(i, k)] = acb_mat(3, 3, [2 * D, -D, st_, -D, cst(2 * a), cst(-a), s_, cst(-a), cst(arb(2))])
        self.rhoH = self.err[('s',)]
        # caches that depend on the piece
        self._Hb = None
        self._tw = {}
        return self

    # ------------------------------------------------------------ Bernstein in (g, t)
    def bern_gt(self, C):
        """C[(I, K)] -> list over (ig, it) of Bernstein coefficient matrices (degree 2GK in g, 4 in t)"""
        ng = 2 * GK + 1
        out = {}
        for ig in range(ng):
            for it in range(5):
                acc = self.Z3
                for (I, K), Mx in C.items():
                    cf = self.Bg[ig][I] * self.Bt[it][K]
                    if cf != 0:
                        acc = acc + A(cf) * Mx
                out[(ig, it)] = acc
        return out

    def gram(self, u, v):
        """u, v: [i][k] 1x3 polynomial parts -> coefficients {(I, K): u^* v}"""
        C = {}
        for i in range(GK + 1):
            for k in range(3):
                us = u[i][k].conjugate().transpose()
                for i2 in range(GK + 1):
                    for k2 in range(3):
                        key = (i + i2, k + k2)
                        term = us * v[i2][k2]
                        C[key] = term if key not in C else C[key] + term
        return C

    def Hbern(self):
        if self._Hb is None:
            Hb = self.bern_gt(self.Hc)
            self._Hb = {key: Mx - self.rhoH * self.I3 for key, Mx in Hb.items()}
        return self._Hb

    def tailW(self, sg):
        """W[(ig, it)][(i, j, k)]: Bernstein matrices of a lower bound of w^* w - |zeta2|^2 E (k = identity)"""
        if sg in self._tw:
            return self._tw[sg]
        keys = [('tail', sg, 0), ('tail', sg, 1), ('tail', sg, 2)]
        nv, qv, pv = [self.U[k_] for k_ in keys]
        en, eq, ep_ = [self.err[k_] for k_ in keys]
        e1 = A(self.eps1)
        epsw = up(en + e1 * eq + e1 * A(Fr(3, 2)) * ep_)
        n0 = self.norm0[keys[0]]
        th = Fr(min(0.25, max(math.sqrt(float(epsw.upper()) / float(n0.upper())), 2.0 ** -30)))
        iu = acb(0, 1)
        ct = lambda Mx: Mx.conjugate().transpose()
        G = {nm: self.bern_gt(self.gram(u, v)) for nm, (u, v) in dict(nn=(nv, nv), qq=(qv, qv), pp=(pv, pv), nq=(nv, qv), np=(nv, pv), qp=(qv, pv)).items()}
        z1 = [arb(0), e1 / 2, e1]
        z1s = [arb(0), arb(0), e1 * e1]
        xs = [-e1, arb(0), e1]
        x2 = [e1 * e1, -e1 * e1, e1 * e1]
        err = up(A(1 / th - 1) * epsw * epsw)
        fac = A(1 - th)
        out = {}
        for b in G['nn']:
            Hnq = G['nq'][b] + ct(G['nq'][b])
            Hnp = G['np'][b] + ct(G['np'][b])
            Hqp = G['qp'][b] + ct(G['qp'][b])
            Inp = iu * G['np'][b] - iu * ct(G['np'][b])
            Iqp = iu * G['qp'][b] - iu * ct(G['qp'][b])
            d_ = {}
            for i in range(3):
                Ai = G['nn'][b] + z1[i] * Hnq + z1s[i] * G['qq'][b]
                for j in range(3):
                    Aij = Ai + xs[j] * Hnp + (z1[i] * xs[j]) * Hqp
                    for k in range(3):
                        xy2 = x2[j] + x2[k]
                        Wm = Aij + xs[k] * Inp + (z1[i] * xs[k]) * Iqp + xy2 * G['pp'][b]
                        d_[(i, j, k)] = fac * Wm - xy2 * self.E - err * self.I3
            out[b] = d_
        self._tw[sg] = out
        return out

    def chainA(self, j, xi1, xi2):
        """A[(ig, it)][ix]: Bernstein matrices (degree 4 in xi on [xi1, xi2]) of a lower bound of v_j^* v_j - h^2 E"""
        V = [self.U[('V', a_, j)] for a_ in range(3)]
        ev = up(self.err[('V', 0, j)] + self.err[('V', 1, j)] + self.err[('V', 2, j)])      # 0 <= xi <= 1
        n0 = self.norm0[('V', 0, j)]
        th = Fr(min(0.25, max(math.sqrt(float(ev.upper()) / float(n0.upper())), 2.0 ** -30)))
        require(0 <= xi1 < xi2 <= 1)
        Bx = bern_matrix(4, xi1, xi2)
        # v^* v = sum_{a, a'} xi^(a+a') V_a^* V_a'
        P = [None] * 5
        for a_ in range(3):
            for a2 in range(3):
                Gm = self.bern_gt(self.gram(V[a_], V[a2]))
                P[a_ + a2] = Gm if P[a_ + a2] is None else {b: P[a_ + a2][b] + Gm[b] for b in Gm}
        # h^2 = (1 - c xi + c xi^2)^2 with c = c0 - g, c0 = 4 - gc:  coefficients of xi^A as polynomials in g (exact)
        c0 = 4 - self.gc
        # h = 1 + c (xi^2 - xi);  h^2 = 1 + 2c (xi^2 - xi) + c^2 (xi^2 - xi)^2
        # (xi^2 - xi)^2 = xi^4 - 2 xi^3 + xi^2
        hc = {0: {0: Fr(1)}, 1: {0: -2 * c0, 1: Fr(2)}, 2: {0: 2 * c0 + c0 * c0, 1: -2 - 2 * c0, 2: Fr(1)},
              3: {0: -2 * c0 * c0, 1: 4 * c0, 2: Fr(-2)}, 4: {0: c0 * c0, 1: -2 * c0, 2: Fr(1)}}
        require(2 * GK >= 2)
        H2 = []                                            # per power of xi: Bernstein in g (constant in t)
        for A_ in range(5):
            H2.append([sum(self.Bg[ig][I] * cf for I, cf in hc[A_].items()) for ig in range(2 * GK + 1)])
        fac = A(1 - th)
        err = up(A(1 / th - 1) * ev * ev)
        out = {}
        for b in P[0]:
            ig = b[0]
            lst = []
            for ix in range(5):
                acc = self.Z3
                hval = Fr(0)
                for A_ in range(5):
                    cf = Bx[ix][A_]
                    if cf != 0:
                        acc = acc + A(cf) * P[A_][b]
                        hval += cf * H2[A_][ig]
                lst.append(fac * acc - A(hval) * self.E - err * self.I3)
            out[b] = lst
        return out

    @staticmethod
    def posdef(Mx):
        m1 = Mx[0, 0].real
        if not (m1 > 0):
            return False
        m2 = (Mx[0, 0] * Mx[1, 1] - Mx[0, 1] * Mx[1, 0]).real
        if not (m2 > 0):
            return False
        return bool(Mx.det().real > 0)

    def check_bulk_tail(self, j, sg, xi1, xi2, al0, mu0):
        """the kernel of the docstring is positive definite on the whole box"""
        if not (al0 > 0 and mu0 > 0):
            return False
        Ach = self.chainA(j, xi1, xi2)
        W = self.tailW(sg)
        Hb = self.Hbern()
        alA, muA = A(Fr(al0)), A(Fr(mu0))
        for b in Hb:
            hb = muA * Hb[b]
            for Ax in Ach[b]:
                base = Ax + hb
                for Wm in W[b].values():
                    if not self.posdef(base + alA * Wm):
                        return False
        return True

    # float copies for the search
    def export_bulk(self, j, sg, xi1, xi2):
        cv = lambda Mx: np.array([complex(e) for e in Mx.entries()], dtype=complex).reshape(3, 3)
        Ach = self.chainA(j, xi1, xi2)
        W = self.tailW(sg)
        Hb = self.Hbern()
        keys = sorted(Hb)
        return (np.array([[cv(Ax) for Ax in Ach[b]] for b in keys]), np.array([[cv(Wm) for Wm in W[b].values()] for b in keys]),
                np.array([cv(Hb[b]) for b in keys]))
