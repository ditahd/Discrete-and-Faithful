#!/usr/bin/env python3
"""Family certificate engine for one column (p, q) and all orders n >= N simultaneously.

Handles finite coset labels, infinite tails k B^(sg m) (m > J), uniform G-chain
bulk labels, Y-range, branch, Hermitian signature, and point conditions.
"""
import math
import sys
import time
from fractions import Fraction as Fr

from flint import acb, acb_mat, acb_series, arb, arb_mat, ctx
import numpy as np

from family_series import DG, FamBulk, FamCore, GK, GP, ORD, bern_matrix
from domains import require
from strip_engine import A, cos2, madd, mlin, mmul, mscale, power_coeffs, up, vnorm_upper


def fam_names(p, q, M, K0):
    L = []
    for j in range(p):
        L += [('S', j, 0), ('S', j, 1)]
        for k in range(1, K0 + 1):
            L += [('G', j, k), ('Ge', j, k)]
        for l in range(1, q - 2):
            L.append(('P', j, l))
    for m in range(2, M + 1):
        for sg in (1, -1):
            for ki in range(2 * p):
                L.append(('B', sg * m, ki))
    return L


def fam_reps(p, q, J, K0):
    out = [('S', 0, 0)] + [('G', 0, k) for k in range(1, K0 + 1)]
    out += [('P', 0, l) for l in range(1, q - 2) if 2 * l <= q - 2]
    for m in range(2, J + 1):
        out += [('B', m, 0), ('B', -m, 0)]
    return out


class FamEngine(FamBulk):
    def __init__(self, p, q, gam_c, dg, J=7, K0=2, M=None, rhog_factor=16, phibox=(Fr(187, 100), Fr(192, 100))):
        FamBulk.__init__(self, p, q, gam_c, dg, rhog_factor, phibox)
        self.J, self.K0 = J, K0
        self.M = M if M is not None else J + 2
        self.names = fam_names(p, q, self.M, K0)
        self.index = {nm: i for i, nm in enumerate(self.names)}
        self.N = len(self.names)
        self.reps = [self.index[nm] for nm in fam_reps(p, q, J, K0)]
        self.isB = [nm[0] == 'B' for nm in self.names]
        self.is_ord = [nm[0] != 'B' or abs(nm[1]) <= J for nm in self.names]

    def kinv(self, md, v):
        """v k^-1 for all k (ki < p: k = T^ki; ki >= p: k = T^(ki-p) R); v a 1x3 matrix over the ring"""
        p = self.p
        vR = mmul(v, md['R'])
        base = [[mmul(v, md['powCR'][j]) for j in range(3)], [mmul(vR, md['powCR'][j]) for j in range(3)]]
        out = []
        for ki in range(2 * p):
            refl = 1 if ki >= p else 0
            t = self.tp[ki - p * refl]
            out.append(mlin([(t[jj], base[refl][jj]) for jj in range(3)])[0])
        return out

    def vectors(self, rr, E, Ei, c, one, M):
        out, md = FamBulk.vectors(self, rr, E, Ei, c, one, self.M)
        p = self.p
        V0, V1, V2 = out[('V', 0)], out[('V', 1)], out[('V', 2)]

        def vxi(xi):
            return [V0[i] + xi * V1[i] + (xi * xi) * V2[i] for i in range(3)]

        def rot(v):                         # v (CR)^j for all j
            base = [mmul([v], md['powCR'][i]) for i in range(3)]
            return [mlin([(self.tp[j][i], base[i]) for i in range(3)])[0] for j in range(p)]
        rows = {}
        r0_ = rot(V0)
        r1_ = rot([V0[i] + V1[i] + V2[i] for i in range(3)])
        for j in range(p):
            rows[('S', j, 0)] = r0_[j]
            rows[('S', j, 1)] = r1_[j]
        z = one * 0
        zk = z
        self._zk = []
        for k in range(1, self.K0 + 2):
            zk = 1 / (c * (one - zk))                       # z_k
            self._zk.append(zk)
            if k > self.K0:
                break
            for xi, tag in ((zk, 'G'), (one - zk, 'Ge')):
                h = one - c * xi + c * xi * xi
                v = vxi(xi)
                v = [x / h for x in v]
                rr_ = rot(v)
                for j in range(p):
                    rows[(tag, j, k)] = rr_[j]
        # P chain
        e1 = [[one, z, z]]
        VP = [[mmul(mmul(e1, md['powCS'][i]), md['powCR'][j]) for j in range(3)] for i in range(3)]
        for j in range(p):
            for l in range(1, self.q - 2):
                g = self.pp[l + 1]
                t = self.tp[j]
                rows[('P', j, l)] = mlin([(g[ii] * t[jj], VP[ii][jj]) for ii in range(3) for jj in range(3)])[0]
        # B labels and tails for all k
        for m in range(2, self.M + 1):
            for sg in (1, -1):
                kk = self.kinv(md, [out[('B', sg * m)]])
                for ki in range(2 * p):
                    rows[('B', sg * m, ki)] = kk[ki]
        for sg in (1, -1):
            for a_ in range(3):
                kk = self.kinv(md, [out[('tail', sg, a_)]])
                for ki in range(2 * p):
                    out[('tail', sg, a_, ki)] = kk[ki]
        for nm, r in rows.items():
            out[('L',) + nm] = r
        # centre O = (4-a, 2c - s, ac - 2s) and Z_c = (a - 2 sbar/c, 2a - sbar, a(4-c)) as rows (for the point tests)
        a = self.a
        s, st = out['s'], out['st']
        out[('O',)] = [(4 - a) * one, 2 * c * one - s, a * c * one - 2 * s]
        out[('Zc',)] = [a * one - 2 * st / c, 2 * a * one - st, a * (4 - c) * one]
        return out, md

    def setup(self, r0, d, **kw):
        FamBulk.setup(self, r0, d, J=self.J, M=self.M, **kw)
        self._P = {}
        self._tw = {}
        self._Hb = None
        # holomorphy of the finite chain rows on the polydisc in gamma: the denominators c (1 - z_k) (of z_{k+1})
        # and h(z_k), h(1 - z_k) do not vanish for gamma in the closed disc |gamma - gc| <= rhog
        require(1 <= self.K0 <= 6)
        from cusp_engine import CuspChecker
        for Gb in CuspChecker._disc_cover(self.gc, A(self.rhog), 8):
            cb = 4 - Gb
            zk = acb(0)
            for k in range(1, self.K0 + 2):
                den = cb * (1 - zk)
                if den.contains(0):
                    raise ArithmeticError('chain coordinate: pole on the polydisc')
                zk = 1 / den
                for xi in (zk, 1 - zk):
                    if (1 - cb * xi + cb * xi * xi).contains(0):
                        raise ArithmeticError('chain row: h vanishes on the polydisc')
        self.keyof = [('L',) + nm for nm in self.names]
        # the first bulk coordinate z_{K0+1}(c) on the gamma-box (real): lower bound
        cball = 4 - arb(A(self.gc), A(self.dg))
        zk = arb(0)
        for k in range(1, self.K0 + 2):
            zk = 1 / (cball * (1 - zk))
        self.zbulk_low = zk
        self.theta = []
        for key in self.keyof:
            th = math.sqrt(float(self.err[key].upper()) / float(self.norm0[key].upper()))
            self.theta.append(Fr(min(0.25, max(th, 2.0 ** -30))))
        return self

    # ------------------------------------------------------------ kernels on the (gamma, r) box
    def Pmodel(self, i):
        if i not in self._P:
            u = self.U[self.keyof[i]]
            self._P[i] = self.bern_gt(self.gram(u, u))
        return self._P[i]

    def lower(self, i):
        """Bernstein matrices of a lower bound of F_w"""
        th = self.theta[i]
        e = self.err[self.keyof[i]]
        P = self.Pmodel(i)
        cst = self.E + up(A(1 / th - 1) * e * e) * self.I3
        return {b: A(1 - th) * P[b] - cst for b in P}

    def check_kernel(self, ix, iy, cert):
        al, mu, tg = cert
        if not (mu > 0) or any(cw < 0 for _, cw in tg) or any(not (0 <= iw < self.N) for iw, _ in tg):
            return False
        terms = [(iy, Fr(1)), (ix, Fr(al))] + [(iw, -Fr(cw)) for iw, cw in tg if cw != 0]
        Hb = self.Hbern()
        acc = {b: A(Fr(mu)) * Hb[b] for b in Hb}
        ecoef = Fr(0)
        err = arb(0)
        for iw, cf in terms:
            if cf == 0:
                continue
            th = self.theta[iw]
            e2 = self.err[self.keyof[iw]] ** 2
            if cf > 0:
                eff = cf * (1 - th)
                err = err + A(cf * (1 / th - 1)) * e2
            else:
                eff = cf * (1 + th)
                err = err + A(-cf * (1 + 1 / th)) * e2
            ecoef -= cf
            P = self.Pmodel(iw)
            effA = A(eff)
            for b in acc:
                acc[b] = acc[b] + effA * P[b]
        base = A(ecoef) * self.E - up(err) * self.I3
        return all(self.posdef(Mx + base) for Mx in acc.values())

    def tailW(self, sg, ki=None):
        key = (sg, ki)
        if key in self._tw:
            return self._tw[key]
        if ki is None:
            out = FamBulk.tailW(self, sg)
            self._tw[key] = out
            return out
        keys = [('tail', sg, a_, ki) for a_ in range(3)]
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
        self._tw[key] = out
        return out

    def check_tail1(self, sg, iz, cert):
        al, mu = cert
        if not (al > 0 and mu > 0 and 0 <= iz < self.N):
            return False
        W = self.tailW(sg, 0)
        Lz = self.lower(iz)
        Hb = self.Hbern()
        alA, muA = A(Fr(al)), A(Fr(mu))
        for b in Hb:
            base = Lz[b] + muA * Hb[b]
            for Wm in W[b].values():
                if not self.posdef(base + alA * Wm):
                    return False
        return True

    def check_tail2(self, sg, sg2, ki, cert):
        al, mu = cert
        if not (al > 0 and mu > 0 and 1 <= ki < 2 * self.p):
            return False
        W1 = self.tailW(sg, 0)
        W2 = self.tailW(sg2, ki)
        Hb = self.Hbern()
        alA, muA = A(Fr(al)), A(Fr(mu))
        for b in Hb:
            hb = muA * Hb[b]
            for Wb in W2[b].values():
                base = Wb + hb
                for Wa in W1[b].values():
                    if not self.posdef(base + alA * Wa):
                        return False
        return True

    def upper(self, i):
        """Bernstein matrices of an upper bound of F_w"""
        th = self.theta[i]
        e = self.err[self.keyof[i]]
        P = self.Pmodel(i)
        cst = -self.E + up(A(1 + 1 / th) * e * e) * self.I3
        return {b: A(1 + th) * P[b] + cst for b in P}

    def check_bulk_B(self, ix, j, xi1, xi2, al0, mu0, iw=None, c0=0):
        """v_j^* v_j - h^2 E + al0 F_x + mu0 H - c0 F_w > 0 on the box (x, w labels with rows): after division by
        h^2 a kernel for the pair (x, T^j G(xi)) for every chain coordinate xi in [xi1, xi2], with target w and
        the positive multipliers al0/h^2, mu0/h^2, c0/h^2"""
        if not (al0 > 0 and mu0 > 0 and c0 >= 0):
            return False
        Ach = self.chainA(j, xi1, xi2)
        Lx = self.lower(ix)
        Hb = self.Hbern()
        Uw = self.upper(iw) if (iw is not None and c0 > 0) else None
        alA, muA = A(Fr(al0)), A(Fr(mu0))
        for b in Hb:
            base = alA * Lx[b] + muA * Hb[b]
            if Uw is not None:
                base = base - A(Fr(c0)) * Uw[b]
            for Ax in Ach[b]:
                if not self.posdef(Ax + base):
                    return False
        return True

    # ------------------------------------------------------------ point tests
    def _tot(self, key):
        """(norm of the centre value, upper bound of the norm on the box)"""
        U = self.U[key]
        dgA, dA = A(self.dg), A(self.d)
        tot = self.err[key]
        for i in range(GK + 1):
            for k in range(3):
                tot = tot + vnorm_upper(U[i][k].entries()) * dgA ** i * dA ** k
        return self.norm0[key], up(tot)

    def check_point(self, i, which):
        """F_w(O) > 0 (which = 'O') or F_w(Z_c) > 0 (which = 'Zc') on the box"""
        key = self.keyof[i]
        pk = ('O',) if which == 'O' else ('Zc',)
        v0 = (self.U[key][0][0] * self.U[pk][0][0].transpose())[0, 0]
        n0, ntot = self._tot(key)
        o0, otot = self._tot(pk)
        low = v0.abs_lower() - (ntot * otot - n0 * o0)
        # first coordinate of the point: 4 - a for O;  a - 2 sbar/c for Z_c
        if which == 'O':
            bound = 4 - self.a
        else:
            U = self.U[pk]
            dgA, dA = A(self.dg), A(self.d)
            bound = self.err[pk]
            for ii in range(GK + 1):
                for k in range(3):
                    bound = bound + U[ii][k][0, 0].abs_upper() * dgA ** ii * dA ** k
        return bool(low > bound)

    # ------------------------------------------------------------ float export
    def export(self):
        cv = lambda Mx: np.array([complex(e) for e in Mx.entries()], dtype=complex)
        Uf = np.array([[[cv(self.U[key][i][k]) for k in range(3)] for i in range(GK + 1)] for key in self.keyof])   # (N, GK+1, 3, 3)
        Bg = np.array([[float(v) for v in row] for row in self.Bg])
        Bt = np.array([[float(v) for v in row] for row in self.Bt])
        fu = lambda x: float(x.upper()) * (1 + 1e-12)
        Hb = self.Hbern()
        keys = sorted(Hb)
        cm = lambda Mx: np.array([complex(e) for e in Mx.entries()], dtype=complex).reshape(3, 3)
        return dict(U=Uf, Bg=Bg, Bt=Bt, err=np.array([fu(self.err[key]) for key in self.keyof]),
                    theta=np.array([float(t) for t in self.theta]), Hb=np.array([cm(Hb[b]) for b in keys]), keys=keys)


# ---------------------------------------------------------------------------
# Range, branch, signature, and point-condition checks
# ---------------------------------------------------------------------------

class FamFull(FamEngine):
    def vectors(self, rr, E, Ei, c, one, M):
        out, md = FamEngine.vectors(self, rr, E, Ei, c, one, M)
        # scalar functions W_a^(j) = V_a (CR)^j . Z_c  (a = 0, 1, 2), as a row; used for the bulk at the point Z_c
        Zc = out[('Zc',)]
        for j in range(1, self.p):
            out[('WZ', j)] = [sum(out[('V', a_, j)][i] * Zc[i] for i in range(3)) for a_ in range(3)]
        return out, md

    def setup(self, r0, d, **kw):
        FamEngine.setup(self, r0, d, **kw)
        dgA, dA = A(self.dg), A(self.d)
        self.dgA, self.dA = dgA, dA
        row = self.jets[('s',)]
        # Y(g, t) = c + ab - 4 - (s + sbar),  c = 4 - gc - g: all jet coefficients, and the remainder
        self.ycoef = [[-(row[0].c[i][k] + row[1].c[i][k]).real for k in range(ORD)] for i in range(DG + 1)]
        self.ycoef[0][0] = self.ycoef[0][0] + self.a * self.b - A(self.gc)
        self.ycoef[1][0] = self.ycoef[1][0] - 1
        self.yrem = up(2 * self.sup[('s',)] * self.tailfac)
        self.ims_low = row[0].c[0][0].imag - self._var(lambda i, k: row[0].c[i][k].abs_upper()) - up(self.sup[('s',)] * self.tailfac)
        return self

    def _var(self, coef):
        """sum over (i, k) != (0, 0) of coef(i, k) dg^i d^k"""
        tot = arb(0)
        for i in range(DG + 1):
            for k in range(ORD):
                if (i, k) != (0, 0):
                    tot = tot + coef(i, k) * self.dgA ** i * self.dA ** k
        return tot

    def Y_low(self):
        return self.ycoef[0][0] - self._var(lambda i, k: self.ycoef[i][k].abs_upper()) - self.yrem

    def Y_edge(self, side, minus=None):
        """Bernstein coefficients in g (degree DG on [-dg, dg]) of Y(g, t = side * d) - minus(gamma), where minus is
        a list of rational coefficients of a polynomial in gamma (degree <= 2) or None; returns (min, max) bounds"""
        tt = self.dA * side
        pg = [sum((self.ycoef[i][k] * tt ** k for k in range(1, ORD)), self.ycoef[i][0]) for i in range(DG + 1)]
        if minus is not None:
            # polynomial in gamma = gc + g  ->  coefficients in g
            m0, m1, m2 = [A(v) for v in minus]
            gc = A(self.gc)
            pg[0] = pg[0] - (m0 + m1 * gc + m2 * gc * gc)
            pg[1] = pg[1] - (m1 + 2 * m2 * gc)
            pg[2] = pg[2] - m2
        Bm = bern_matrix(DG, -self.dg, self.dg)
        bc = [sum((A(Bm[i][k]) * pg[k] for k in range(1, DG + 1)), A(Bm[i][0]) * pg[0]) for i in range(DG + 1)]
        lo = bc[0]
        hi = bc[0]
        for v in bc[1:]:
            lo = lo.min(v)
            hi = hi.max(v)
        return lo - self.yrem, hi + self.yrem

    def check_branch(self):
        """F(.; R, c) is strictly monotone on [phi_a, phi_b] and changes sign there, for all (r, gamma) of the box;
        the zero used at the centre lies inside"""
        pa, pb = self.phibox
        R = self.Rball(arb(A(self.r0), A(self.d)))
        c = 4 - arb(A(self.gc), A(self.dg))
        Fa = self.Fc(A(pa), R, c)
        Fb = self.Fc(A(pb), R, c)
        if not ((Fa > 0 and Fb < 0) or (Fa < 0 and Fb > 0)):
            return False
        NS = 16
        for i in range(NS):
            lo = pa + (pb - pa) * Fr(i, NS)
            hi = pa + (pb - pa) * Fr(i + 1, NS)
            if self.dFnum(arb(A((lo + hi) / 2), A((hi - lo) / 2)), R, c).contains(0):
                return False
        phi0 = self.phi_jet.c[0][0].real
        return bool(A(pa) < phi0 and phi0 < A(pb) and self.phi_jet.c[0][0].imag.contains(0))

    # ------------------------------------------------------------ products of two models
    def _dot_low(self, keyA, keyB):
        """lower bound on the box of |A . B| for two vector functions with models (bilinear product, no conjugation):
        the product of the polynomial parts is expanded; |centre coefficient| minus the other coefficients and
        the error terms"""
        UA, UB = self.U[keyA], self.U[keyB]
        C = {}
        totA = arb(0)
        totB = arb(0)
        for i in range(GK + 1):
            for k in range(3):
                totA = totA + vnorm_upper(UA[i][k].entries()) * self.dgA ** i * self.dA ** k
                totB = totB + vnorm_upper(UB[i][k].entries()) * self.dgA ** i * self.dA ** k
                for i2 in range(GK + 1):
                    for k2 in range(3):
                        key = (i + i2, k + k2)
                        term = (UA[i][k] * UB[i2][k2].transpose())[0, 0]
                        C[key] = term if key not in C else C[key] + term
        var = self.err[keyA] * totB + self.err[keyB] * totA + self.err[keyA] * self.err[keyB]
        for (I, K), cf in C.items():
            if (I, K) != (0, 0):
                var = var + cf.abs_upper() * self.dgA ** I * self.dA ** K
        return C[(0, 0)].abs_lower() - var

    def check_point(self, i, which):
        """F_w(O) > 0 (which = 'O') or F_w(Z_c) > 0 (which = 'Zc') on the box: |r_w . P| > |P_1|"""
        pk = ('O',) if which == 'O' else ('Zc',)
        low = self._dot_low(self.keyof[i], pk)
        bound = (4 - self.a) if which == 'O' else self._first_max(pk)
        return bool(low > bound)

    # ------------------------------------------------------------ tails at the points O, Z_c
    def _tail_low(self, sg, ki, pk):
        keys = [('tail', sg, a_, ki) for a_ in range(3)]
        (q0, qtot), (p0, ptot) = [self._tot(k_) for k_ in keys[1:]]
        o0, otot = self._tot(pk)
        e1 = A(self.eps1)
        return self._dot_low(keys[0], pk) - e1 * (qtot + A(Fr(3, 2)) * ptot) * otot

    def _first_max(self, pk):
        U = self.U[pk]
        bound = self.err[pk]
        for ii in range(GK + 1):
            for k in range(3):
                bound = bound + U[ii][k][0, 0].abs_upper() * self.dgA ** ii * self.dA ** k
        return up(bound)

    def check_tail_point(self, sg, ki, which):
        pk = ('O',) if which == 'O' else ('Zc',)
        low = self._tail_low(sg, ki, pk)
        bound = (4 - self.a) if which == 'O' else self._first_max(pk)
        return bool(low > 0) and bool(low / A(self.eps1) > bound)

    # ------------------------------------------------------------ chain bulk at Z_c
    def check_bulk_Zc(self, j, xi1, xi2):
        """|v_j(xi) . Z_c|^2 > h(xi)^2 |Z_c,1|^2 on the box and for xi in [xi1, xi2]  (1 <= j <= p - 1)"""
        key = ('WZ', j)
        z1 = self._first_max(('Zc',))
        U = self.U[key]                                      # [i][k] 1x3: (W_0, W_1, W_2) coefficients
        e = up(2 * self.err[key] / z1)
        # scalar polynomial parts of w/z1: per power of xi
        W = [[[U[i][k][0, a_] / z1 for k in range(3)] for i in range(GK + 1)] for a_ in range(3)]
        n0 = up(U[0][0][0, 0].abs_upper() / z1)
        th = Fr(min(0.25, max(math.sqrt(float(e.upper()) / max(float(n0.upper()), 1e-30)), 2.0 ** -30)))
        Bx = bern_matrix(4, xi1, xi2)
        ng = 2 * GK + 1
        # |u|^2 coefficients: xi^(a+a'), g^(i+i'), t^(k+k')
        C = {}
        for a_ in range(3):
            for a2 in range(3):
                for i in range(GK + 1):
                    for k in range(3):
                        for i2 in range(GK + 1):
                            for k2 in range(3):
                                kk = (a_ + a2, i + i2, k + k2)
                                term = W[a_][i][k].conjugate() * W[a2][i2][k2]
                                C[kk] = term if kk not in C else C[kk] + term
        c0 = 4 - self.gc
        hc = {0: {0: Fr(1)}, 1: {0: -2 * c0, 1: Fr(2)}, 2: {0: 2 * c0 + c0 * c0, 1: -2 - 2 * c0, 2: Fr(1)},
              3: {0: -2 * c0 * c0, 1: 4 * c0, 2: Fr(-2)}, 4: {0: c0 * c0, 1: -2 * c0, 2: Fr(1)}}
        fac = A(1 - th)
        err = up(A(1 / th - 1) * e * e)
        for ig in range(ng):
            for it in range(5):
                for ix in range(5):
                    val = arb(0)
                    hval = Fr(0)
                    for (A_, I, K), cf in C.items():
                        w = Bx[ix][A_] * self.Bg[ig][I] * self.Bt[it][K]
                        if w != 0:
                            val = val + A(w) * cf.real
                    for A_ in range(5):
                        hval += Bx[ix][A_] * sum(self.Bg[ig][I] * cf for I, cf in hc[A_].items())
                    if not (fac * val - A(hval) - err > 0):
                        return False
        return True


class TitsInf:
    """The (p, q, infinity) triangle group: identities certified here hold in W(p, q, n) for every n."""

    def __init__(self, p, q, prec=2048):
        from flint import arb_mat
        from strip_engine import Tits
        self._tits = Tits
        self.prec = prec
        old = ctx.prec
        ctx.prec = prec
        cp, cq, cn = (arb.pi() / p).cos(), (arb.pi() / q).cos(), arb(1)
        G = arb_mat(3, 3, [1, -cn, -cq, -cn, 1, -cp, -cq, -cp, 1])
        self.G = G
        I3 = arb_mat(3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1])

        def refl(i):
            Mx = [[arb(1) if r == cc else arb(0) for cc in range(3)] for r in range(3)]
            for cc in range(3):
                Mx[i][cc] = Mx[i][cc] - 2 * G[i, cc]
            return arb_mat(3, 3, [Mx[r][cc] for r in range(3) for cc in range(3)])
        self.gen = {'S': refl(0), 'R': refl(1), 'C': refl(2)}
        v = G.solve(arb_mat(3, 1, [1, 0, 0]))
        self.v = v
        self.N0 = (v.transpose() * G * v)[0, 0]
        if not (self.N0 < 0):
            raise ArithmeticError('triangle not hyperbolic')
        self.cosh_d0 = (1 + 1 / (-self.N0)).sqrt()
        self.I3 = I3
        ctx.prec = old

    def same(self, u, w):
        return self._tits.same(self, u, w)


class FamAbstract:
    """Exact abstract-group identity verifier in W(p, q, infinity) for infinite-order families."""

    def __init__(self, eng):
        self.eng = eng
        p, q = eng.p, eng.q
        T = self.T = TitsInf(p, q)
        old = ctx.prec
        ctx.prec = T.prec
        g = T.gen

        def powers(Mx, k):
            out = [T.I3]
            for _ in range(k):
                out.append(out[-1] * Mx)
            return out
        RC = g['R'] * g['C']
        pT = powers(RC, p)
        K0 = eng.K0
        pSR = powers(g['S'] * g['R'], K0 + 2)
        pRS = powers(g['R'] * g['S'], K0 + 2)
        pSC = powers(g['S'] * g['C'], q)
        pCS = powers(g['C'] * g['S'], q)
        pB = powers(g['S'] * RC, eng.M)
        pBi = powers(g['C'] * g['R'] * g['S'], eng.M)
        self.pts = []
        self.inv = {}
        for nm in eng.names:
            if nm[0] == 'S':
                Mx = pT[nm[1]] * (g['S'] if nm[2] == 0 else g['R'] * g['S'])
            elif nm[0] == 'G':
                Mx = pT[nm[1]] * pSR[nm[2] + 1]
            elif nm[0] == 'Ge':
                Mx = pT[nm[1]] * pRS[nm[2] + 1]
            elif nm[0] == 'P':
                Mx = pT[nm[1]] * pSC[nm[2] + 1]
            else:
                m, ki = nm[1], nm[2]
                k = pT[ki] if ki < p else pT[ki - p] * g['R']
                Mx = k * (pB[m] if m > 0 else pBi[-m])
            self.pts.append(Mx * T.v)
        for ix in eng.reps:
            nm = eng.names[ix]
            if nm[0] == 'S':
                self.inv[ix] = g['S']
            elif nm[0] == 'G':
                self.inv[ix] = pRS[nm[2] + 1]
            elif nm[0] == 'P':
                self.inv[ix] = pCS[nm[2] + 1]
            else:
                self.inv[ix] = pBi[nm[1]] if nm[1] > 0 else pB[-nm[1]]
        ctx.prec = old

    def exact(self, ix, iy, iv):
        old = ctx.prec
        ctx.prec = self.T.prec
        pt = self.inv[ix] * self.pts[iy]
        ctx.prec = old
        return self.T.same(pt, self.T.v if iv < 0 else self.pts[iv])
