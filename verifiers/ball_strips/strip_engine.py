#!/usr/bin/env python3
"""Rigorous kernel checker for the enlarged cell (Arb balls via python-flint).

Notation: a, b, c = 4cos^2(pi/p), 4cos^2(pi/q), 4cos^2(pi/n),
s sbar = abc, s + sbar = c + ab - 4 - Y, matrices S, R, C, H, E = diag(1,0,0), T = RC, K = <R,C>,
B = SRC, F_w = (w^-1)^* E w^-1 - E = r_w^* r_w - E with the row vector r_w = e_1^T w^-1.

Labels (cosets wK), listed by words:
   ('G', j, r)  : T^j (SR)^(r+1)      0 <= j < p, 0 <= r <= n-2
   ('P', j, l)  : T^j (SC)^(l+1)      0 <= j < p, 1 <= l <= q-3
   ('B', m, ki) : k B^m,  2 <= |m| <= M,  k = T^ki (ki < p)  or  T^(ki-p) R (ki >= p).

Kernel for a pair of labels (x, y):   F_y + al F_x + mu H - sum_w c_w F_w  >  0,   mu > 0, c_w >= 0,
with every target w a label such that x^-1 w K is again a label (or K).  Conjugation by x^-1 turns it into the
strict row certificate  F_{x^-1 y} + nu F_{x^-1} + mu H - sum_w c_w F_{x^-1 w} > 0  for the base x^-1.

Parameter.  Y = x^2 - xlo^2, x >= xlo.  On J = [x0 - d, x0 + d] every label row is expanded at x0,
    r_w(x0 + t) = u_w(t) + e_w(t),   u_w(t) = sum_{k <= DEG} r_{w,k} t^k,
    |e_w(t)| <= eps_w := sum_{DEG < k < ORD} |r_{w,k}| d^k + S_w (d/rho)^ORD / (1 - d/rho),
where S_w bounds |r_w| on the complex disc |z - x0| <= rho (Cauchy; r_w is holomorphic in x when sbar is
replaced by its continuation (L - i sqrt(4abc - L^2))/2).  For every 0 < th < 1,
    (1 - th) u^* u - (1/th - 1) eps^2   <=   r^* r   <=   (1 + th) u^* u + (1 + 1/th) eps^2
as Hermitian forms.  A kernel is therefore bounded below on J by a matrix polynomial Q(t) of degree 2 DEG;
Q > 0 on [-d, d] as soon as its Bernstein coefficient matrices are positive definite, which is tested by
leading principal minors.
"""
from flint import arb, acb, acb_mat, arb_mat, arb_series, acb_series, ctx, fmpq
from fractions import Fraction as Fr
from domains import require
import numpy as np
import math

PREC = 128
ORD = 20                      # Taylor order of the point expansions
DEG = 2                       # degree of the polynomial part u_w kept exactly
RHO_FACTOR = 3                # rho = RHO_FACTOR * d
NARC_MIN = 24                 # minimal number of squares covering the circle |z - x0| = rho
NEWTON_STEPS = 5              # steps of the series Newton iteration for the eigenvalues of B
if not __debug__:
    raise RuntimeError('the checks are assert statements: do not run with python -O')
require(2 ** NEWTON_STEPS >= ORD and ORD > DEG + 1)
HTARGET = Fr(1, 1024)         # target half side of these squares


def fq(x):
    x = Fr(x)
    return fmpq(x.numerator, x.denominator)


def A(x):
    """exact rational / float -> arb"""
    if isinstance(x, arb):
        return x
    if isinstance(x, (float, np.floating)):
        x = Fr(float(x))               # floats are dyadic rationals: exact
    if isinstance(x, Fr):
        return arb(fq(x))
    return arb(x)


def cos2(m):
    return 4 * (arb.pi() / m).cos() ** 2


def label_names(p, q, n, M):
    L = []
    for j in range(p):
        for r in range(n - 1):
            L.append(('G', j, r))
        for l in range(1, q - 2):
            L.append(('P', j, l))
    for m in range(2, M + 1):
        for sg in (1, -1):
            for ki in range(2 * p):
                L.append(('B', sg * m, ki))
    return L


def rep_names(p, q, n, M):
    """representatives of the labels modulo K on both sides"""
    out = [('G', 0, r) for r in range(n - 1) if 2 * r <= n - 2]
    out += [('P', 0, l) for l in range(1, q - 2) if 2 * l <= q - 2]
    for m in range(2, M + 1):
        out += [('B', m, 0), ('B', -m, 0)]
    return out


def power_coeffs(order, kmax):
    """X^k = al + be X + ga X^2 for every 3x3 matrix X with characteristic polynomial (t-1)(t^2-(m-2)t+1),
    m = 4cos^2(pi/order).  Three-term recursion from X^3 = (m-1)(X^2 - X) + 1; it loses at most two bits per
    step in ball arithmetic, so it is run with 2 kmax + 64 extra bits and the result is used at PREC."""
    old = ctx.prec
    ctx.prec = PREC + 2 * kmax + 64
    m = cos2(order)
    out = [(arb(1), arb(0), arb(0))]
    for _ in range(kmax):
        al, be, ga = out[-1]
        out.append((ga, al - (m - 1) * ga, be + (m - 1) * ga))
    ctx.prec = old
    return out


# ---------------------------------------------------------------- 3x3 matrices over any commutative ring
def mmul(X, Y):
    return [[X[i][0] * Y[0][j] + X[i][1] * Y[1][j] + X[i][2] * Y[2][j] for j in range(len(Y[0]))] for i in range(len(X))]


def madd(X, Y):
    return [[X[i][j] + Y[i][j] for j in range(len(X[0]))] for i in range(len(X))]


def mscale(cf, X):
    return [[cf * X[i][j] for j in range(len(X[0]))] for i in range(len(X))]


def mlin(terms):
    out = None
    for cf, X in terms:
        t = mscale(cf, X)
        out = t if out is None else madd(out, t)
    return out


def up(x):
    return arb(x.upper())


def vnorm_upper(entries):
    tot = arb(0)
    for e in entries:
        u = e.abs_upper()
        tot += u * u
    return up(tot.sqrt())


class Checker:
    def __init__(self, p, q, n, M, xlo):
        """The deformation parameter is  Y = x^2 - xlo^2  (x >= xlo > 0 rational).  With -xlo^2 close to the
        value of Y at which B is parabolic, the eigenvalues of B have moderate derivatives in x."""
        ctx.prec = PREC
        self.p, self.q, self.n, self.M = p, q, n, M
        self.xlo = Fr(xlo)
        self.Yb = -self.xlo * self.xlo
        self.a, self.b, self.c = cos2(p), cos2(q), cos2(n)
        self.P = self.a * self.b * self.c
        self.D = self.a * self.c
        self.L0 = self.c + self.a * self.b - 4
        self.names = label_names(p, q, n, M)
        self.index = {nm: i for i, nm in enumerate(self.names)}
        self.reps = [self.index[nm] for nm in rep_names(p, q, n, M)]
        self.N = len(self.names)
        self.tp = power_coeffs(p, p)               # powers of CR = T^-1 (and of RC)
        self.gp = power_coeffs(n, n)               # powers of RS (and of SR)
        self.pp = power_coeffs(q, q)               # powers of CS (and of SC)

    # ---------------------------------------------------------------- the model over a ring
    def _model(self, s, st, one):
        """matrices with entries in the ring of s (acb or acb_series); st = continuation of conj(s)"""
        a, c, D = self.a, self.c, self.D
        z = one * 0
        S = [[one, -one, st / D], [z, -one, z], [z, z, -one]]
        R = [[-one, z, z], [-c * one, one, -one], [z, z, -one]]
        C = [[-one, z, z], [z, -one, z], [s, -a * one, one]]
        H = [[2 * D * one, -D * one, st], [-D * one, 2 * a * one, -a * one], [s, -a * one, 2 * one]]
        O = [(4 - a) * one, 2 * c * one - s, a * c * one - 2 * s]
        I3 = [[one, z, z], [z, one, z], [z, z, one]]
        RS, CS, CR = mmul(R, S), mmul(C, S), mmul(C, R)
        SR, SC = mmul(S, R), mmul(S, C)
        SRC = mmul(S, mmul(R, C))
        k = 3 - a - self.b - c
        return dict(S=S, R=R, C=C, H=H, O=O, I3=I3, one=one,
                    powCR=[I3, CR, mmul(CR, CR)], powRS=[I3, RS, mmul(RS, RS)], powCS=[I3, CS, mmul(CS, CS)],
                    powSR=[I3, SR, mmul(SR, SR)], powSC=[I3, SC, mmul(SC, SC)], SRC=SRC, tau=s + k, taut=st + k)

    def _labels(self, md, lam, want_reps):
        """rows r_w for all labels (and matrices of the representatives x), over the ring of md"""
        p, M = self.p, self.M
        one = md['one']
        e1 = [[one, one * 0, one * 0]]
        VG = [[mmul(mmul(e1, md['powRS'][i]), md['powCR'][j]) for j in range(3)] for i in range(3)]
        VP = [[mmul(mmul(e1, md['powCS'][i]), md['powCR'][j]) for j in range(3)] for i in range(3)]
        B = md['SRC']
        I3 = md['I3']
        proj = []
        for i in range(3):
            j, k = [x for x in range(3) if x != i]
            num = mmul(madd(B, mscale(-lam[j], I3)), madd(B, mscale(-lam[k], I3)))
            den = (lam[i] - lam[j]) * (lam[i] - lam[k])
            proj.append(mscale(1 / den, num))
        eP = [mmul(e1, proj[i]) for i in range(3)]
        li = [1 / l for l in lam]
        rows = [None] * self.N
        XB = {}
        pw = [[one, one, one], lam[:]]
        pwi = [[one, one, one], li[:]]
        for m in range(2, M + 1):
            pw.append([pw[-1][i] * lam[i] for i in range(3)])
            pwi.append([pwi[-1][i] * li[i] for i in range(3)])
        for m in range(2, M + 1):
            for sg in (1, -1):
                cf = pwi[m] if sg > 0 else pw[m]                  # e1 (k B^{sg m})^-1 = e1 B^{-sg m} k^-1
                x = mlin([(cf[i], eP[i]) for i in range(3)])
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
                    m = nm[1]
                    cf = pw[m] if m > 0 else pwi[-m]
                    X[ix] = mlin([(cf[i], proj[i]) for i in range(3)])
        return rows, X

    # ---------------------------------------------------------------- eigenvalues of B
    @staticmethod
    def _chi(tau, taut, t):
        return ((t - tau) * t + taut) * t - 1

    @staticmethod
    def _dchi(tau, taut, t):
        return (3 * t - 2 * tau) * t + taut

    @classmethod
    def _root_point(cls, tau0, taut0, m):
        """enclosure of the unique root near m of chi(t) = t^3 - tau t^2 + taut t - 1 (interval Newton)"""
        r = arb(2) ** (-40)
        for _ in range(40):
            X = acb(arb(m.real, r), arb(m.imag, r))
            dX = cls._dchi(tau0, taut0, X)
            if not dX.contains(0):
                Nw = m - cls._chi(tau0, taut0, m) / dX
                if X.contains_interior(Nw):
                    # the root t* lies in Nw.  Refinement: for any exact point m2 of a ball Y containing t*,
                    # t* = m2 - chi(m2)/D with D in the convex enclosure chi'(Y); recentre at each step.
                    for _ in range(4):
                        m2 = acb(Nw.real.mid(), Nw.imag.mid())
                        d2 = cls._dchi(tau0, taut0, Nw)
                        if d2.contains(0):
                            break
                        N2 = m2 - cls._chi(tau0, taut0, m2) / d2
                        if not (N2.real.rad() < Nw.real.rad() and N2.imag.rad() < Nw.imag.rad()):
                            break
                        Nw = N2
                    return Nw
            r = r * 4
        raise ArithmeticError('eigenvalue of B not isolated (point)')

    @classmethod
    def _roots_ball(cls, tau_c, taut_c, tau1, taut1, tau, taut, Tb):
        """three disjoint enclosures of the eigenvalues of B(z) for all z in the square zc + Tb.
        tau_c, taut_c: tr B, tr B^-1 at the centre zc;  tau1, taut1: their z-derivatives on the square;
        tau, taut: their values on the square.  Interval Newton about the floating point roots at zc, with
        chi_z(m) = chi_zc(m) + (z - zc)(-tau' m^2 + taut' m) (mean value form in z)."""
        tm = complex(tau_c)
        tmt = complex(taut_c)
        out = []
        for zz in np.roots([1, -tm, tmt, -1]):
            m = acb(float(zz.real), float(zz.imag))
            fm = cls._chi(tau_c, taut_c, m) + Tb * (-tau1 * m + taut1) * m
            est = fm.abs_upper() / abs(complex(cls._dchi(tau_c, taut_c, m)))
            r = up(est * A(Fr(5, 4)) + arb(2) ** (-60))
            ok = None
            for _ in range(12):
                X = acb(arb(m.real, r), arb(m.imag, r))
                dX = cls._dchi(tau, taut, m) + (6 * X - 2 * tau) * (X - m)      # centred form of chi'(X)
                if not dX.contains(0):
                    Nw = m - fm / dX
                    if X.contains_interior(Nw):
                        ok = Nw
                        break
                r = r * A(Fr(3, 2))
            if ok is None:
                raise ArithmeticError('eigenvalue of B not isolated on a ball')
            out.append(ok)
        for i in range(3):
            for j in range(i):
                if out[i].overlaps(out[j]):
                    raise ArithmeticError('eigenvalues of B not separated on a ball')
        return out

    # ---------------------------------------------------------------- Taylor models on J
    def setup(self, x0, delta):
        """J = [x0 - delta, x0 + delta] in the variable x (Y = x^2 - xlo^2), x0 and delta exact rationals"""
        ctx.prec = PREC
        ctx.cap = ORD
        x0 = Fr(x0)
        delta = Fr(delta)
        self.x0, self.delta = x0, delta
        d = self.d = A(delta)
        rho = A(RHO_FACTOR) * d
        q_ = up(d / rho)
        self.tail = up(q_ ** ORD / (1 - q_))                   # sum_{k >= ORD} (d/rho)^k
        dpow = [d ** k for k in range(ORD)]
        a, c, D = self.a, self.c, self.D
        # ---- point: power series in t = x - x0
        xs = arb_series([A(x0), 1])
        L = self.L0 - (xs * xs + A(self.Yb))
        disc = 4 * self.P - L * L
        if not (disc[0] > 0):
            raise ArithmeticError('discriminant not positive')
        root = disc.sqrt()
        iu = acb(0, 1)
        s = (acb_series(L) + iu * acb_series(root)) / 2
        st = (acb_series(L) - iu * acb_series(root)) / 2
        one = acb_series([acb(1)])
        md = self._model(s, st, one)
        tau, taut = md['tau'], md['taut']
        tm = complex(tau[0])
        tmt = complex(taut[0])
        approx = sorted(np.roots([1, -tm, tmt, -1]), key=lambda zz: -abs(zz))
        lam = []
        for zz in approx:
            l0 = self._root_point(tau[0], taut[0], acb(float(zz.real), float(zz.imag)))
            ls = acb_series([l0])
            # Newton in the power series ring.  If the ball series contains an exact series agreeing with the
            # true one modulo t^k, its Newton image contains one agreeing modulo t^(2k): NEWTON_STEPS steps
            # give agreement modulo t^(2^NEWTON_STEPS), and 2^NEWTON_STEPS >= ORD is asserted at import.
            for _ in range(NEWTON_STEPS):
                ls = ls - self._chi(tau, taut, ls) / self._dchi(tau, taut, ls)
            lam.append(ls)
        self.lam = lam
        rows, X = self._labels(md, lam, True)
        # ---- suprema on the circle |z - x0| = rho (covered by NARC squares) for the Cauchy tails
        sup_rows = [arb(0)] * self.N
        sup_s = arb(0)
        sup_st = arb(0)
        kk = 3 - a - self.b - c
        NARC = max(NARC_MIN, int(math.ceil(float(RHO_FACTOR * delta) * math.pi / float(HTARGET))))
        hh = up(rho * arb.pi() / NARC * A(Fr(101, 100)))
        for j in range(NARC):
            ang = 2 * arb.pi() * j / NARC
            zc = A(x0) + rho * acb(ang.cos(), ang.sin())
            Tb = acb(arb(0, hh + zc.real.rad()), arb(0, hh + zc.imag.rad()))
            zm = acb(zc.real.mid(), zc.imag.mid())
            Z = zm + Tb

            def spair(zv):
                Lz = self.L0 - (zv * zv + A(self.Yb))
                dz = 4 * self.P - Lz * Lz
                if not (dz.real > 0):
                    raise ArithmeticError('discriminant leaves the right half plane on the circle')
                rz = dz.sqrt()
                L1 = -2 * zv
                r1 = -Lz * L1 / rz  # derivatives in z
                return (Lz + iu * rz) / 2, (Lz - iu * rz) / 2, (L1 + iu * r1) / 2, (L1 - iu * r1) / 2
            sz, stz, s1z, st1z = spair(Z)
            sc, stc, _, _ = spair(zm)
            mz = self._model(sz, stz, acb(1))
            lamz = self._roots_ball(sc + kk, stc + kk, s1z, st1z, sz + kk, stz + kk, Tb)
            rowsz, _ = self._labels(mz, lamz, False)
            for i in range(self.N):
                v = vnorm_upper(rowsz[i])
                sup_rows[i] = sup_rows[i].max(v)
            sup_s = sup_s.max(up(sz.abs_upper()))
            sup_st = sup_st.max(up(stz.abs_upper()))
        # ---- label models
        self.rk = []
        self.eps = []
        self.theta = []
        self.nrm = []
        self.sup = []
        for i in range(self.N):
            cf = [[rows[i][j][k] for j in range(3)] for k in range(ORD)]
            nk = [vnorm_upper(v) for v in cf]
            sp = up(sup_rows[i])
            eps = sp * self.tail
            for k in range(DEG + 1, ORD):
                eps = eps + nk[k] * dpow[k]
            eps = up(eps)
            tot = eps
            for k in range(DEG + 1):
                tot = tot + nk[k] * dpow[k]
            self.rk.append([acb_mat(1, 3, cf[k]) for k in range(DEG + 1)])
            self.eps.append(eps)
            th = math.sqrt(float(eps.upper()) / float(nk[0].upper()))
            self.theta.append(Fr(min(0.25, max(th, 2.0 ** -30))))
            self.nrm.append((nk[0], up(tot)))
            self.sup.append(sp)
        # power basis in t -> Bernstein basis on [-d, d], degree 2 DEG (exact rationals)
        nB = 2 * DEG
        self.bern = [[sum(Fr(math.comb(i, j), math.comb(nB, j)) * math.comb(k, j) * 2 ** j * (-1) ** (k - j)
                          for j in range(min(i, k) + 1)) * delta ** k for k in range(nB + 1)] for i in range(nB + 1)]
        self.Xmat = {ix: acb_mat(3, 3, [X[ix][i][j][0] for i in range(3) for j in range(3)]) for ix in X}
        H = md['H']
        self.H0 = acb_mat(3, 3, [H[i][j][0] for i in range(3) for j in range(3)])
        self.H1 = acb_mat(3, 3, [H[i][j][1] for i in range(3) for j in range(3)])

        def srem(ser, zsup):
            tot = zsup * self.tail
            for k in range(2, ORD):
                tot = tot + ser[k].abs_upper() * dpow[k]
            return tot
        self.rhoH = up((srem(s, sup_s) ** 2 + srem(st, sup_st) ** 2).sqrt())
        # centre O(t) = (4-a, 2c - s, ac - 2s)
        O = md['O']
        self.O0 = acb_mat(3, 1, [O[j][0] for j in range(3)])
        o0 = vnorm_upper([O[j][0] for j in range(3)])
        var = up(arb(5).sqrt() * (srem(s, sup_s) + s[1].abs_upper() * d))      # |O(t) - O(0)| <= sqrt5 |s(t) - s(0)|
        self.Onrm = (o0, up(o0 + var))
        # common-mirror point Z_c(t) = (a - 2 st/c, 2a - st, a(4-c))
        st0 = st[0]
        self.Zc0 = acb_mat(3, 1, [a - 2 * st0 / c, 2 * a - st0, a * (4 - c)])
        dst = srem(st, sup_st) + st[1].abs_upper() * d                         # |st(t) - st(0)|
        z0 = vnorm_upper(self.Zc0.entries())
        self.Zcnrm = (z0, up(z0 + (4 / (c * c) + 1).sqrt() * dst))
        self.Zc1max = up((a - 2 * st0 / c).abs_upper() + 2 / c * dst)
        self._F = {}
        self.E = acb_mat(3, 3, [1, 0, 0, 0, 0, 0, 0, 0, 0])
        self.I3 = acb_mat(3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1])

    def Pmodel(self, i):
        """Bernstein coefficient matrices on [-d, d] of u_w(t)^* u_w(t)"""
        if i not in self._F:
            r = self.rk[i]
            rs = [v.conjugate().transpose() for v in r]
            U = []
            for k in range(2 * DEG + 1):
                acc = None
                for a_ in range(max(0, k - DEG), min(DEG, k) + 1):
                    term = rs[a_] * r[k - a_]
                    acc = term if acc is None else acc + term
                U.append(acc)
            self._F[i] = [sum((A(self.bern[b][k]) * U[k] for k in range(1, 2 * DEG + 1)), A(self.bern[b][0]) * U[0])
                          for b in range(2 * DEG + 1)]
        return self._F[i]

    @staticmethod
    def _posdef(Mx):
        m1 = Mx[0, 0].real
        if not (m1 > 0):
            return False
        m2 = (Mx[0, 0] * Mx[1, 1] - Mx[0, 1] * Mx[1, 0]).real
        if not (m2 > 0):
            return False
        return bool(Mx.det().real > 0)

    def check_kernel(self, ix, iy, cert):
        """F_y + al F_x + mu H - sum c_w F_w > 0 on J.  cert = (al, mu, [(iw, c_w), ...]), exact numbers."""
        al, mu, tg = cert
        if not (mu > 0) or any(cw < 0 for _, cw in tg) or any(not (0 <= iw < self.N) for iw, _ in tg):
            return False
        nB = 2 * DEG
        terms = [(iy, Fr(1)), (ix, Fr(al))] + [(iw, -Fr(cw)) for iw, cw in tg if cw != 0]
        Bm = [None] * (nB + 1)
        err = A(Fr(mu)) * self.rhoH
        ecoef = Fr(0)
        for iw, cf in terms:
            if cf == 0:
                continue
            th = self.theta[iw]
            e2 = self.eps[iw] * self.eps[iw]
            if cf > 0:
                eff = cf * (1 - th)
                err = err + A(cf * (1 / th - 1)) * e2
            else:
                eff = cf * (1 + th)
                err = err + A(-cf * (1 + 1 / th)) * e2
            ecoef -= cf
            Pw = self.Pmodel(iw)
            effA = A(eff)
            for b in range(nB + 1):
                Bm[b] = effA * Pw[b] if Bm[b] is None else Bm[b] + effA * Pw[b]
        muA = A(Fr(mu))
        base = A(ecoef) * self.E - up(err) * self.I3
        for b in range(nB + 1):
            Mx = Bm[b] + base + muA * (self.H0 + A(Fr(2 * b, nB) - 1) * self.d * self.H1)
            if not self._posdef(Mx):
                return False
        return True

    def check_interior(self, i):
        """F_w(O) > 0 on J, i.e. |r_w O| > 4 - a"""
        v0 = (self.rk[i][0] * self.O0)[0, 0]
        n0, ntot = self.nrm[i]
        o0, otot = self.Onrm
        low = v0.abs_lower() - (ntot * otot - n0 * o0)
        return bool(low > 4 - self.a)

    def check_Zc(self, i):
        """F_w(Z_c) > 0 on J, i.e. |r_w Z_c| > |first coordinate of Z_c|"""
        v0 = (self.rk[i][0] * self.Zc0)[0, 0]
        n0, ntot = self.nrm[i]
        z0, ztot = self.Zcnrm
        low = v0.abs_lower() - (ntot * ztot - n0 * z0)
        return bool(low > self.Zc1max)

    # ---------------------------------------------------------------- float export for the search
    def export(self):
        def cv(Mx):
            return np.array([complex(e) for e in Mx.entries()], dtype=complex).reshape(Mx.nrows(), Mx.ncols())
        fu = lambda x: float(x.upper()) * (1 + 1e-12)
        return dict(Rk=[np.array([cv(r[k])[0] for r in self.rk]) for k in range(DEG + 1)],
                    eps=np.array([fu(x) for x in self.eps]), theta=np.array([float(t) for t in self.theta]),
                    X={ix: cv(self.Xmat[ix]) for ix in self.Xmat}, H0=cv(self.H0), H1=cv(self.H1),
                    rhoH=fu(self.rhoH), delta=float(self.delta),
                    bern=np.array([[float(v) for v in row] for row in self.bern]))


# ====================================================================================================
# Abstract coset identities in W(p,q,n) via the faithful discrete Fuchsian (Tits) representation
# ====================================================================================================
class Tits:
    """W = <S,R,C | S^2, R^2, C^2, (RC)^p, (SC)^q, (SR)^n> acts faithfully on the hyperbolic plane as the
    (p,q,n) triangle reflection group, the closed triangle being a strict fundamental domain.  Let x_K be
    the vertex fixed by K = <R,C>, and d0 its distance to the mirror of S.  The open disc of radius d0 about
    x_K lies in the union of the 2p triangles around x_K, so it contains no other point of the orbit W x_K.
    Hence  u K = v K  <=>  d(u x_K, v x_K) < d0."""

    def __init__(self, p, q, n, prec=2048):
        self.prec = prec
        old = ctx.prec
        ctx.prec = prec
        cp, cq, cn = (arb.pi() / p).cos(), (arb.pi() / q).cos(), (arb.pi() / n).cos()
        G = arb_mat(3, 3, [1, -cn, -cq, -cn, 1, -cp, -cq, -cp, 1])        # basis order (S, R, C)
        self.G = G
        I3 = arb_mat(3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1])

        def refl(i):
            Mx = [[arb(1) if r == cc else arb(0) for cc in range(3)] for r in range(3)]
            for cc in range(3):
                Mx[i][cc] = Mx[i][cc] - 2 * G[i, cc]
            return arb_mat(3, 3, [Mx[r][cc] for r in range(3) for cc in range(3)])
        self.gen = {'S': refl(0), 'R': refl(1), 'C': refl(2)}
        v = G.solve(arb_mat(3, 1, [1, 0, 0]))                 # (G v)_S = 1, (G v)_R = (G v)_C = 0
        self.v = v
        self.N0 = (v.transpose() * G * v)[0, 0]
        if not (self.N0 < 0):
            raise ArithmeticError('triangle not hyperbolic')
        self.cosh_d0 = (1 + 1 / (-self.N0)).sqrt()
        self.I3 = I3
        ctx.prec = old

    def same(self, x, y):
        """True if certainly the same orbit point, False if certainly different, None if undecided"""
        old = ctx.prec
        ctx.prec = self.prec
        ch = (x.transpose() * self.G * y)[0, 0] / self.N0
        ctx.prec = old
        if ch < self.cosh_d0:
            return True
        if ch > 1:
            return False
        return None


class Abstract:
    """orbit points y x_K of all labels and Tits matrices of x^-1 for the representatives x"""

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
        pT = powers(RC, p)
        pSR = powers(gen['S'] * gen['R'], ck.n)
        pSC = powers(gen['S'] * gen['C'], ck.q)
        pRS = powers(gen['R'] * gen['S'], ck.n)
        pCS = powers(gen['C'] * gen['S'], ck.q)
        pB = powers(gen['S'] * RC, ck.M)
        pBi = powers(gen['C'] * gen['R'] * gen['S'], ck.M)
        self.inv = {}
        self.pts = []
        for i, nm in enumerate(ck.names):
            if nm[0] == 'G':
                Mx = pT[nm[1]] * pSR[nm[2] + 1]
            elif nm[0] == 'P':
                Mx = pT[nm[1]] * pSC[nm[2] + 1]
            else:
                m, ki = nm[1], nm[2]
                k = pT[ki] if ki < p else pT[ki - p] * gen['R']
                Mx = k * (pB[m] if m > 0 else pBi[-m])
            self.pts.append(Mx * T.v)
        for ix in ck.reps:
            nm = ck.names[ix]
            if nm[0] == 'G':
                self.inv[ix] = pRS[nm[2] + 1]
            elif nm[0] == 'P':
                self.inv[ix] = pCS[nm[2] + 1]
            else:
                self.inv[ix] = pBi[nm[1]] if nm[1] > 0 else pB[-nm[1]]
        ctx.prec = old

    def exact(self, ix, iy, iv):
        """is  x^-1 y K = v K  (iv = -1: v = identity)?  True / False / None"""
        old = ctx.prec
        ctx.prec = self.T.prec
        pt = self.inv[ix] * self.pts[iy]
        ctx.prec = old
        return self.T.same(pt, self.T.v if iv < 0 else self.pts[iv])
