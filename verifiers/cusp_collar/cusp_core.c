/*
 * cusp_core.c — Strict IEEE-754 C11 Outward Binary64 Taylor-Model & Bernstein Verifier
 *               (Pillar 2: Unified Cusp-Collar Engine)
 *
 * Implements the exact outward IEEE-754 binary64 interval arithmetic of
 * engine/intervals.py, the multivariate Taylor-model kernels of
 * engine/taylor_model.py, and the bank restriction / nonlinear / pair /
 * multi-term / scalar / de Casteljau positivity predicates in strict C11.
 *
 * Compile (strict IEEE-754, NO fast-math, NO FMA contraction):
 *   clang -O3 -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -shared -fPIC \
 *         -o libcusp_core.dylib cusp_core.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif

/* =========================================================================
 * 1. Exact outward IEEE-754 binary64 interval arithmetic (mirrors intervals.py)
 * ========================================================================= */

typedef struct {
    double l;
    double h;
} Iv;

typedef struct {
    Iv r;
    Iv i;
} CIv;

/* Exact bit-for-bit inline IEEE-754 nextafter(x, -INFINITY) and nextafter(x, +INFINITY).
 * Avoids 15-cycle libm call overhead while matching libm nextafter on all 2^64 bit patterns. */
static inline double dn(double x) {
    if (__builtin_expect(!isfinite(x), 0)) return nextafter(x, -INFINITY);
    if (__builtin_expect(x == 0.0, 0)) return -4.9406564584124654e-324; /* -DBL_TRUE_MIN */
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    u += (u >> 63) ? 1ULL : (uint64_t)-1LL;
    double r;
    memcpy(&r, &u, sizeof(r));
    return r;
}

static inline double up(double x) {
    if (__builtin_expect(!isfinite(x), 0)) return nextafter(x, INFINITY);
    if (__builtin_expect(x == 0.0, 0)) return 4.9406564584124654e-324; /* +DBL_TRUE_MIN */
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    u += (u >> 63) ? (uint64_t)-1LL : 1ULL;
    double r;
    memcpy(&r, &u, sizeof(r));
    return r;
}

/* C self-test proving inline dn/up match libm nextafter bit-for-bit across all edge cases */
int test_up_dn_exact(void) {
    const double vals[] = {
        0.0, -0.0, 4.9406564584124654e-324, -4.9406564584124654e-324,
        2.2250738585072014e-308, -2.2250738585072014e-308,
        1e-100, -1e-100, 0.5, -0.5, 1.0, -1.0, 3.141592653589793, -3.141592653589793,
        1e100, -1e100, 1.7976931348623157e+308, -1.7976931348623157e+308,
        INFINITY, -INFINITY, NAN
    };
    int n = (int)(sizeof(vals) / sizeof(vals[0]));
    for (int i = 0; i < n; i++) {
        double x = vals[i];
        double d1 = dn(x), d2 = nextafter(x, -INFINITY);
        double u1 = up(x), u2 = nextafter(x,  INFINITY);
        if (isnan(x)) {
            if (!isnan(d1) || !isnan(u1)) return 0;
        } else {
            uint64_t bd1, bd2, bu1, bu2;
            memcpy(&bd1, &d1, 8); memcpy(&bd2, &d2, 8);
            memcpy(&bu1, &u1, 8); memcpy(&bu2, &u2, 8);
            if (bd1 != bd2 || bu1 != bu2) return 0;
        }
    }
    return 1;
}

static inline double dmin2(double a, double b) {
    if (__builtin_expect(isnan(a) || isnan(b), 0)) return NAN;
    return a < b ? a : b;
}
static inline double dmax2(double a, double b) {
    if (__builtin_expect(isnan(a) || isnan(b), 0)) return NAN;
    return a > b ? a : b;
}
static inline double dmin4(double a, double b, double c, double d) {
    return dmin2(dmin2(a, b), dmin2(c, d));
}
static inline double dmax4(double a, double b, double c, double d) {
    return dmax2(dmax2(a, b), dmax2(c, d));
}

static inline Iv iv_pt(double x) { Iv z = {x, x}; return z; }
static inline Iv iv_neg(Iv a) { Iv z = {-a.h, -a.l}; return z; }

static inline Iv iv_add(Iv a, Iv b) {
    Iv z = {dn(a.l + b.l), up(a.h + b.h)};
    return z;
}

static inline Iv iv_sub(Iv a, Iv b) {
    Iv z = {dn(a.l - b.h), up(a.h - b.l)};
    return z;
}

static inline Iv iv_mul(Iv a, Iv b) {
    double p0 = a.l * b.l;
    double p1 = a.l * b.h;
    double p2 = a.h * b.l;
    double p3 = a.h * b.h;
    Iv z = {dn(dmin4(p0, p1, p2, p3)), up(dmax4(p0, p1, p2, p3))};
    return z;
}

/* Exact interval scaling by a point double s (matches intervals.py I(s)*A) */
static inline Iv iv_scale(Iv a, double s) {
    double p0 = a.l * s;
    double p1 = a.h * s;
    Iv z = {dn(dmin2(p0, p1)), up(dmax2(p0, p1))};
    return z;
}

/* Exact interval scaling by positive point double s >= 0 (matches I(s)*A) */
static inline Iv iv_scale_nonneg(Iv a, double s) {
    Iv z = {dn(a.l * s), up(a.h * s)};
    return z;
}

static inline Iv iv_square(Iv a) {
    if (__builtin_expect(isnan(a.l) || isnan(a.h), 0)) { Iv z = {NAN, NAN}; return z; }
    double p0 = a.l * a.l;
    double p1 = a.h * a.h;
    double lo = (a.l <= 0.0 && a.h >= 0.0) ? 0.0 : dmin2(p0, p1);
    double dlo = dn(lo);
    Iv z = {dlo > 0.0 ? dlo : 0.0, up(dmax2(p0, p1))};
    return z;
}

static inline double iv_absmax(Iv a) {
    if (__builtin_expect(isnan(a.l) || isnan(a.h), 0)) return NAN;
    double al = fabs(a.l), ah = fabs(a.h);
    return al > ah ? al : ah;
}

static inline CIv civ_add(CIv a, CIv b) {
    CIv z = {iv_add(a.r, b.r), iv_add(a.i, b.i)};
    return z;
}

static inline CIv civ_mul(CIv a, CIv b) {
    Iv rr = iv_sub(iv_mul(a.r, b.r), iv_mul(a.i, b.i));
    Iv ii = iv_add(iv_mul(a.r, b.i), iv_mul(a.i, b.r));
    CIv z = {rr, ii};
    return z;
}

static inline CIv civ_scale_pt(CIv a, double s) {
    CIv z = {iv_scale(a.r, s), iv_scale(a.i, s)};
    return z;
}

static inline CIv civ_scale_nonneg(CIv a, double s) {
    CIv z = {iv_scale_nonneg(a.r, s), iv_scale_nonneg(a.i, s)};
    return z;
}

static inline CIv civ_scale_iv(CIv a, Iv s) {
    CIv z = {iv_mul(a.r, s), iv_mul(a.i, s)};
    return z;
}

static inline CIv civ_bar(CIv a) {
    CIv z = {a.r, iv_neg(a.i)};
    return z;
}

static inline Iv civ_norm2(CIv a) {
    return iv_add(iv_square(a.r), iv_square(a.i));
}

/* =========================================================================
 * 2. 3x3 Hermitian matrix primitives (mirrors intervals.py + taylor_model.py)
 * ========================================================================= */

typedef struct {
    CIv m[9]; /* row-major 3x3 */
} Mat3;

typedef struct {
    double r[9];
    double i[9];
} CMat3Pt;

/* Exact Hermitian projection: (A + A*) / 2 using outward binary64 arithmetic.
 * Computes only the 6 upper-triangular entries and mirrors the 3 lower-triangular conjugates
 * (100% bit-for-bit identical to computing all 9 entries). */
static inline Mat3 mat3_hermitian(const Mat3 *A) {
    Mat3 out;
    const Iv half_iv = {dn(0.5), up(0.5)};
    /* Diagonal entries (r, r): a + bar(a) */
    for (int r = 0; r < 3; r++) {
        int d_idx = r * 3 + r;
        CIv a = A->m[d_idx];
        CIv s = civ_add(a, civ_bar(a));
        out.m[d_idx] = civ_scale_iv(s, half_iv);
    }
    /* Upper-triangular off-diagonal pairs: (0,1), (0,2), (1,2) */
    const int up_r[3] = {0, 0, 1};
    const int up_c[3] = {1, 2, 2};
    for (int p = 0; p < 3; p++) {
        int i1 = up_r[p] * 3 + up_c[p];
        int i2 = up_c[p] * 3 + up_r[p];
        CIv s = civ_add(A->m[i1], civ_bar(A->m[i2]));
        CIv h = civ_scale_iv(s, half_iv);
        out.m[i1] = h;
        out.m[i2] = civ_bar(h);
    }
    return out;
}

/* Exact outward multiply of CIv a by point complex (tr, ti) */
static inline CIv civ_mul_pt_c(CIv a, double tr, double ti) {
    Iv rr = iv_sub(iv_scale(a.r, tr), iv_scale(a.i, ti));
    Iv ii = iv_add(iv_scale(a.r, ti), iv_scale(a.i, tr));
    CIv z = {rr, ii};
    return z;
}

/* Exact congruence T* * A * T exploiting exact upper-triangular real-diagonal structure of T:
 *   T = [ t00(R), t01(C), t02(C) ]
 *       [   0,    t11(R), t12(C) ]
 *       [   0,      0,    t22(R) ]
 * Exact zero entries are never multiplied; every nonzero op uses full outward binary64 rounding. */
static inline Mat3 mat3_cong_pt(const Mat3 *A, const CMat3Pt *T) {
    double t00 = T->r[0], t11 = T->r[4], t22 = T->r[8];
    double t01r = T->r[1], t01i = T->i[1];
    double t02r = T->r[2], t02i = T->i[2];
    double t12r = T->r[5], t12i = T->i[5];

    /* B = A * T */
    Mat3 B;
    for (int r = 0; r < 3; r++) {
        const CIv *Ar = &A->m[r * 3];
        /* col 0: A[r,0] * t00 */
        B.m[r * 3 + 0] = civ_scale_nonneg(Ar[0], t00);
        /* col 1: A[r,0] * t01 + A[r,1] * t11 */
        B.m[r * 3 + 1] = civ_add(civ_mul_pt_c(Ar[0], t01r, t01i), civ_scale_nonneg(Ar[1], t11));
        /* col 2: A[r,0] * t02 + A[r,1] * t12 + A[r,2] * t22 */
        CIv c2 = civ_add(civ_mul_pt_c(Ar[0], t02r, t02i), civ_mul_pt_c(Ar[1], t12r, t12i));
        B.m[r * 3 + 2] = civ_add(c2, civ_scale_nonneg(Ar[2], t22));
    }

    /* Out = T* * B  (T* is lower-triangular with real positive diagonal t00, t11, t22) */
    Mat3 Out;
    for (int c = 0; c < 3; c++) {
        CIv b0 = B.m[0 + c], b1 = B.m[3 + c], b2 = B.m[6 + c];
        /* row 0: t00 * b0 */
        Out.m[0 + c] = civ_scale_nonneg(b0, t00);
        /* row 1: conj(t01) * b0 + t11 * b1 */
        Out.m[3 + c] = civ_add(civ_mul_pt_c(b0, t01r, -t01i), civ_scale_nonneg(b1, t11));
        /* row 2: conj(t02) * b0 + conj(t12) * b1 + t22 * b2 */
        CIv r2 = civ_add(civ_mul_pt_c(b0, t02r, -t02i), civ_mul_pt_c(b1, t12r, -t12i));
        Out.m[6 + c] = civ_add(r2, civ_scale_nonneg(b2, t22));
    }
    return Out;
}

/* Untrusted 3x3 Hermitian Cholesky preconditioner: T = inv(L)^H where mid = L * L^H.
   Returns 1 if positive definite and finite, 0 otherwise. */
static inline int proposed_transform_3x3(const Mat3 *center, CMat3Pt *T_out) {
    double mr[9], mi[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            CIv a = center->m[r * 3 + c];
            CIv b = center->m[c * 3 + r];
            double ar = 0.5 * a.r.l + 0.5 * a.r.h;
            double ai = 0.5 * a.i.l + 0.5 * a.i.h;
            double br = 0.5 * b.r.l + 0.5 * b.r.h;
            double bi = 0.5 * b.i.l + 0.5 * b.i.h;
            mr[r * 3 + c] = 0.5 * (ar + br);
            mi[r * 3 + c] = 0.5 * (ai - bi);
        }
    }
    /* Lower-triangular Cholesky L (L_ii real > 0): mid = L * L^H */
    if (!(mr[0] > 0.0) || !isfinite(mr[0])) return 0;
    double l00 = sqrt(mr[0]);
    double inv00 = 1.0 / l00;
    double l10r = mr[3] * inv00, l10i = mi[3] * inv00;
    double l20r = mr[6] * inv00, l20i = mi[6] * inv00;

    double d1 = mr[4] - (l10r * l10r + l10i * l10i);
    if (!(d1 > 0.0) || !isfinite(d1)) return 0;
    double l11 = sqrt(d1);
    double inv11 = 1.0 / l11;

    /* l21 = (m21 - l20 * conj(l10)) / l11 */
    double t21r = mr[7] - (l20r * l10r + l20i * l10i);
    double t21i = mi[7] - (l20i * l10r - l20r * l10i);
    double l21r = t21r * inv11, l21i = t21i * inv11;

    double d2 = mr[8] - (l20r * l20r + l20i * l20i) - (l21r * l21r + l21i * l21i);
    if (!(d2 > 0.0) || !isfinite(d2)) return 0;
    double l22 = sqrt(d2);
    double inv22 = 1.0 / l22;

    /* Invert lower-triangular L -> X = L^{-1} */
    double x00 = inv00;
    double x11 = inv11;
    double x22 = inv22;
    double x10r = -(l10r * x00) * inv11;
    double x10i = -(l10i * x00) * inv11;
    /* x21 = -(l21 * x11) / l22 */
    double x21r = -(l21r * x11) * inv22;
    double x21i = -(l21i * x11) * inv22;
    /* x20 = -(l20 * x00 + l21 * x10) / l22 */
    double p21_10r = l21r * x10r - l21i * x10i;
    double p21_10i = l21r * x10i + l21i * x10r;
    double x20r = -(l20r * x00 + p21_10r) * inv22;
    double x20i = -(l20i * x00 + p21_10i) * inv22;

    /* T = X^H (upper-triangular): T_{r,c} = conj(X_{c,r}) */
    memset(T_out, 0, sizeof(CMat3Pt));
    T_out->r[0] = x00;
    T_out->r[1] = x10r; T_out->i[1] = -x10i;
    T_out->r[2] = x20r; T_out->i[2] = -x20i;
    T_out->r[4] = x11;
    T_out->r[5] = x21r; T_out->i[5] = -x21i;
    T_out->r[8] = x22;

    for (int k = 0; k < 9; k++) {
        if (!isfinite(T_out->r[k]) || !isfinite(T_out->i[k])) return 0;
    }
    return 1;
}

/* Exact Sylvester 3x3 Hermitian positive-definiteness check (mirrors intervals.py:pd) */
static inline int mat3_pd(const Mat3 *A, Iv *det_out) {
    Iv d0 = A->m[0].r;
    Iv d1 = A->m[4].r;
    Iv d2 = A->m[8].r;
    CIv a01 = A->m[1];
    CIv a02 = A->m[2];
    CIv a12 = A->m[5];
    CIv a20 = A->m[6];

    Iv n01 = civ_norm2(a01);
    Iv n02 = civ_norm2(a02);
    Iv n12 = civ_norm2(a12);

    CIv t = civ_mul(civ_mul(a01, a12), a20);
    Iv de = iv_mul(iv_mul(d0, d1), d2);
    de = iv_add(de, iv_scale_nonneg(t.r, 2.0));
    de = iv_sub(de, iv_mul(d0, n12));
    de = iv_sub(de, iv_mul(d1, n02));
    de = iv_sub(de, iv_mul(d2, n01));
    *det_out = de;

    if (!(de.l > 0.0) || !isfinite(de.l) || !isfinite(de.h)) return 0;

    Iv m01 = iv_sub(iv_mul(d0, d1), n01);
    if (d0.l > 0.0 && isfinite(d0.l) && isfinite(d0.h) && m01.l > 0.0 && isfinite(m01.l) && isfinite(m01.h)) return 1;
    Iv m02 = iv_sub(iv_mul(d0, d2), n02);
    if (d0.l > 0.0 && isfinite(d0.l) && isfinite(d0.h) && m02.l > 0.0 && isfinite(m02.l) && isfinite(m02.h)) return 1;
    Iv m12 = iv_sub(iv_mul(d1, d2), n12);
    if (d1.l > 0.0 && isfinite(d1.l) && isfinite(d1.h) && m12.l > 0.0 && isfinite(m12.l) && isfinite(m12.h)) return 1;
    return 0;
}

/* Gershgorin diagonal budget of an interval matrix E */
static inline void mat3_budget_diag(const Mat3 *E, Iv diag_out[3]) {
    double mag_l[9], mag_h[9];
    for (int k = 0; k < 9; k++) {
        Iv ar = iv_pt(iv_absmax(E->m[k].r));
        Iv ai = iv_pt(iv_absmax(E->m[k].i));
        Iv s = iv_add(ar, ai);
        mag_l[k] = s.l;
        mag_h[k] = s.h;
    }
    for (int r = 0; r < 3; r++) {
        Iv row = {0.0, 0.0};
        for (int c = 0; c < 3; c++) {
            double ml = dmin2(mag_l[r * 3 + c], mag_l[c * 3 + r]);
            double mh = dmin2(mag_h[r * 3 + c], mag_h[c * 3 + r]);
            Iv m = {ml, mh};
            row = iv_add(row, m);
        }
        diag_out[r] = row;
    }
}

/* =========================================================================
 * 3. Strict C11 Taylor-model arithmetic kernels (bound into taylor_model.py)
 * ========================================================================= */

void tm_conv(
    const double *al, const double *ah,
    const double *bl, const double *bh,
    const int64_t *offset, const int64_t *ai, const int64_t *bi,
    int64_t K, int64_t B,
    double *out_lo, double *out_hi
) {
    memset(out_lo, 0, (size_t)(K * B) * sizeof(double));
    memset(out_hi, 0, (size_t)(K * B) * sizeof(double));
    for (int64_t k = 0; k < K; k++) {
        int64_t p0 = offset[k], p1 = offset[k + 1];
        double *lo_k = out_lo + k * B;
        double *hi_k = out_hi + k * B;
        for (int64_t p = p0; p < p1; p++) {
            int64_t i = ai[p], j = bi[p];
            const double *ali = al + i * B, *ahi = ah + i * B;
            const double *blj = bl + j * B, *bhj = bh + j * B;
            for (int64_t b = 0; b < B; b++) {
                double a0 = ali[b], a1 = ahi[b], b0 = blj[b], b1 = bhj[b];
                if ((a0 == 0.0 && a1 == 0.0) || (b0 == 0.0 && b1 == 0.0)) continue;
                double x0 = a0 * b0, x1 = a0 * b1, x2 = a1 * b0, x3 = a1 * b1;
                double ll = dn(dmin4(x0, x1, x2, x3));
                double hh = up(dmax4(x0, x1, x2, x3));
                lo_k[b] = dn(lo_k[b] + ll);
                hi_k[b] = up(hi_k[b] + hh);
            }
        }
    }
}

void tm_fconv(
    const double *a, const double *b,
    const int64_t *offset, const int64_t *ai, const int64_t *bi,
    int64_t K, int64_t B,
    double *out
) {
    memset(out, 0, (size_t)(K * B) * sizeof(double));
    for (int64_t k = 0; k < K; k++) {
        int64_t p0 = offset[k], p1 = offset[k + 1];
        double *ok = out + k * B;
        for (int64_t p = p0; p < p1; p++) {
            const double *ai_p = a + ai[p] * B;
            const double *bi_p = b + bi[p] * B;
            for (int64_t x = 0; x < B; x++) {
                ok[x] += ai_p[x] * bi_p[x];
            }
        }
    }
}

void tm_finverse(
    const double *a,
    const int64_t *offset, const int64_t *ai, const int64_t *bi,
    int64_t K, int64_t B,
    double *out
) {
    memset(out, 0, (size_t)(K * B) * sizeof(double));
    for (int64_t x = 0; x < B; x++) out[x] = 1.0 / a[x];
    for (int64_t k = 1; k < K; k++) {
        int64_t p0 = offset[k], p1 = offset[k + 1];
        double *ok = out + k * B;
        for (int64_t p = p0; p < p1; p++) {
            int64_t i = ai[p], j = bi[p];
            if (i == 0) continue;
            const double *ai_p = a + i * B;
            const double *oj_p = out + j * B;
            for (int64_t x = 0; x < B; x++) {
                ok[x] -= ai_p[x] * oj_p[x];
            }
        }
        for (int64_t x = 0; x < B; x++) ok[x] /= a[x];
    }
}

void tm_fsqrt(
    const double *a,
    const int64_t *offset, const int64_t *ai, const int64_t *bi,
    int64_t K, int64_t B,
    double *out
) {
    memset(out, 0, (size_t)(K * B) * sizeof(double));
    for (int64_t x = 0; x < B; x++) out[x] = sqrt(a[x]);
    for (int64_t k = 1; k < K; k++) {
        int64_t p0 = offset[k], p1 = offset[k + 1];
        double *ok = out + k * B;
        const double *ak = a + k * B;
        for (int64_t x = 0; x < B; x++) ok[x] = ak[x];
        for (int64_t p = p0; p < p1; p++) {
            int64_t i = ai[p], j = bi[p];
            if (i == 0 || j == 0) continue;
            const double *oi = out + i * B;
            const double *oj = out + j * B;
            for (int64_t x = 0; x < B; x++) {
                ok[x] -= oi[x] * oj[x];
            }
        }
        for (int64_t x = 0; x < B; x++) ok[x] /= (2.0 * out[x]);
    }
}

void tm_normdegrees(
    const double *lo, const double *hi,
    const int64_t *degrees,
    int64_t K, int64_t B, int64_t N,
    double *out
) {
    memset(out, 0, (size_t)((N + 1) * B) * sizeof(double));
    for (int64_t i = 0; i < K; i++) {
        int64_t deg = degrees[i];
        const double *li = lo + i * B;
        const double *hi_i = hi + i * B;
        double *od = out + deg * B;
        for (int64_t b = 0; b < B; b++) {
            double x = dmax2(fabs(li[b]), fabs(hi_i[b]));
            if (x != 0.0) od[b] = up(od[b] + x);
        }
    }
}

void tm_omitted(
    const double *an, const double *bn,
    int64_t B, int64_t N,
    double *out
) {
    memset(out, 0, (size_t)B * sizeof(double));
    for (int64_t d = 1; d <= N; d++) {
        const double *ad = an + d * B;
        for (int64_t e = N - d + 1; e <= N; e++) {
            const double *be = bn + e * B;
            for (int64_t b = 0; b < B; b++) {
                if (ad[b] != 0.0 && be[b] != 0.0) {
                    double x = ad[b] * be[b];
                    out[b] = up(out[b] + up(x));
                }
            }
        }
    }
}

/* =========================================================================
 * 4. Bank layout helpers, restriction, nonlinear, and certified pair checks
 *
 * Contiguous bank layout (source-major for cache locality!):
 *   P_src[s * K + k]  : Mat3 for source s, monomial k   (s in 0..S-1, k in 0..K-1)
 *   E_src[s]          : Mat3 remainder for source s
 *   L_src[s * (d+1) + a] : Mat3 for source s, linear slot a (0=const, 1..d=linear)
 *   N_src[s]          : Mat3 nonlinear+remainder bound for source s
 *   H_mon[k]          : Mat3 for H monomial k
 *   HE                : Mat3 remainder for H
 *   HL[d+1], HN       : linear and nonlinear+remainder for H
 * ========================================================================= */

/* Pack numpy (K, S, 3, 3) rl/rh/il/ih arrays into source-major Mat3[S * K] */
void pack_bank_P(
    const double *rl, const double *rh, const double *il, const double *ih,
    int64_t K, int64_t S,
    Mat3 *P_out
) {
    for (int64_t s = 0; s < S; s++) {
        for (int64_t k = 0; k < K; k++) {
            int64_t base = (k * S + s) * 9;
            Mat3 *dst = &P_out[s * K + k];
            for (int m = 0; m < 9; m++) {
                dst->m[m].r.l = rl[base + m];
                dst->m[m].r.h = rh[base + m];
                dst->m[m].i.l = il[base + m];
                dst->m[m].i.h = ih[base + m];
            }
        }
    }
}

/* Pack numpy (S, 3, 3) rl/rh/il/ih arrays into Mat3[S] */
void pack_bank_E(
    const double *rl, const double *rh, const double *il, const double *ih,
    int64_t S,
    Mat3 *E_out
) {
    for (int64_t s = 0; s < S; s++) {
        int64_t base = s * 9;
        Mat3 *dst = &E_out[s];
        for (int m = 0; m < 9; m++) {
            dst->m[m].r.l = rl[base + m];
            dst->m[m].r.h = rh[base + m];
            dst->m[m].i.l = il[base + m];
            dst->m[m].i.h = ih[base + m];
        }
    }
}

/* Compute exact nonlinear(P_s, E_s) for a single source (or preconditioned residual) */
static inline Mat3 compute_nonlinear_one(
    const Mat3 *P_s, const Mat3 *E_s,
    int64_t K, const uint8_t *deg_ge2, const uint8_t *is_even
) {
    Mat3 out = *E_s;
    for (int64_t k = 0; k < K; k++) {
        if (!deg_ge2[k]) continue;
        const Mat3 *A = &P_s[k];
        if (is_even[k]) {
            for (int m = 0; m < 9; m++) {
                double arl = A->m[m].r.l < 0.0 ? A->m[m].r.l : 0.0;
                double arh = A->m[m].r.h > 0.0 ? A->m[m].r.h : 0.0;
                double ail = A->m[m].i.l < 0.0 ? A->m[m].i.l : 0.0;
                double aih = A->m[m].i.h > 0.0 ? A->m[m].i.h : 0.0;
                out.m[m].r.l = dn(out.m[m].r.l + arl);
                out.m[m].r.h = up(out.m[m].r.h + arh);
                out.m[m].i.l = dn(out.m[m].i.l + ail);
                out.m[m].i.h = up(out.m[m].i.h + aih);
            }
        } else {
            for (int m = 0; m < 9; m++) {
                double rr = iv_absmax(A->m[m].r);
                double ii = iv_absmax(A->m[m].i);
                out.m[m].r.l = dn(out.m[m].r.l - rr);
                out.m[m].r.h = up(out.m[m].r.h + rr);
                out.m[m].i.l = dn(out.m[m].i.l - ii);
                out.m[m].i.h = up(out.m[m].i.h + ii);
            }
        }
    }
    return out;
}

/* Build L_src[S*(d+1)] and N_src[S] from P_src[S*K] and E_src[S] */
void bank_build_LN(
    const Mat3 *P_src, const Mat3 *E_src,
    int64_t S, int64_t K, int64_t d,
    const int64_t *lin_idx,   /* length d+1: [0, linear[0], ..., linear[d-1]] */
    const uint8_t *deg_ge2,   /* length K */
    const uint8_t *is_even,   /* length K */
    Mat3 *L_out,              /* S * (d+1) */
    Mat3 *N_out               /* S */
) {
    for (int64_t s = 0; s < S; s++) {
        const Mat3 *Ps = &P_src[s * K];
        Mat3 *Ls = &L_out[s * (d + 1)];
        for (int64_t a = 0; a <= d; a++) {
            Ls[a] = Ps[lin_idx[a]];
        }
        N_out[s] = compute_nonlinear_one(Ps, &E_src[s], K, deg_ge2, is_even);
    }
}

/* Exact bank restriction along (axis, side) using precomputed exact dyadic (src_k, dst_k, w_lo, w_hi) */
void bank_restrict_sparse(
    const Mat3 *P_in,
    int64_t S, int64_t K,
    int64_t n_terms,
    const int32_t *src_k,
    const int32_t *dst_k,
    const double *w_lo,
    const double *w_hi,
    Mat3 *P_out
) {
    memset(P_out, 0, (size_t)(S * K) * sizeof(Mat3));
    for (int64_t s = 0; s < S; s++) {
        const Mat3 *Pin_s = &P_in[s * K];
        Mat3 *Pout_s = &P_out[s * K];
        for (int64_t t = 0; t < n_terms; t++) {
            const Mat3 *src = &Pin_s[src_k[t]];
            Mat3 *dst = &Pout_s[dst_k[t]];
            Iv w = {w_lo[t], w_hi[t]};
            for (int m = 0; m < 9; m++) {
                CIv scaled = civ_scale_iv(src->m[m], w);
                dst->m[m].r.l = dn(dst->m[m].r.l + scaled.r.l);
                dst->m[m].r.h = up(dst->m[m].r.h + scaled.r.h);
                dst->m[m].i.l = dn(dst->m[m].i.l + scaled.i.l);
                dst->m[m].i.h = up(dst->m[m].i.h + scaled.i.h);
            }
        }
    }
}

/* Helper: check all 2^d corners of preconditioned L[0..d] + R */
static inline int check_corners_pd(
    const Mat3 *L, const Mat3 *R, int d, double *min_det_out
) {
    Mat3 base;
    for (int m = 0; m < 9; m++) {
        base.m[m] = civ_add(L[0].m[m], R->m[m]);
    }
    int n_corners = 1 << d;
    double worst = INFINITY;
    for (int mask = 0; mask < n_corners; mask++) {
        Mat3 A = base;
        for (int ax = 0; ax < d; ax++) {
            double sgn = (mask & (1 << ax)) ? 1.0 : -1.0;
            const Mat3 *Li = &L[1 + ax];
            for (int m = 0; m < 9; m++) {
                CIv term = civ_scale_pt(Li->m[m], sgn);
                A.m[m] = civ_add(A.m[m], term);
            }
        }
        Iv det;
        if (!mat3_pd(&A, &det)) return 0;
        if (det.l < worst) worst = det.l;
    }
    *min_det_out = worst;
    return 1;
}

/* Single-row fast_pair (method 0) */
static inline int eval_fast_pair(
    const Mat3 *La, const Mat3 *Lb, const Mat3 *HL,
    const Mat3 *Na, const Mat3 *Nb, const Mat3 *HN,
    double wa, double wb, double gm,
    int d, double *min_det_out
) {
    Mat3 L[5], N; /* d <= 4 */
    for (int a = 0; a <= d; a++) {
        for (int m = 0; m < 9; m++) {
            CIv t0 = civ_scale_nonneg(La[a].m[m], wa);
            CIv t1 = civ_scale_nonneg(Lb[a].m[m], wb);
            CIv t2 = civ_scale_nonneg(HL[a].m[m], gm);
            L[a].m[m] = civ_add(civ_add(t0, t1), t2);
        }
    }
    for (int m = 0; m < 9; m++) {
        CIv t0 = civ_scale_nonneg(Na->m[m], wa);
        CIv t1 = civ_scale_nonneg(Nb->m[m], wb);
        CIv t2 = civ_scale_nonneg(HN->m[m], gm);
        N.m[m] = civ_add(civ_add(t0, t1), t2);
    }
    CMat3Pt T;
    if (!proposed_transform_3x3(&L[0], &T)) return 0;
    Mat3 Lp[5], Rp;
    for (int a = 0; a <= d; a++) {
        Mat3 c = mat3_cong_pt(&L[a], &T);
        Lp[a] = mat3_hermitian(&c);
    }
    Mat3 cn = mat3_cong_pt(&N, &T);
    Rp = mat3_hermitian(&cn);
    return check_corners_pd(Lp, &Rp, d, min_det_out);
}

/* Single-row full_pair (methods 1 and 2) — streams nonlinear accumulation on the fly (no P_buf!) */
static inline int eval_full_pair(
    const Mat3 *Pa, const Mat3 *Pb, const Mat3 *H,
    const Mat3 *Ea, const Mat3 *Eb, const Mat3 *HE,
    double wa, double wb, double gm,
    int d, int64_t K,
    const int64_t *lin_idx, const uint8_t *deg_ge2, const uint8_t *is_even,
    double *min_det_out
) {
    /* 1. Compute residual constant term P0 to build preconditioner T */
    Mat3 P0;
    for (int m = 0; m < 9; m++) {
        CIv t0 = civ_scale_nonneg(Pa[0].m[m], wa);
        CIv t1 = civ_scale_nonneg(Pb[0].m[m], wb);
        CIv t2 = civ_scale_nonneg(H[0].m[m], gm);
        P0.m[m] = civ_add(civ_add(t0, t1), t2);
    }
    CMat3Pt T;
    if (!proposed_transform_3x3(&P0, &T)) return 0;

    /* 2. Precondition remainder E into Rp */
    Mat3 Er;
    for (int m = 0; m < 9; m++) {
        CIv t0 = civ_scale_nonneg(Ea->m[m], wa);
        CIv t1 = civ_scale_nonneg(Eb->m[m], wb);
        CIv t2 = civ_scale_nonneg(HE->m[m], gm);
        Er.m[m] = civ_add(civ_add(t0, t1), t2);
    }
    Mat3 ce = mat3_cong_pt(&Er, &T);
    Mat3 Rp = mat3_hermitian(&ce);

    /* 3. Precondition linear terms Lp[0..d] */
    Mat3 Lp[5];
    Mat3 c0 = mat3_cong_pt(&P0, &T);
    Lp[0] = mat3_hermitian(&c0);
    for (int a = 1; a <= d; a++) {
        int64_t k = lin_idx[a];
        Mat3 Pk;
        for (int m = 0; m < 9; m++) {
            CIv t0 = civ_scale_nonneg(Pa[k].m[m], wa);
            CIv t1 = civ_scale_nonneg(Pb[k].m[m], wb);
            CIv t2 = civ_scale_nonneg(H[k].m[m], gm);
            Pk.m[m] = civ_add(civ_add(t0, t1), t2);
        }
        Mat3 ck = mat3_cong_pt(&Pk, &T);
        Lp[a] = mat3_hermitian(&ck);
    }

    /* 4. Stream nonlinear monomials (deg >= 2) directly into Rp without intermediate array */
    for (int64_t k = 0; k < K; k++) {
        if (!deg_ge2[k]) continue;
        Mat3 Pk;
        for (int m = 0; m < 9; m++) {
            CIv t0 = civ_scale_nonneg(Pa[k].m[m], wa);
            CIv t1 = civ_scale_nonneg(Pb[k].m[m], wb);
            CIv t2 = civ_scale_nonneg(H[k].m[m], gm);
            Pk.m[m] = civ_add(civ_add(t0, t1), t2);
        }
        Mat3 ck = mat3_cong_pt(&Pk, &T);
        Mat3 Ah = mat3_hermitian(&ck);
        if (is_even[k]) {
            for (int m = 0; m < 9; m++) {
                double arl = Ah.m[m].r.l < 0.0 ? Ah.m[m].r.l : 0.0;
                double arh = Ah.m[m].r.h > 0.0 ? Ah.m[m].r.h : 0.0;
                double ail = Ah.m[m].i.l < 0.0 ? Ah.m[m].i.l : 0.0;
                double aih = Ah.m[m].i.h > 0.0 ? Ah.m[m].i.h : 0.0;
                Rp.m[m].r.l = dn(Rp.m[m].r.l + arl);
                Rp.m[m].r.h = up(Rp.m[m].r.h + arh);
                Rp.m[m].i.l = dn(Rp.m[m].i.l + ail);
                Rp.m[m].i.h = up(Rp.m[m].i.h + aih);
            }
        } else {
            for (int m = 0; m < 9; m++) {
                double rr = iv_absmax(Ah.m[m].r);
                double ii = iv_absmax(Ah.m[m].i);
                Rp.m[m].r.l = dn(Rp.m[m].r.l - rr);
                Rp.m[m].r.h = up(Rp.m[m].r.h + rr);
                Rp.m[m].i.l = dn(Rp.m[m].i.l - ii);
                Rp.m[m].i.h = up(Rp.m[m].i.h + ii);
            }
        }
    }
    return check_corners_pd(Lp, &Rp, d, min_det_out);
}

/* Single-row tensor_bernstein (methods 3 and 4) */
static int eval_tensor_bernstein(
    const Mat3 *Pa, const Mat3 *Pb, const Mat3 *H,
    const Mat3 *Ea, const Mat3 *Eb, const Mat3 *HE,
    double wa, double wb, double gm,
    int d, int N, int64_t K,
    const int32_t *exp_flat_idx, /* length K: flat index in (N+1)^d grid */
    const double *uw_lo,         /* (N+1)*(N+1) row-major: univariate_weights(N)[j][e].l */
    const double *uw_hi,         /* (N+1)*(N+1) row-major: univariate_weights(N)[j][e].h */
    double *min_det_out
) {
    /* 1. Assemble residual P0, E, Hermitian-project, compute preconditioner T */
    Mat3 P0_raw;
    for (int m = 0; m < 9; m++) {
        CIv t0 = civ_scale_nonneg(Pa[0].m[m], wa);
        CIv t1 = civ_scale_nonneg(Pb[0].m[m], wb);
        CIv t2 = civ_scale_nonneg(H[0].m[m], gm);
        P0_raw.m[m] = civ_add(civ_add(t0, t1), t2);
    }
    Mat3 P0_h = mat3_hermitian(&P0_raw);
    CMat3Pt T;
    if (!proposed_transform_3x3(&P0_h, &T)) return 0;

    int M = N + 1;
    int64_t grid_size = 1;
    for (int ax = 0; ax < d; ax++) grid_size *= M;

    Mat3 *grid = (Mat3 *)calloc((size_t)grid_size, sizeof(Mat3));
    Mat3 *tmp  = (Mat3 *)calloc((size_t)grid_size, sizeof(Mat3));
    if (!grid || !tmp) {
        free(grid);
        free(tmp);
        return 0;
    }

    for (int64_t k = 0; k < K; k++) {
        Mat3 Pk;
        for (int m = 0; m < 9; m++) {
            CIv t0 = civ_scale_nonneg(Pa[k].m[m], wa);
            CIv t1 = civ_scale_nonneg(Pb[k].m[m], wb);
            CIv t2 = civ_scale_nonneg(H[k].m[m], gm);
            Pk.m[m] = civ_add(civ_add(t0, t1), t2);
        }
        Mat3 ph = mat3_hermitian(&Pk);
        Mat3 c = mat3_cong_pt(&ph, &T);
        grid[exp_flat_idx[k]] = mat3_hermitian(&c);
    }

    Mat3 Er;
    for (int m = 0; m < 9; m++) {
        CIv t0 = civ_scale_nonneg(Ea->m[m], wa);
        CIv t1 = civ_scale_nonneg(Eb->m[m], wb);
        CIv t2 = civ_scale_nonneg(HE->m[m], gm);
        Er.m[m] = civ_add(civ_add(t0, t1), t2);
    }
    Mat3 eh = mat3_hermitian(&Er);
    Mat3 ce = mat3_cong_pt(&eh, &T);
    Mat3 Ep = mat3_hermitian(&ce);

    /* 2. Apply univariate_weights(N) along each axis */
    int64_t stride = grid_size;
    for (int ax = 0; ax < d; ax++) {
        stride /= M;
        int64_t block = (int64_t)M * stride;
        for (int64_t base_o = 0; base_o < grid_size; base_o += block) {
            for (int64_t off = 0; off < stride; off++) {
                int64_t b0 = base_o + off;
                for (int j = 0; j < M; j++) {
                    Mat3 acc;
                    memset(&acc, 0, sizeof(Mat3));
                    for (int e = 0; e < M; e++) {
                        Iv w = {uw_lo[j * M + e], uw_hi[j * M + e]};
                        const Mat3 *src = &grid[b0 + (int64_t)e * stride];
                        for (int m = 0; m < 9; m++) {
                            CIv prod = civ_scale_iv(src->m[m], w);
                            acc.m[m] = civ_add(acc.m[m], prod);
                        }
                    }
                    tmp[b0 + (int64_t)j * stride] = acc;
                }
            }
        }
        Mat3 *swap = grid;
        grid = tmp;
        tmp = swap;
    }

    /* 3. Subtract Gershgorin diagonal budget(Ep) and check pd on every control matrix */
    Iv bud[3];
    mat3_budget_diag(&Ep, bud);
    double worst = INFINITY;
    int ok = 1;
    for (int64_t idx = 0; idx < grid_size; idx++) {
        Mat3 A = grid[idx];
        A.m[0].r = iv_sub(A.m[0].r, bud[0]);
        A.m[4].r = iv_sub(A.m[4].r, bud[1]);
        A.m[8].r = iv_sub(A.m[8].r, bud[2]);
        Iv det;
        if (!mat3_pd(&A, &det)) {
            ok = 0;
            break;
        }
        if (det.l < worst) worst = det.l;
    }

    free(grid);
    free(tmp);
    if (ok) *min_det_out = worst;
    return ok;
}

/* =========================================================================
 * 5. Batch BASIC verifier + dyadic weight quantizer-verifier
 * ========================================================================= */

/* Verify a batch of n BASIC rows against the current cell bank.
   Returns number of failed rows (0 = ALL PASS) and writes minimum det.l into *min_out. */
int64_t verify_basic_batch(
    const Mat3 *P_src, const Mat3 *E_src,
    const Mat3 *L_src, const Mat3 *N_src,
    const Mat3 *H_mon, const Mat3 *HE,
    const Mat3 *HL, const Mat3 *HN,
    int64_t K, int d, int N,
    const int64_t *lin_idx,
    const uint8_t *deg_ge2,
    const uint8_t *is_even,
    const int32_t *exp_flat_idx,
    const double *uw_lo,
    const double *uw_hi,
    int64_t n_rows,
    const int32_t *pa_arr,  /* local source index for a */
    const int32_t *pb_arr,  /* local source index for b */
    const uint8_t *meth_arr,
    const double *wa_arr,
    const double *wb_arr,
    const double *gm_arr,
    double *min_out
) {
    int64_t failed = 0;
    double worst = *min_out;
    for (int64_t i = 0; i < n_rows; i++) {
        double wa = wa_arr[i], wb = wb_arr[i], gm = gm_arr[i];
        if (!(wa > 0.0) || !(wb > 0.0) || !(gm >= 0.0) ||
            !isfinite(wa) || !isfinite(wb) || !isfinite(gm)) {
            failed++;
            continue;
        }
        int32_t pa = pa_arr[i], pb = pb_arr[i];
        uint8_t meth = meth_arr[i];
        double row_min = INFINITY;
        int ok = 0;

        if (meth == 0) {
            ok = eval_fast_pair(
                &L_src[(int64_t)pa * (d + 1)], &L_src[(int64_t)pb * (d + 1)], HL,
                &N_src[pa], &N_src[pb], HN,
                wa, wb, gm, d, &row_min
            );
        } else if (meth == 1 || meth == 2) {
            ok = eval_full_pair(
                &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                &E_src[pa], &E_src[pb], HE,
                wa, wb, gm, d, K, lin_idx, deg_ge2, is_even, &row_min
            );
        } else if (meth == 3 || meth == 4) {
            ok = eval_tensor_bernstein(
                &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                &E_src[pa], &E_src[pb], HE,
                wa, wb, gm, d, N, K, exp_flat_idx, uw_lo, uw_hi, &row_min
            );
        } else if (meth == 10) {
            /* Auto cascade: fast -> full -> tensor_bernstein (for tail_short / tail_tail) */
            ok = eval_fast_pair(
                &L_src[(int64_t)pa * (d + 1)], &L_src[(int64_t)pb * (d + 1)], HL,
                &N_src[pa], &N_src[pb], HN,
                wa, wb, gm, d, &row_min
            );
            if (!ok) {
                ok = eval_full_pair(
                    &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                    &E_src[pa], &E_src[pb], HE,
                    wa, wb, gm, d, K, lin_idx, deg_ge2, is_even, &row_min
                );
            }
            if (!ok) {
                ok = eval_tensor_bernstein(
                    &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                    &E_src[pa], &E_src[pb], HE,
                    wa, wb, gm, d, N, K, exp_flat_idx, uw_lo, uw_hi, &row_min
                );
            }
        } else if (meth == 11) {
            /* Auto cascade: full -> tensor_bernstein (for time / ext N.three_term) */
            ok = eval_full_pair(
                &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                &E_src[pa], &E_src[pb], HE,
                wa, wb, gm, d, K, lin_idx, deg_ge2, is_even, &row_min
            );
            if (!ok) {
                ok = eval_tensor_bernstein(
                    &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                    &E_src[pa], &E_src[pb], HE,
                    wa, wb, gm, d, N, K, exp_flat_idx, uw_lo, uw_hi, &row_min
                );
            }
        } else {
            ok = 0;
        }

        if (!ok || !(row_min > 0.0) || !isfinite(row_min)) {
            failed++;
        } else if (row_min < worst) {
            worst = row_min;
        }
    }

    *min_out = worst;
    return failed;
}

/* Round a positive double x to an exact dyadic floating-point value with `mbits` mantissa bits
   (round-to-nearest-ties-to-even in IEEE-754 binary64, keeping sign + 11-bit exp + top `mbits`). */
static inline double quantize_dyadic_mantissa(double x, int mbits) {
    if (x == 0.0 || !isfinite(x)) return x;
    int shift = 52 - mbits;
    if (shift <= 0) return x;
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint64_t half = 1ULL << (shift - 1);
    uint64_t mask = (1ULL << shift) - 1ULL;
    uint64_t lsb = (bits >> shift) & 1ULL;
    /* Round to nearest, ties to even */
    bits += half - 1ULL + lsb;
    bits &= ~mask;
    double out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* Quantize (wa, gm) to `mbits`-mantissa dyadic numbers with EXACT wb = 1.0 - wa_q,
   and immediately verify EVERY row through the exact outward interval checker!
   Records per-row fallback mask (0 = quantized passed, 1 = fell back to original float64)
   and writes the verified weights into wa_out/wb_out/gm_out. Returns total hard failures (must be 0). */
int64_t quantize_and_verify_batch(
    const Mat3 *P_src, const Mat3 *E_src,
    const Mat3 *L_src, const Mat3 *N_src,
    const Mat3 *H_mon, const Mat3 *HE,
    const Mat3 *HL, const Mat3 *HN,
    int64_t K, int d, int N,
    const int64_t *lin_idx,
    const uint8_t *deg_ge2,
    const uint8_t *is_even,
    const int32_t *exp_flat_idx,
    const double *uw_lo,
    const double *uw_hi,
    int64_t n_rows,
    const int32_t *pa_arr,
    const int32_t *pb_arr,
    const uint8_t *meth_arr,
    const double *wa_in,
    const double *wb_in,
    const double *gm_in,
    int mbits,
    double *wa_out,
    double *gm_out,
    uint8_t *fallback_out,
    int64_t *n_fallback_out,
    double *min_out
) {
    int64_t hard_fail = 0;
    int64_t n_fb = 0;
    double worst = *min_out;

    for (int64_t i = 0; i < n_rows; i++) {
        int32_t pa = pa_arr[i], pb = pb_arr[i];
        uint8_t meth = meth_arr[i];

        /* Try quantized dyadic weights first: wa_q, wb_q = 1 - wa_q (exact!), gm_q */
        double wa_q = quantize_dyadic_mantissa(wa_in[i], mbits);
        double wb_q = 1.0 - wa_q;
        double gm_q = quantize_dyadic_mantissa(gm_in[i], mbits);

        int ok = 0;
        double row_min = INFINITY;

        /* Require strict positivity AND exact dyadic partition wa_q + wb_q == 1.0 */
        if (wa_q > 0.0 && wb_q > 0.0 && (wa_q + wb_q == 1.0) && gm_q >= 0.0 &&
            isfinite(wa_q) && isfinite(wb_q) && isfinite(gm_q)) {
            if (meth == 0) {
                ok = eval_fast_pair(
                    &L_src[(int64_t)pa * (d + 1)], &L_src[(int64_t)pb * (d + 1)], HL,
                    &N_src[pa], &N_src[pb], HN,
                    wa_q, wb_q, gm_q, d, &row_min
                );
            } else if (meth == 1 || meth == 2) {
                ok = eval_full_pair(
                    &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                    &E_src[pa], &E_src[pb], HE,
                    wa_q, wb_q, gm_q, d, K, lin_idx, deg_ge2, is_even, &row_min
                );
            } else if (meth == 3 || meth == 4) {
                ok = eval_tensor_bernstein(
                    &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                    &E_src[pa], &E_src[pb], HE,
                    wa_q, wb_q, gm_q, d, N, K, exp_flat_idx, uw_lo, uw_hi, &row_min
                );
            }
        }

        if (ok && row_min > 0.0 && isfinite(row_min)) {
            wa_out[i] = wa_q;
            gm_out[i] = gm_q;
            fallback_out[i] = 0;
            if (row_min < worst) worst = row_min;
        } else {
            /* Fallback to exact original float64 weights and re-verify */
            double wa = wa_in[i], wb = wb_in[i], gm = gm_in[i];
            ok = 0;
            row_min = INFINITY;
            if (wa > 0.0 && wb > 0.0 && gm >= 0.0 && isfinite(wa) && isfinite(wb) && isfinite(gm)) {
                if (meth == 0) {
                    ok = eval_fast_pair(
                        &L_src[(int64_t)pa * (d + 1)], &L_src[(int64_t)pb * (d + 1)], HL,
                        &N_src[pa], &N_src[pb], HN,
                        wa, wb, gm, d, &row_min
                    );
                } else if (meth == 1 || meth == 2) {
                    ok = eval_full_pair(
                        &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                        &E_src[pa], &E_src[pb], HE,
                        wa, wb, gm, d, K, lin_idx, deg_ge2, is_even, &row_min
                    );
                } else if (meth == 3 || meth == 4) {
                    ok = eval_tensor_bernstein(
                        &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                        &E_src[pa], &E_src[pb], HE,
                        wa, wb, gm, d, N, K, exp_flat_idx, uw_lo, uw_hi, &row_min
                    );
                }
            }
            if (!ok || !(row_min > 0.0) || !isfinite(row_min)) {
                hard_fail++;
            } else {
                wa_out[i] = wa;
                gm_out[i] = gm;
                fallback_out[i] = 1;
                n_fb++;
                if (row_min < worst) worst = row_min;
            }
        }
    }

    *n_fallback_out += n_fb;
    *min_out = worst;
    return hard_fail;
}

/* =========================================================================
 * 6. Exact IEEE-754 binary16 (float16) dyadic weight quantization & decode
 * ========================================================================= */

static inline uint16_t f64_to_f16_bits(double x) {
    if (!(x > 0.0)) return 0;
    if (!isfinite(x)) return 0x7C00;
    uint64_t b;
    memcpy(&b, &x, 8);
    int exp64 = (int)((b >> 52) & 0x7FFULL) - 1023;
    uint64_t mant64 = b & 0x000FFFFFFFFFFFFFULL;

    if (exp64 > 15) return 0x7C00;
    if (exp64 >= -14) {
        uint64_t mant10 = mant64 >> 42;
        uint64_t rem = mant64 & ((1ULL << 42) - 1ULL);
        uint64_t half = 1ULL << 41;
        if (rem > half || (rem == half && (mant10 & 1ULL))) {
            mant10++;
            if (mant10 == 1024ULL) {
                mant10 = 0;
                exp64++;
                if (exp64 > 15) return 0x7C00;
            }
        }
        return (uint16_t)(((uint32_t)(exp64 + 15) << 10) | (uint32_t)mant10);
    }
    int shift = (-14 - exp64) + 42;
    if (shift >= 54) return 0;
    uint64_t sig = (1ULL << 52) | mant64;
    uint64_t mant10 = sig >> shift;
    uint64_t rem = sig & ((1ULL << shift) - 1ULL);
    uint64_t half = 1ULL << (shift - 1);
    if (rem > half || (rem == half && (mant10 & 1ULL))) mant10++;
    return (uint16_t)mant10;
}

static inline double f16_bits_to_f64(uint16_t h) {
    uint32_t sign = (h >> 15) & 1U;
    uint32_t exp16 = (h >> 10) & 0x1FU;
    uint32_t mant10 = h & 0x3FFU;
    uint64_t b = (uint64_t)sign << 63;
    if (exp16 == 0) {
        if (mant10 == 0) {
            double z; memcpy(&z, &b, 8); return z;
        }
        double v = ldexp((double)mant10, -24);
        return sign ? -v : v;
    }
    if (exp16 == 31) {
        b |= 0x7FFULL << 52;
        if (mant10) b |= (uint64_t)mant10 << 42;
        double z; memcpy(&z, &b, 8); return z;
    }
    uint64_t exp64 = (uint64_t)(exp16 - 15 + 1023);
    b |= (exp64 << 52) | ((uint64_t)mant10 << 42);
    double z;
    memcpy(&z, &b, 8);
    return z;
}

int test_f16_exact(void) {
    if (f64_to_f16_bits(0.0) != 0x0000) return 0;
    if (f64_to_f16_bits(1.0) != 0x3C00) return 0;
    if (f64_to_f16_bits(0.5) != 0x3800) return 0;
    if (f64_to_f16_bits(ldexp(1.0, -24)) != 0x0001) return 0;
    if (f64_to_f16_bits(ldexp(1.0, -14)) != 0x0400) return 0;
    if (f16_bits_to_f64(0x3C00) != 1.0) return 0;
    if (f16_bits_to_f64(0x3800) != 0.5) return 0;
    if (f16_bits_to_f64(0x0001) != ldexp(1.0, -24)) return 0;
    if (f16_bits_to_f64(0x0400) != ldexp(1.0, -14)) return 0;
    /* Every non-negative finite float16 round-trips identically through f64 */
    for (uint32_t h = 0; h < 0x7C00U; h++) {
        double d = f16_bits_to_f64((uint16_t)h);
        if (f64_to_f16_bits(d) != (uint16_t)h) return 0;
    }
    return 1;
}

void decode_f16_weights(
    int64_t n_rows,
    const uint16_t *wa_u16,
    const uint16_t *gm_u16,
    double *wa_out,
    double *wb_out,
    double *gm_out
) {
    for (int64_t i = 0; i < n_rows; i++) {
        double wa = f16_bits_to_f64(wa_u16[i]);
        wa_out[i] = wa;
        wb_out[i] = 1.0 - wa;
        gm_out[i] = f16_bits_to_f64(gm_u16[i]);
    }
}

int64_t quantize_f16_and_verify_batch(
    const Mat3 *P_src, const Mat3 *E_src,
    const Mat3 *L_src, const Mat3 *N_src,
    const Mat3 *H_mon, const Mat3 *HE,
    const Mat3 *HL, const Mat3 *HN,
    int64_t K, int d, int N,
    const int64_t *lin_idx,
    const uint8_t *deg_ge2,
    const uint8_t *is_even,
    const int32_t *exp_flat_idx,
    const double *uw_lo,
    const double *uw_hi,
    int64_t n_rows,
    const int32_t *pa_arr,
    const int32_t *pb_arr,
    const uint8_t *meth_arr,
    const double *wa_in,
    const double *wb_in,
    const double *gm_in,
    uint16_t *wa_u16_out,
    uint16_t *gm_u16_out,
    uint8_t *fallback_out,
    int64_t *n_fallback_out,
    double *min_out
) {
    int64_t hard_fail = 0;
    int64_t n_fb = 0;
    double worst = *min_out;

    for (int64_t i = 0; i < n_rows; i++) {
        int32_t pa = pa_arr[i], pb = pb_arr[i];
        uint8_t meth = meth_arr[i];

        uint16_t wa_h = f64_to_f16_bits(wa_in[i]);
        uint16_t gm_h = f64_to_f16_bits(gm_in[i]);
        double wa_q = f16_bits_to_f64(wa_h);
        double wb_q = 1.0 - wa_q;
        double gm_q = f16_bits_to_f64(gm_h);

        int ok = 0;
        double row_min = INFINITY;

        if (wa_q > 0.0 && wb_q > 0.0 && (wa_q + wb_q == 1.0) && gm_q >= 0.0 &&
            isfinite(wa_q) && isfinite(wb_q) && isfinite(gm_q)) {
            if (meth == 0) {
                ok = eval_fast_pair(
                    &L_src[(int64_t)pa * (d + 1)], &L_src[(int64_t)pb * (d + 1)], HL,
                    &N_src[pa], &N_src[pb], HN,
                    wa_q, wb_q, gm_q, d, &row_min
                );
            } else if (meth == 1 || meth == 2) {
                ok = eval_full_pair(
                    &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                    &E_src[pa], &E_src[pb], HE,
                    wa_q, wb_q, gm_q, d, K, lin_idx, deg_ge2, is_even, &row_min
                );
            } else if (meth == 3 || meth == 4) {
                ok = eval_tensor_bernstein(
                    &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                    &E_src[pa], &E_src[pb], HE,
                    wa_q, wb_q, gm_q, d, N, K, exp_flat_idx, uw_lo, uw_hi, &row_min
                );
            }
        }

        if (ok && row_min > 0.0 && isfinite(row_min)) {
            wa_u16_out[i] = wa_h;
            gm_u16_out[i] = gm_h;
            fallback_out[i] = 0;
            if (row_min < worst) worst = row_min;
        } else {
            double wa = wa_in[i], wb = wb_in[i], gm = gm_in[i];
            ok = 0;
            row_min = INFINITY;
            if (wa > 0.0 && wb > 0.0 && gm >= 0.0 && isfinite(wa) && isfinite(wb) && isfinite(gm)) {
                if (meth == 0) {
                    ok = eval_fast_pair(
                        &L_src[(int64_t)pa * (d + 1)], &L_src[(int64_t)pb * (d + 1)], HL,
                        &N_src[pa], &N_src[pb], HN,
                        wa, wb, gm, d, &row_min
                    );
                } else if (meth == 1 || meth == 2) {
                    ok = eval_full_pair(
                        &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                        &E_src[pa], &E_src[pb], HE,
                        wa, wb, gm, d, K, lin_idx, deg_ge2, is_even, &row_min
                    );
                } else if (meth == 3 || meth == 4) {
                    ok = eval_tensor_bernstein(
                        &P_src[(int64_t)pa * K], &P_src[(int64_t)pb * K], H_mon,
                        &E_src[pa], &E_src[pb], HE,
                        wa, wb, gm, d, N, K, exp_flat_idx, uw_lo, uw_hi, &row_min
                    );
                }
            }
            if (!ok || !(row_min > 0.0) || !isfinite(row_min)) {
                hard_fail++;
            } else {
                wa_u16_out[i] = wa_h;
                gm_u16_out[i] = gm_h;
                fallback_out[i] = 1;
                n_fb++;
                if (row_min < worst) worst = row_min;
            }
        }
    }

    *n_fallback_out += n_fb;
    *min_out = worst;
    return hard_fail;
}

/* =========================================================================
 * 7. General m-term signed Hermitian residual check (support18 & ext_rows)
 *    and scalar Taylor-model positivity check (time & path)
 * ========================================================================= */

/* Verify m-term weighted Hermitian residual:
 *     Pr[k] = hermitian(gamma * H[k] + sum_{j=0}^{m-1} w[j] * P[src_idx[j]][k])
 *     Er    = hermitian(gamma * HE   + sum_{j=0}^{m-1} w[j] * E[src_idx[j]])
 * Tries exact affine() first (dropping strictly PD even-degree terms + Gershgorin budget),
 * then falls back to tensor_bernstein().
 * Returns 1 if PASS (writes min_det and method: 1=affine, 2=tensor_bernstein), 0 if FAIL.
 */
int verify_multi_term_residual(
    const Mat3 *P_src, const Mat3 *E_src,
    const Mat3 *H_mon, const Mat3 *HE,
    int64_t K, int d, int N,
    const int64_t *lin_idx,
    const uint8_t *deg_ge2,
    const uint8_t *is_even,
    const int32_t *exp_flat_idx,
    const double *uw_lo,
    const double *uw_hi,
    int32_t n_terms,
    const int32_t *src_idx,
    const double *weights,
    double gamma,
    double *min_det_out,
    int32_t *method_out
) {
    if (!(gamma >= 0.0) || !isfinite(gamma) || n_terms <= 0) return 0;
    for (int32_t j = 0; j < n_terms; j++) {
        if (!isfinite(weights[j])) return 0;
    }

    /* 1. Assemble P0_raw and compute preconditioner T */
    Mat3 P0_raw;
    for (int m = 0; m < 9; m++) {
        CIv acc = civ_scale_nonneg(H_mon[0].m[m], gamma);
        for (int32_t j = 0; j < n_terms; j++) {
            const Mat3 *Pj = &P_src[(int64_t)src_idx[j] * K];
            acc = civ_add(acc, civ_scale_pt(Pj[0].m[m], weights[j]));
        }
        P0_raw.m[m] = acc;
    }
    Mat3 P0_h = mat3_hermitian(&P0_raw);
    CMat3Pt T;
    if (!proposed_transform_3x3(&P0_h, &T)) return 0;

    /* 2. Assemble & precondition all K monomials and remainder Er */
    Mat3 *Pp = (Mat3 *)malloc((size_t)K * sizeof(Mat3));
    if (!Pp) return 0;

    Mat3 Er_raw;
    for (int m = 0; m < 9; m++) {
        CIv acc = civ_scale_nonneg(HE->m[m], gamma);
        for (int32_t j = 0; j < n_terms; j++) {
            acc = civ_add(acc, civ_scale_pt(E_src[src_idx[j]].m[m], weights[j]));
        }
        Er_raw.m[m] = acc;
    }
    Mat3 Er_h = mat3_hermitian(&Er_raw);
    Mat3 ce = mat3_cong_pt(&Er_h, &T);
    Mat3 Ep = mat3_hermitian(&ce);

    for (int64_t k = 0; k < K; k++) {
        Mat3 Pk_raw;
        for (int m = 0; m < 9; m++) {
            CIv acc = civ_scale_nonneg(H_mon[k].m[m], gamma);
            for (int32_t j = 0; j < n_terms; j++) {
                const Mat3 *Pj = &P_src[(int64_t)src_idx[j] * K];
                acc = civ_add(acc, civ_scale_pt(Pj[k].m[m], weights[j]));
            }
            Pk_raw.m[m] = acc;
        }
        Mat3 Pk_h = mat3_hermitian(&Pk_raw);
        Mat3 ck = mat3_cong_pt(&Pk_h, &T);
        Pp[k] = mat3_hermitian(&ck);
    }

    /* 3. Try affine positivity: drop even-power PD nonlinear terms, Gershgorin budget rest */
    Iv err_iv[9];
    for (int m = 0; m < 9; m++) err_iv[m] = iv_pt(0.0);

    for (int64_t k = 0; k < K; k++) {
        if (!deg_ge2[k]) continue;
        if (is_even[k]) {
            Iv det_ev;
            if (mat3_pd(&Pp[k], &det_ev)) continue;
        }
        for (int m = 0; m < 9; m++) {
            Iv ar = iv_pt(iv_absmax(Pp[k].m[m].r));
            Iv ai = iv_pt(iv_absmax(Pp[k].m[m].i));
            err_iv[m] = iv_add(iv_add(err_iv[m], ar), ai);
        }
    }

    Mat3 ErrMat;
    memset(&ErrMat, 0, sizeof(Mat3));
    for (int m = 0; m < 9; m++) {
        ErrMat.m[m].r.l = -err_iv[m].h;
        ErrMat.m[m].r.h =  err_iv[m].h;
    }

    Iv bud_E[3], bud_err[3], base_bud[3];
    mat3_budget_diag(&Ep, bud_E);
    mat3_budget_diag(&ErrMat, bud_err);
    for (int r = 0; r < 3; r++) base_bud[r] = iv_add(bud_E[r], bud_err[r]);

    Mat3 BaseAff = Pp[0];
    BaseAff.m[0].r = iv_sub(BaseAff.m[0].r, base_bud[0]);
    BaseAff.m[4].r = iv_sub(BaseAff.m[4].r, base_bud[1]);
    BaseAff.m[8].r = iv_sub(BaseAff.m[8].r, base_bud[2]);

    int n_corners = 1 << d;
    double worst = INFINITY;
    int ok_aff = 1;
    for (int mask = 0; mask < n_corners; mask++) {
        Mat3 A = BaseAff;
        for (int ax = 0; ax < d; ax++) {
            double sgn = (mask & (1 << ax)) ? 1.0 : -1.0;
            const Mat3 *Li = &Pp[lin_idx[1 + ax]];
            for (int m = 0; m < 9; m++) {
                A.m[m] = civ_add(A.m[m], civ_scale_pt(Li->m[m], sgn));
            }
        }
        Iv det;
        if (!mat3_pd(&A, &det)) {
            ok_aff = 0;
            break;
        }
        if (det.l < worst) worst = det.l;
    }

    if (ok_aff && worst > 0.0 && isfinite(worst)) {
        free(Pp);
        *min_det_out = worst;
        *method_out = 1;
        return 1;
    }

    /* 4. Fallback: exact tensor_bernstein(M) on (N+1)^d grid */
    int M = N + 1;
    int64_t grid_size = 1;
    for (int ax = 0; ax < d; ax++) grid_size *= M;

    Mat3 *grid = (Mat3 *)calloc((size_t)grid_size, sizeof(Mat3));
    Mat3 *tmp  = (Mat3 *)calloc((size_t)grid_size, sizeof(Mat3));
    if (!grid || !tmp) {
        free(Pp); free(grid); free(tmp);
        return 0;
    }
    for (int64_t k = 0; k < K; k++) grid[exp_flat_idx[k]] = Pp[k];
    free(Pp);

    int64_t stride = grid_size;
    for (int ax = 0; ax < d; ax++) {
        stride /= M;
        int64_t block = (int64_t)M * stride;
        for (int64_t base_o = 0; base_o < grid_size; base_o += block) {
            for (int64_t off = 0; off < stride; off++) {
                int64_t b0 = base_o + off;
                for (int j = 0; j < M; j++) {
                    Mat3 acc;
                    memset(&acc, 0, sizeof(Mat3));
                    for (int e = 0; e < M; e++) {
                        Iv w = {uw_lo[j * M + e], uw_hi[j * M + e]};
                        const Mat3 *src = &grid[b0 + (int64_t)e * stride];
                        for (int m = 0; m < 9; m++) {
                            acc.m[m] = civ_add(acc.m[m], civ_scale_iv(src->m[m], w));
                        }
                    }
                    tmp[b0 + (int64_t)j * stride] = acc;
                }
            }
        }
        Mat3 *sw = grid; grid = tmp; tmp = sw;
    }

    worst = INFINITY;
    int ok_b = 1;
    for (int64_t idx = 0; idx < grid_size; idx++) {
        Mat3 A = grid[idx];
        A.m[0].r = iv_sub(A.m[0].r, bud_E[0]);
        A.m[4].r = iv_sub(A.m[4].r, bud_E[1]);
        A.m[8].r = iv_sub(A.m[8].r, bud_E[2]);
        Iv det;
        if (!mat3_pd(&A, &det)) {
            ok_b = 0;
            break;
        }
        if (det.l < worst) worst = det.l;
    }

    free(grid);
    free(tmp);
    if (ok_b && worst > 0.0 && isfinite(worst)) {
        *min_det_out = worst;
        *method_out = 2;
        return 1;
    }
    return 0;
}

/* Exact scalar Taylor-model positivity (power-range + tensor Bernstein) */
int verify_scalar_positive(
    const double *f_lo, const double *f_hi,
    double rem_l, double rem_h,
    int64_t K, int d, int N,
    const uint8_t *is_even,
    const int32_t *exp_flat_idx,
    const double *uw_lo,
    const double *uw_hi,
    double *min_out,
    int32_t *method_out
) {
    if (!isfinite(rem_l) || !isfinite(rem_h)) return 0;
    for (int64_t k = 0; k < K; k++) {
        if (!isfinite(f_lo[k]) || !isfinite(f_hi[k])) return 0;
    }

    /* 1. Try power_range (scalar_lower) */
    Iv lo = {f_lo[0], f_hi[0]};
    Iv rem = {rem_l, rem_h};
    lo = iv_add(lo, rem);
    for (int64_t k = 1; k < K; k++) {
        Iv cc = {f_lo[k], f_hi[k]};
        Iv mon = is_even[k] ? (Iv){0.0, 1.0} : (Iv){-1.0, 1.0};
        lo = iv_add(lo, iv_mul(cc, mon));
    }
    if (lo.l > 0.0 && isfinite(lo.l) && isfinite(lo.h)) {
        *min_out = lo.l;
        *method_out = 1;
        return 1;
    }

    /* 2. Fallback: scalar tensor-Bernstein on (N+1)^d grid */
    int M = N + 1;
    int64_t grid_size = 1;
    for (int ax = 0; ax < d; ax++) grid_size *= M;
    Iv *grid = (Iv *)calloc((size_t)grid_size, sizeof(Iv));
    Iv *tmp  = (Iv *)calloc((size_t)grid_size, sizeof(Iv));
    if (!grid || !tmp) { free(grid); free(tmp); return 0; }

    for (int64_t k = 0; k < K; k++) {
        grid[exp_flat_idx[k]].l = f_lo[k];
        grid[exp_flat_idx[k]].h = f_hi[k];
    }
    int64_t stride = grid_size;
    for (int ax = 0; ax < d; ax++) {
        stride /= M;
        int64_t block = (int64_t)M * stride;
        for (int64_t base_o = 0; base_o < grid_size; base_o += block) {
            for (int64_t off = 0; off < stride; off++) {
                int64_t b0 = base_o + off;
                for (int j = 0; j < M; j++) {
                    Iv acc = {0.0, 0.0};
                    for (int e = 0; e < M; e++) {
                        Iv w = {uw_lo[j * M + e], uw_hi[j * M + e]};
                        acc = iv_add(acc, iv_mul(grid[b0 + (int64_t)e * stride], w));
                    }
                    tmp[b0 + (int64_t)j * stride] = acc;
                }
            }
        }
        Iv *sw = grid; grid = tmp; tmp = sw;
    }

    double worst = INFINITY;
    for (int64_t idx = 0; idx < grid_size; idx++) {
        Iv v = iv_add(grid[idx], rem);
        if (!(v.l > 0.0) || !isfinite(v.l) || !isfinite(v.h)) {
            free(grid);
            free(tmp);
            return 0;
        }
        if (v.l < worst) worst = v.l;
    }
    free(grid);
    free(tmp);
    if (worst > 0.0 && isfinite(worst)) {
        *min_out = worst;
        *method_out = 2;
        return 1;
    }
    return 0;
}

/* Exact outward de Casteljau bisection for degree-4 zeta-Bernstein groups of 5 Mat3 entries.
   Each group occupies 5 consecutive slots [g*5 .. g*5+4] in P (stride K) and E (stride 1).
   side == 0: left half [0, 1/2]; side == 1: right half [1/2, 1]. */
static inline void _decasteljau5(const Mat3 in[5], Mat3 out[5], int side) {
    Mat3 v[5], left[5], right[5];
    for (int i = 0; i < 5; i++) v[i] = in[i];
    for (int r = 0; r < 5; r++) {
        left[r] = v[0];
        right[4 - r] = v[4 - r];
        if (r < 4) {
            for (int i = 0; i < 4 - r; i++) {
                for (int m = 0; m < 9; m++) {
                    CIv s = civ_add(v[i].m[m], v[i + 1].m[m]);
                    v[i].m[m].r.l = dn(s.r.l * 0.5);
                    v[i].m[m].r.h = up(s.r.h * 0.5);
                    v[i].m[m].i.l = dn(s.i.l * 0.5);
                    v[i].m[m].i.h = up(s.i.h * 0.5);
                }
            }
        }
    }
    for (int i = 0; i < 5; i++) out[i] = (side == 0) ? left[i] : right[i];
}

void bank_split_z(
    const Mat3 *P_in, const Mat3 *E_in,
    int64_t n_groups, int64_t K, int side,
    Mat3 *P_out, Mat3 *E_out
) {
    for (int64_t g = 0; g < n_groups; g++) {
        int64_t base = g * 5;
        Mat3 ein[5], eout[5];
        for (int j = 0; j < 5; j++) ein[j] = E_in[base + j];
        _decasteljau5(ein, eout, side);
        for (int j = 0; j < 5; j++) E_out[base + j] = eout[j];

        for (int64_t k = 0; k < K; k++) {
            Mat3 pin[5], pout[5];
            for (int j = 0; j < 5; j++) pin[j] = P_in[(base + j) * K + k];
            _decasteljau5(pin, pout, side);
            for (int j = 0; j < 5; j++) P_out[(base + j) * K + k] = pout[j];
        }
    }
}
