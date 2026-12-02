#!/usr/bin/env python3
"""Unified polar-reflection positive-sum verifier for all cusp-collar domains.

Certifies ``J + rho^* J rho + H > 2^-34 I`` via exact 48-bit outward-rounded
dyadic mean-value arithmetic and adaptive bisection, supporting both:
  - Fixed-domain reflections on symmetric domains D_14, D_15, D_16
  - Arbitrary odd-palindrome reflection words on Type-B box domains D_10..D_13
    (with exact Chebyshev Cayley-Hamilton closed-form powers for repeated
    two-reflection blocks).

Usage:
    python3 -I -B polar_sums.py --domain 14 --output fixed_polar14.json
    python3 -I -B polar_sums.py --domain 10 --b LO,HI --c LO,HI --output out.json WORD ...
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domains as D
import peripheral_collar as pc

IDX = {"S": 0, "R": 1, "C": 2}

FIXED_SPECS: dict[int, dict[str, Any]] = {
    14: dict(
        words=(
            ("A", "SCSC", "R"), ("B", "CRCRC", "S"), ("C", "RSR", "C"), ("D", "SRSRS", "C"),
            ("E", "RCR", "S"), ("F", "CSCS", "R"), ("G", "SCRCSC", "R"), ("H", "SCSCRC", "S"),
        ),
        kstar_low=F(1), j_low=F(2), v2_high=F(160), hv2_high=F(48),
        a_high=F(3803, 1000), na=4, nk=8, maxdepth=16, orders=(14,),
    ),
    15: dict(
        words=(("A", "SCSC", "R"), ("B", "CRCRC", "S")),
        kstar_low=F(1), j_low=F(2), v2_high=F(120), hv2_high=F(24),
        a_high=F(383, 100), na=4, nk=6, maxdepth=16, orders=(15,),
    ),
    16: dict(
        words=(("A", "SCSC", "R"), ("B", "CRCRC", "S")),
        kstar_low=F(1), j_low=F(2), v2_high=F(120), hv2_high=F(24),
        a_high=F(387, 100), na=4, nk=5, maxdepth=16, orders=(16, 17),
    ),
}


def _two_reflections(blk: str) -> bool:
    """True if blk = x y with x, y odd-length palindromes (product of two reflections)."""
    return any(
        i % 2 == 1
        and (len(blk) - i) % 2 == 1
        and blk[:i] == blk[:i][::-1]
        and blk[i:] == blk[i:][::-1]
        for i in range(1, len(blk))
    )


def _periodic(g: str, require):
    """Decompose g = pre + blk * k + post maximizing k * len(blk) with k >= 2, or None."""
    best = None
    for L in range(2, 9):
        for st in range(0, len(g) - 2 * L + 1):
            blk = g[st:st + L]
            k = 1
            while g[st + k * L:st + (k + 1) * L] == blk:
                k += 1
            if k >= 2 and (best is None or k * L > best[2] * best[1]):
                best = (st, L, k)
    if best is None:
        return None
    st, L, k = best
    require(g == g[:st] + g[st:st + L] * k + g[st + k * L:], "periodic decomposition")
    return g[:st], g[st:st + L], k, g[st + k * L:]


def body(a, b, c, k, u, Cx, one, words, require):
    w = (4 - u * u).sqrt()
    g = 2 * k - u**3 + 3 * u
    tau = k * k - 1
    lam = Cx(u, w) / 2
    s = Cx(a + b + c - 3) + 2 * k * lam + lam.bar() ** 2
    sb = s.bar()
    H = [[Cx(2 * a * c), Cx(-a * c), sb], [Cx(-a * c), Cx(2 * a), Cx(-a)], [s, Cx(-a), Cx(2)]]
    M = [
        [a * c * (-b - c + s + 2), -a * (a * c - c - sb), a * c - sb],
        [-a * (-b * c - c * c + c * s + 3 * c - s), a * (a * c - a - c - sb + 2), -a * c + a + sb],
        [a * c - a * s - b * s - c * s + s * s + 3 * s, a * a + a * b - a * s - 3 * a + s, -a - b + s + 2],
    ]
    ns = [(a * c).sqrt(), a.sqrt(), one]
    for i in range(3):
        for j in range(3):
            fac = 2 * ns[i] * ns[j]
            H[i][j] = H[i][j] / fac
            M[i][j] = Cx(M[i][j]) / fac
    HP = [[(2 * k * H[i][j] - lam.bar() * M[i][j] - lam * M[j][i].bar()) / g for j in range(3)] for i in range(3)]
    rr = w * (1 - u * u) / 2
    J = [[Cx(0, F(1, 2)) * (lam.bar() * M[i][j] - lam * M[j][i].bar()) + rr * HP[i][j] for j in range(3)] for i in range(3)]
    zero = one * 0

    def mv(A, x):
        return [A[i][0] * x[0] + A[i][1] * x[1] + A[i][2] * x[2] for i in range(3)]

    def refl(i, x):
        t = H[i][0] * x[0] + H[i][1] * x[1] + H[i][2] * x[2]
        return [2 * t - x[m] if m == i else -x[m] for m in range(3)]

    def quad(A, x):
        y = mv(A, x)
        return (x[0].bar() * y[0] + x[1].bar() * y[1] + x[2].bar() * y[2]).r

    def n2(x):
        return x[0].r**2 + x[0].i**2 + x[1].r**2 + x[1].i**2 + x[2].r**2 + x[2].i**2

    def rmat(i):
        return [
            [(2 * H[i][n] - (Cx(one) if n == i else Cx(zero))) if m == i else (Cx(zero) - Cx(one) if m == n else Cx(zero)) for n in range(3)]
            for m in range(3)
        ]

    def mm(A, B_):
        return [[A[i][0] * B_[0][j] + A[i][1] * B_[1][j] + A[i][2] * B_[2][j] for j in range(3)] for i in range(3)]

    def wmat(v):
        Mx = None
        for ch in v:
            Mx = rmat(IDX[ch]) if Mx is None else mm(Mx, rmat(IDX[ch]))
        return Mx

    def mpow(Mx, kk):
        res = None
        while kk:
            if kk & 1:
                res = Mx if res is None else mm(res, Mx)
            kk >>= 1
            if kk:
                Mx = mm(Mx, Mx)
        return res

    def cpow(blk, kk):
        Mx = wmat(blk)
        Mi = wmat(blk[::-1])
        e = (Mx[0][0] + Mx[1][1] + Mx[2][2]).r - 3
        up, uc, vp, vc = one * 0, one * 1, one * 0, one * 1
        for _ in range(kk - 1):
            up, uc, vp, vc = uc, (2 + e) * uc - up, vc, (2 + e) * vc - vp + 2
        return [
            [
                (Cx(one) if i == j else Cx(zero))
                + uc * ((Mx[i][j] - Mi[i][j]) / 2)
                + vc * ((Mx[i][j] + Mi[i][j]) / 2 - (Cx(one) if i == j else Cx(zero)))
                for j in range(3)
            ]
            for i in range(3)
        ]

    pw: dict[tuple[str, int], Any] = {}

    def bpow(blk, kk):
        if (blk, kk) not in pw:
            pw[(blk, kk)] = cpow(blk, kk) if _two_reflections(blk) else mpow(wmat(blk), kk)
        return pw[(blk, kk)]

    out = []
    for _name, word, gen in words:
        x = [Cx(one) if m == IDX[gen] else Cx(zero) for m in range(3)]
        dec = _periodic(word, require)
        if dec is None:
            for ch in reversed(word):
                x = refl(IDX[ch], x)
        else:
            pre, blk, kk, post = dec
            for ch in reversed(post):
                x = refl(IDX[ch], x)
            x = mv(bpow(blk, kk), x)
            for ch in reversed(pre):
                x = refl(IDX[ch], x)
        j = quad(J, x)
        xi = quad(HP, x)
        out += [j - F(1, 2) - 2 * tau * xi, j, n2(x), n2(mv(H, x)), quad(H, x)]
    tr = [4 * (H[i][j].r**2 + H[i][j].i**2) - 1 for i, j in ((0, 1), (1, 2), (2, 0))]
    return out, tr


def centered(mod, bounds, words):
    I, C, D_, CD, require = mod.I, mod.C, mod.D, mod.CD, mod.require
    mid = [(l + h) / 2 for l, h in bounds]
    rad = [I(-(h - l) / 2, (h - l) / 2) for l, h in bounds]
    a, b, c, k, u = mod.spectral([(m, m) for m in mid])[:5]
    cen, _ = body(a, b, c, k, u, C, I(1), words, require)
    da, db, dc, dk = [D_(I(l, h), mod.unit(i)) for i, (l, h) in enumerate(bounds)]
    dua, _ = body(da, db, dc, dk, mod.implicit_root(bounds), CD, D_(1), words, require)
    enc = []
    for vm, vd in zip(cen, dua):
        e = vm
        widths = []
        for gi, ri in zip(vd.d, rad):
            term = gi * ri
            e = e + term
            widths.append(term.hi)
        enc.append((e, widths))
    return enc


def verify_polar_sums(
    domain_id: int,
    classes: list[str] | None = None,
    b_box: tuple[F, F] | None = None,
    c_box: tuple[F, F] | None = None,
    vmax: F = F(10**4),
) -> dict[str, Any]:
    t0 = time.time()
    is_type_b = domain_id in D.TYPE_B_ORDERS
    mod = pc
    mod.configure(domain_id)
    require = mod.require
    if is_type_b:
        require(classes is not None and len(classes) > 0, "Type-B polar check requires reflection words")
        require(
            all(
                w == w[::-1] and len(w) % 2 == 1 and set(w) <= set("SRC") and all(x != y for x, y in zip(w, w[1:]))
                for w in classes
            ),
            "words must be reduced palindromes of odd length",
        )
        words = tuple((w, w[: len(w) // 2], w[len(w) // 2]) for w in classes)
        kstar_low, j_low, v2_high, hv2_high = F(1, 2), F(1), vmax, vmax
        require(1 <= vmax <= 10**6, "vmax out of range")
        b0, b1 = b_box if b_box is not None else (mod.BLO, mod.AHI)
        c0, c1 = c_box if c_box is not None else (mod.BLO, mod.AHI)
        require(mod.BLO <= b0 < b1 <= mod.AHI and mod.BLO <= c0 < c1 <= mod.AHI, "sub-box outside [BLO, 4]^2")
        a_cells = [(mod.A0, mod.A1)]
        nb = 1 if b1 - b0 < F(1, 1000) else 4
        nc = 1 if c1 - c0 < F(1, 1000) else 4
        nk, maxdepth = 4, 24
        b_cells = mod.subcells(nb, b0, b1)
        c_cells = mod.subcells(nc, c0, c1)
    else:
        sp = FIXED_SPECS[domain_id]
        words = sp["words"]
        kstar_low, j_low, v2_high, hv2_high = sp["kstar_low"], sp["j_low"], sp["v2_high"], sp["hv2_high"]
        plo, phi = F(31415, 10000), F(31416, 10000)
        for m in sp["orders"]:
            xl, xh = plo / m, phi / m
            require(
                4 * (1 - xh**2 + xl**4 / 3 - 2 * xh**6 / 45) >= mod.ALO and 4 * (1 - xl**2 + xh**4 / 3) <= sp["a_high"],
                f"order {m} outside a-interval",
            )
        a_cells = [(mod.ALO, sp["a_high"])]
        nb = nc = sp["na"]
        nk, maxdepth = sp["nk"], sp["maxdepth"]
        b_cells = mod.subcells(nb)
        c_cells = mod.subcells(nc)

    k_cells = mod.subcells(nk, mod.KLO, mod.KHI)
    I, C, SCALE = mod.I, mod.C, mod.SCALE
    names = ["Kstar", "J", "v2", "Hv2", "H(v)"]
    lo = {(w[0], n): F(10**9) for w in words for n in names}
    hi = {(w[0], n): F(-(10**9)) for w in words for n in names}
    count = splits = maxd = 0
    digests: list[str] = []
    trdev = F(0)

    for ia, ib, ic in product(range(len(a_cells)), range(nb), range(nc)):
        checksum = hashlib.sha256()
        for jk in range(nk):
            base = [a_cells[ia], b_cells[ib], c_cells[ic], k_cells[jk]]
            a, b, c, k, u = mod.spectral(base)[:5]
            _, tr = body(a, b, c, k, u, C, I(1), words, require)
            for t, target in zip(tr, (c - 1, a - 1, b - 1)):
                dd = t - target
                require(dd.lo <= 0 <= dd.hi, "trace labelling")
                trdev = max(trdev, F(max(-dd.lo, dd.hi), SCALE))
            stack = [(base, 0, tuple(range(len(words))))]
            while stack:
                box, depth, pend = stack.pop()
                sub_words = [words[z] for z in pend]
                enc = centered(mod, box, sub_words)
                worst = None
                left = []
                for q, wi in enumerate(pend):
                    name = words[wi][0]
                    ks, j, v2, hv2, hv = [enc[5 * q + r] for r in range(5)]
                    tests = [
                        (ks[0].lo - mod.ceilq(kstar_low), ks),
                        (j[0].lo - mod.ceilq(j_low), j),
                        (mod.floorq(v2_high) - v2[0].hi, v2),
                        (mod.floorq(hv2_high) - hv2[0].hi, hv2),
                        (hv[0].hi - mod.floorq(F(1)), hv),
                        (mod.ceilq(F(1)) - hv[0].lo, hv),
                    ]
                    require(tests[4][0] >= 0 and tests[5][0] >= 0, "H(v) = 1 not inside enclosure")
                    good = True
                    for margin, item in tests[:4]:
                        if margin <= 0:
                            good = False
                            if worst is None or margin < worst[0]:
                                worst = (margin, item)
                    if good:
                        for r, n in enumerate(names):
                            e = enc[5 * q + r][0]
                            lo[(name, n)] = min(lo[(name, n)], F(e.lo, SCALE))
                            hi[(name, n)] = max(hi[(name, n)], F(e.hi, SCALE))
                        checksum.update(f"{box}:{name}:{[(enc[5 * q + r][0].lo, enc[5 * q + r][0].hi) for r in range(5)]}\n".encode())
                    else:
                        left.append(wi)
                if not left:
                    count += 1
                    maxd = max(maxd, depth)
                    continue
                require(depth < maxdepth, "uncertified polar reflection box")
                axis = max(range(4), key=lambda z: worst[1][1][z])
                l, h = box[axis]
                m = (l + h) / 2
                for piece in ((l, m), (m, h)):
                    nb_box = list(box)
                    nb_box[axis] = piece
                    stack.append((nb_box, depth + 1, tuple(left)))
                splits += 1
        digests.append(checksum.hexdigest())

    require(count == len(a_cells) * nb * nc * nk + splits, "box exhaustion")
    normK = mod.J_NORM + F(3, 2)
    bound = min((j_low + F(1, 2)) / v2_high, mod.MINUS_DET_H_LOW * kstar_low / (2 * hv2_high * normK))
    require(bound > F(1, 2**mod.LOG2_DELTA), "eigenvalue bound of polar reflections failed")
    return {
        "status": "POLAR_POSITIVE_SUMS_VERIFIED",
        "domain": domain_id,
        "classes": [w[0] for w in words],
        "boxes": count,
        "adaptive_bisections": splits,
        "maximum_depth": maxd,
        "eigenvalue_lower_bound": str(bound),
        "trace_labelling_max_enclosure_radius": float(trdev),
        "rational_bound_stream_sha256": hashlib.sha256("".join(digests).encode()).hexdigest(),
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", type=int, choices=sorted((*D.TYPE_B_ORDERS, *FIXED_SPECS)), required=True)
    ap.add_argument("--b", type=str, default=None, help="Type-B b sub-box LO,HI")
    ap.add_argument("--c", type=str, default=None, help="Type-B c sub-box LO,HI")
    ap.add_argument("--vmax", type=str, default="10000")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("words", nargs="*", help="Odd-palindrome reflection words (required for Type-B domains 10..13)")
    args = ap.parse_args()
    b_box = tuple(F(z) for z in args.b.split(",")) if args.b else None
    c_box = tuple(F(z) for z in args.c.split(",")) if args.c else None
    rep = verify_polar_sums(args.domain, args.words or None, b_box, c_box, F(args.vmax))
    if args.output:
        args.output.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(f"PASS polar_sums D_{args.domain}: boxes={rep['boxes']} bound={rep['eigenvalue_lower_bound']} ({rep['elapsed_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
