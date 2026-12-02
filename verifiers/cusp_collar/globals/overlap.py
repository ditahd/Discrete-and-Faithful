#!/usr/bin/env python3
"""Exact rational root-and-overlap verifier for all eight cusp-collar domains:
symmetric domains D_14, D_15, D_16, D_18 and Type-B block domains D_10, D_11, D_12, D_13.

Usage:
    python3 -I -B overlap.py --domain 14 --output overlap14.json
    python3 -I -B overlap.py --domain 10 --output overlap10.json
    python3 -I -B overlap.py --all

Every accepted quantity is an exact Python Fraction or integer. Floating point
is used only as a Newton initial guess, validated solely via exact rational
sign brackets of F.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domains as D

ALL_DOMAINS = tuple(sorted((*D.TYPE_B_ORDERS, *D.SYMMETRIC_DOMAINS)))
TOL = F(1, 2**40)
GRID = 2**44


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ArithmeticError(message)


def ff(a, b, c, k, u):
    h = a + b + c - 3
    return 2 * k * u**3 + h * u * u + 2 * k * (h - 3) * u + h * h - 2 * h + 4 * k * k + 1 - a * b * c


def Fu(h, k, u):
    return 6 * k * u * u + 2 * h * u + 2 * k * (h - 3)


def Fx(x, y, z, k, u):
    return u * u + 2 * k * u + 2 * x - 4 - (y - 2) * (z - 2)


def Fk(h, k, u):
    return 2 * u**3 + 2 * (h - 3) * u + 8 * k


def Yval(a, b, c, k, u):
    return a * b - 2 * a - 2 * b - c + 4 - 2 * k * u - u * u


class OverlapVerifier:
    def __init__(self, domain_id: int):
        self.domain_id = domain_id
        self.is_type_b = domain_id in D.TYPE_B_ORDERS
        self.roots: dict[tuple, tuple[F, F]] = {}
        if self.is_type_b:
            self.a0, self.a1 = D.A_P[domain_id]
            self.blo, self.ahi = D.BLO[domain_id], F(4)
            self.klo, self.khi = F(1), D.KMAX[domain_id]
            self.ulo, self.uhi = D.TYPE_B_ULO, D.TYPE_B_UHI
            self.margin_hi = F(1, 4000)
            self.nb, self.nk = 8, 4
            self.box = ((self.a0, self.a1), (self.blo, self.ahi), (self.blo, self.ahi))
        else:
            cfg = D.SYMMETRIC_DOMAINS[domain_id]
            self.alo, self.ahi = cfg["alo"], cfg["ahi"]
            self.klo, self.khi = cfg["klo"], cfg["khi"]
            self.ulo, self.uhi = cfg["ulo"], cfg["uhi"]
            self.y0, self.sa, self.sb, self.sc = cfg["ylow"]
            self.slopes = (self.sa, self.sb, -self.sc)
            self.margin_hi, self.margin_lo = cfg["margin_hi"], cfg["margin_lo"]
            self.na, self.nk = cfg["na"], cfg["nk"]
            self.y0_min, self.y1_min = cfg["y0_min"], cfg["y1_min"]
            self.box = ((self.alo, self.ahi), (self.alo, self.ahi), (self.alo, self.ahi))

    def ylow(self, a, b, c):
        return self.y0 - self.sa * (4 - a) - self.sb * (4 - b) + self.sc * (4 - c)

    def bracket(self, a, b, c, k) -> tuple[F, F]:
        key = (a, b, c, k)
        if key in self.roots:
            return self.roots[key]
        fa, fb, fc, fkk = float(a), float(b), float(c), float(k)
        u = -0.55
        for _ in range(50):
            h = fa + fb + fc - 3
            val = 2 * fkk * u**3 + h * u * u + 2 * fkk * (h - 3) * u + h * h - 2 * h + 4 * fkk * fkk + 1 - fa * fb * fc
            der = 6 * fkk * u * u + 2 * h * u + 2 * fkk * (h - 3)
            u -= val / der
        r = F(u)
        l = max(self.ulo, F((r - TOL).numerator * GRID // (r - TOL).denominator, GRID))
        hh = min(self.uhi, F(-((-(r + TOL).numerator * GRID) // (r + TOL).denominator), GRID))
        if not (l <= hh and ff(a, b, c, k, l) <= 0 <= ff(a, b, c, k, hh)):
            l, hh = self.ulo, self.uhi
            require(ff(a, b, c, k, l) <= 0 <= ff(a, b, c, k, hh), "root not bracketed")
            for _ in range(42):
                m = (l + hh) / 2
                if ff(a, b, c, k, m) <= 0:
                    l = m
                else:
                    hh = m
        require(self.ulo <= l <= hh <= self.uhi and hh - l <= 2 * TOL + F(2, GRID), "bracket quality")
        self.roots[key] = (l, hh)
        return l, hh

    def global_fu(self):
        if self.is_type_b:
            hlo = self.a0 + 2 * self.blo - 3
            hhi = self.a1 + 2 * self.ahi - 3
            require(self.ulo < self.uhi < 0 < self.klo <= self.khi and 2 < self.a0 <= self.a1 < self.blo < self.ahi, "box shape")
        else:
            hlo = 3 * self.alo - 3
            hhi = 3 * self.ahi - 3
            require(self.ulo < self.uhi < 0 < self.klo <= self.khi and 2 < self.alo < self.ahi, "box shape")
        require(12 * self.khi * self.ulo + 2 * hlo > 0, "d(F_u)/du > 0")
        require(2 * (self.ulo + self.klo) > 0, "u + kappa > 0")
        require(6 * self.uhi * self.uhi + 2 * (hlo - 3) > 0, "d(F_u)/dkappa > 0")
        fu = (Fu(hlo, self.klo, self.ulo), Fu(hhi, self.khi, self.uhi))
        require(fu[0] > 0, "F_u > 0 on the whole product box")
        return fu

    def cell_data(self, cell, kc):
        (a0, a1), (b0, b1), (c0, c1) = cell
        k0, k1 = kc
        try:
            ul = self.bracket(a0, b0, c0, k1)[0]
            uh = self.bracket(a1, b1, c1, k0)[1]
        except ArithmeticError:
            return None
        if ul > uh:
            return None
        h0, h1 = a0 + b0 + c0 - 3, a1 + b1 + c1 - 3
        tri = (
            ((a0, a1), (b0, b1), (c0, c1)),
            ((b0, b1), (a0, a1), (c0, c1)),
            ((c0, c1), (a0, a1), (b0, b1)),
        )
        fxmax = [Fx(x1, y0, z0, k0, uh) for (x0, x1), (y0, y1), (z0, z1) in tri]
        fxmin = [Fx(x0, y1, z1, k1, ul) for (x0, x1), (y0, y1), (z0, z1) in tri]
        fkmin = Fk(h1, k0, ul)
        fkmax = Fk(h0, k1, uh)
        if not (max(fxmax) < 0 and fkmin > 0):
            return None
        fumin, fumax = Fu(h0, k0, ul), Fu(h1, k1, uh)
        if fumin <= 0:
            return None
        ux = [(-fxmax[i] / fumax, -fxmin[i] / fumin) for i in range(3)]
        uk = (-fkmax / fumin, -fkmin / fumax)
        kp = (k0 + ul, k1 + uh)
        if kp[0] <= 0:
            return None
        ya = (b0 - 2 - 2 * kp[1] * ux[0][1], b1 - 2 - 2 * kp[0] * ux[0][0])
        yb = (a0 - 2 - 2 * kp[1] * ux[1][1], a1 - 2 - 2 * kp[0] * ux[1][0])
        yc = (-1 - 2 * kp[1] * ux[2][1], -1 - 2 * kp[0] * ux[2][0])
        yk = (-2 * uh - 2 * kp[0] * uk[1], -2 * ul - 2 * kp[1] * uk[0])
        if not (ya[0] > 0 and yb[0] > 0 and yc[1] < 0 and yk[0] > 0):
            return None
        return {
            "F_x": (min(fxmin), max(fxmax)),
            "F_kappa": (fkmin, fkmax),
            "u_x": (min(x[0] for x in ux), max(x[1] for x in ux)),
            "u_kappa": uk,
            "Y_a_Y_b": (min(ya[0], yb[0]), max(ya[1], yb[1])),
            "Y_c": yc,
            "Y_kappa": yk,
            "F_u_at_roots": (fumin, fumax),
            "u": (ul, uh),
        }

    def part_a(self) -> dict[str, Any]:
        fu = self.global_fu()
        kw = (self.khi - self.klo) / self.nk
        if self.is_type_b:
            bw = (self.ahi - self.blo) / self.nb
            stack = [
                (
                    ((self.a0, self.a1),) + tuple((self.blo + i * bw, self.blo + (i + 1) * bw) for i in idx),
                    (self.klo + j * kw, self.klo + (j + 1) * kw),
                    0,
                )
                for idx in product(range(self.nb), repeat=2)
                for j in range(self.nk)
            ]
            base_count = self.nb**2 * self.nk
        else:
            flow = ff(self.alo, self.alo, self.alo, self.khi, self.ulo)
            require(flow < 0 and ff(self.ahi, self.ahi, self.ahi, self.klo, self.uhi) == 0, "bracket endpoints")
            aw = (self.ahi - self.alo) / self.na
            stack = [
                (
                    tuple((self.alo + i * aw, self.alo + (i + 1) * aw) for i in idx),
                    (self.klo + j * kw, self.klo + (j + 1) * kw),
                    0,
                )
                for idx in product(range(self.na), repeat=3)
                for j in range(self.nk)
            ]
            base_count = self.na**3 * self.nk

        agg: dict[str, tuple[F, F]] = {}
        leaves = splits = deepest = 0
        while stack:
            cell, kc, depth = stack.pop()
            d = self.cell_data(cell, kc)
            if d is None:
                require(depth < 24, "root-surface signs not established on a cell")
                if self.is_type_b:
                    w = [F(0)] + [(hi - lo) / (self.ahi - self.blo) for lo, hi in cell[1:]] + [(kc[1] - kc[0]) / (self.khi - self.klo)]
                else:
                    w = [(hi - lo) / (self.ahi - self.alo) for lo, hi in cell] + [(kc[1] - kc[0]) / (self.khi - self.klo)]
                ax = w.index(max(w))
                splits += 1
                if ax < 3:
                    lo, hi = cell[ax]
                    m = (lo + hi) / 2
                    for piece in ((lo, m), (m, hi)):
                        stack.append((cell[:ax] + (piece,) + cell[ax + 1:], kc, depth + 1))
                else:
                    m = (kc[0] + kc[1]) / 2
                    for piece in ((kc[0], m), (m, kc[1])):
                        stack.append((cell, piece, depth + 1))
                continue
            leaves += 1
            deepest = max(deepest, depth)
            for key, (lo, hi) in d.items():
                cur = agg.get(key)
                agg[key] = (lo, hi) if cur is None else (min(cur[0], lo), max(cur[1], hi))

        require(leaves == base_count + splits, "cell exhaustion")
        require(
            agg["F_x"][1] < 0
            and agg["F_kappa"][0] > 0
            and agg["u_x"][0] > 0
            and agg["u_kappa"][1] < 0
            and agg["Y_a_Y_b"][0] > 0
            and agg["Y_c"][1] < 0
            and agg["Y_kappa"][0] > 0,
            "aggregate signs",
        )
        if self.is_type_b:
            require(self.ulo < agg["u"][0] and agg["u"][1] < self.uhi, "roots strictly inside bracket")
        return {
            "F_u_on_product_box": fu,
            "cells": leaves,
            "bisections": splits,
            "max_depth": deepest,
            "on_the_root_surface": agg,
        }

    def _cell_grad_y(self, cell, k):
        (a0, a1), (b0, b1), (c0, c1) = cell
        ul = self.bracket(a0, b0, c0, k)[0]
        uh = self.bracket(a1, b1, c1, k)[1]
        h0, h1 = a0 + b0 + c0 - 3, a1 + b1 + c1 - 3
        fu0, fu1 = Fu(h0, k, ul), Fu(h1, k, uh)
        kp0, kp1 = k + ul, k + uh
        dy = []
        for (x0, x1), (y0, y1), (z0, z1), base in (
            ((a0, a1), (b0, b1), (c0, c1), "a"),
            ((b0, b1), (a0, a1), (c0, c1), "b"),
            ((c0, c1), (a0, a1), (b0, b1), "c"),
        ):
            f0 = Fx(x0, y1, z1, k, ul)
            f1 = Fx(x1, y0, z0, k, uh)
            ux0, ux1 = -f1 / fu1, -f0 / fu0
            dy.append((-1 - 2 * kp1 * ux1, -1 - 2 * kp0 * ux0) if base == "c" else (y0 - 2 - 2 * kp1 * ux1, y1 - 2 - 2 * kp0 * ux0))
        return dy

    def cell_bound_symmetric(self, cell, k, sign):
        if self.cell_data(cell, (k, k)) is None:
            return None
        dy = self._cell_grad_y(cell, k)
        point, penalty = [], F(0)
        for (lo, hi), (d0, d1), sl in zip(cell, dy, self.slopes):
            g0, g1 = (d0 - sl, d1 - sl) if sign > 0 else (sl - d1, sl - d0)
            if g0 >= 0:
                point.append(lo)
            elif g1 <= 0:
                point.append(hi)
            else:
                point.append((lo + hi) / 2)
                penalty += max(-g0, g1) * (hi - lo) / 2
        l, h = self.bracket(*point, k)
        value = (Yval(*point, k, h) - self.ylow(*point)) if sign > 0 else (self.ylow(*point) - Yval(*point, k, l))
        return value - penalty, point

    def cell_bound_type_b(self, cell, k, mode: str):
        if self.cell_data(cell, (k, k)) is None:
            return None
        dy = self._cell_grad_y(cell, k)
        _, (b0, b1), (c0, c1) = cell
        if mode == "Q":
            gb, gc = D.Qp_grad_box(self.domain_id, b0, b1, c0, c1)
            slopes = ((F(0), F(0)), gb, gc)
        else:
            slopes = ((F(0), F(0)),) * 3
        point, penalty = [], F(0)
        for (lo, hi), (d0, d1), (s0, s1) in zip(cell, dy, slopes):
            g0, g1 = d0 - s1, d1 - s0
            if g0 >= 0:
                point.append(lo)
            elif g1 <= 0:
                point.append(hi)
            else:
                point.append((lo + hi) / 2)
                penalty += max(-g0, g1) * (hi - lo) / 2
        _, h = self.bracket(*point, k)
        value = Yval(*point, k, h) - (D.Qp(self.domain_id, point[1], point[2]) if mode == "Q" else 0)
        return value - penalty, point

    def certify(self, k, mode_or_sign, target, ordered: bool = True, max_depth: int = 30) -> dict[str, Any]:
        stack = [(self.box, 0)]
        leaves = deepest = 0
        worst = None
        while stack:
            cell, depth = stack.pop()
            res = self.cell_bound_type_b(cell, k, mode_or_sign) if self.is_type_b else self.cell_bound_symmetric(cell, k, mode_or_sign)
            if res is not None and res[0] >= target:
                leaves += 1
                deepest = max(deepest, depth)
                if worst is None or res[0] < worst[0]:
                    worst = (res[0], res[1], cell)
                continue
            require(depth < max_depth, "overlap inequality not certified on a cell")
            if self.is_type_b:
                halves = [((cell[0][0], cell[0][1]),)] + [((lo, (lo + hi) / 2), ((lo + hi) / 2, hi)) for lo, hi in cell[1:]]
                for child in product(*halves):
                    if child[1][0] <= child[2][1]:
                        stack.append((child, depth + 1))
            else:
                halves = [((lo, (lo + hi) / 2), ((lo + hi) / 2, hi)) for lo, hi in cell]
                for child in product(*halves):
                    (a0, a1), (b0, b1), (c0, c1) = child
                    if not ordered or (a0 <= b1 and b0 <= c1 and a0 <= c1):
                        stack.append((child, depth + 1))
        require(worst is not None, "no leaf cell certified")
        qty = ("Y-Q_p" if mode_or_sign == "Q" else "Y") if self.is_type_b else ("Y-Ylow" if mode_or_sign > 0 else "Ylow-Y")
        return {
            "kappa": str(k),
            "quantity": qty,
            "region": "ordered" if ordered else "full_cube",
            "target": str(target),
            "leaf_cells": leaves,
            "max_depth": deepest,
            "certified_minimum_decimal": float(worst[0]),
        }

    def run(self) -> dict[str, Any]:
        t0 = perf_counter()
        pa = self.part_a()
        if self.is_type_b:
            runs = [
                self.certify(self.khi, "Q", self.margin_hi, True, 30),
                self.certify(self.klo, "0", F(1, 2000), True, 30),
            ]
        else:
            y0 = Yval(self.alo, self.alo, self.ahi, self.klo, self.bracket(self.alo, self.alo, self.ahi, self.klo)[1])
            y1 = Yval(self.alo, self.alo, self.ahi, self.khi, self.bracket(self.alo, self.alo, self.ahi, self.khi)[1])
            require(y0 > self.y0_min and y1 > self.y1_min, "cube minima of Y")
            runs = [
                self.certify(self.khi, +1, self.margin_hi, True, 24),
                self.certify(self.klo, -1, self.margin_lo, True, 24),
                self.certify(self.khi, +1, self.margin_hi, False, 24),
            ]
        return {
            "status": "ROOT_AND_OVERLAP_CERTIFIED",
            "domain": self.domain_id,
            "type": "type_b" if self.is_type_b else "symmetric",
            "part_a_cells": pa["cells"],
            "part_b": runs,
            "elapsed_seconds": round(perf_counter() - t0, 3),
        }


def part_a(domain_id: int) -> dict[str, Any]:
    return OverlapVerifier(domain_id).part_a()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", type=int, choices=ALL_DOMAINS, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    targets = list(ALL_DOMAINS) if (args.all or args.domain is None) else [args.domain]
    reps = {}
    for d_id in targets:
        r = OverlapVerifier(d_id).run()
        reps[str(d_id)] = r
        print(f"PASS overlap D_{d_id} (part_a={r['part_a_cells']} cells, {r['elapsed_seconds']}s)", flush=True)
    if args.output:
        args.output.write_text(json.dumps(reps if len(targets) > 1 else reps[str(targets[0])], indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
