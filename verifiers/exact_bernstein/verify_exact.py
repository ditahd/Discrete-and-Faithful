#!/usr/bin/env python3
"""Pillar 1: Standalone zero-dependency exact tensor-Bernstein verifier (`exact-bernstein-v1`).

Verifies 100% of the exact algebraic polynomial positivity obligations across the entire
Preferred-Interval proof using ONLY the Python standard library (zero NumPy, zero SymPy,
zero FLINT, zero Numba, zero third-party packages):
  - Ring Z:        1,181 rational/integer obligations (small orders 3..9, canonical/sliver/corner
                   10..13, symmetric outer regions D_14..D_18, and Goldman exclusion on D_14)
                   + 658 low-q boundary obligations ((3,3), (3,4), (4,4))
  - Ring Z[sqrt5]: 1,450 low-q quadratic-field boundary obligations ((3,5), (4,5), (5,5))

Domains supported:
  - "cube":      unit hypercube [0, 1]^d (dyadic cover volume == 1)
  - "ordered_3": {0 <= x_0 <= x_1 <= x_2 <= 1} x [0, 1]^(d-3) (ordered volume == 1/6)
  - "orthant":   shifted non-negative orthant R_{>=0}^d (all power-basis coefficients >= 0)

Every check uses exact arbitrary-precision integer arithmetic and explicit VerificationError
exceptions (never disabled by python -O).

Usage:
    python3 -I -B verify_exact.py --self-test
    python3 -I -B verify_exact.py certificates/exact_obligations.jsonl.gz --jobs 8
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

SCHEMA_VERSION = "exact-bernstein-v1"


class VerificationError(ArithmeticError):
    """Raised whenever any certificate obligation or self-test fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _is_exact_int(val: Any) -> bool:
    return type(val) is int


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# 1. Exact sign predicate for Z[sqrt(5)]: a + b*sqrt(5) with a, b in Z
# ---------------------------------------------------------------------------

def sign_zsqrt5(a: int, b: int) -> int:
    """Exact sign of a + b*sqrt(5) in {-1, 0, +1} using pure integer arithmetic."""
    if a == 0 and b == 0:
        return 0
    if b == 0:
        return 1 if a > 0 else -1
    if a == 0:
        return 1 if b > 0 else -1
    if a > 0 and b > 0:
        return 1
    if a < 0 and b < 0:
        return -1
    # Opposite signs: compare a^2 vs 5*b^2 (sqrt(5) is irrational, so a^2 != 5*b^2)
    lhs = a * a
    rhs = 5 * b * b
    require(lhs != rhs, "impossible zero norm in Z[sqrt(5)]")
    if lhs > rhs:
        return 1 if a > 0 else -1
    return 1 if b > 0 else -1


# ---------------------------------------------------------------------------
# 2. Exact dyadic domain cover verification (cube & ordered_3)
# ---------------------------------------------------------------------------

def dyadic_bits(lo: Fraction, hi: Fraction) -> tuple[int, ...]:
    """Return exact binary bisection path from [0, 1] to [lo, hi]."""
    require(Fraction(0) <= lo < hi <= Fraction(1), f"interval out of [0,1]: [{lo}, {hi}]")
    require(_is_power_of_two(lo.denominator) and _is_power_of_two(hi.denominator),
            f"non-dyadic endpoints: [{lo}, {hi}]")
    l, h = Fraction(0), Fraction(1)
    bits: list[int] = []
    while (l, h) != (lo, hi):
        mid = (l + h) / 2
        if hi <= mid:
            bits.append(0)
            h = mid
        elif lo >= mid:
            bits.append(1)
            l = mid
        else:
            raise VerificationError(f"interval [{lo}, {hi}] straddles dyadic midpoint {mid}")
    return tuple(bits)


def ordered_volume_3(
    I: tuple[Fraction, Fraction],
    J: tuple[Fraction, Fraction],
    K: tuple[Fraction, Fraction],
) -> Fraction:
    """Exact rational volume of (I x J x K) intersect {(a, b, c) : a <= b <= c}."""
    den = 1
    for lo, hi in (I, J, K):
        den = max(den, lo.denominator, hi.denominator)
    require(_is_power_of_two(den), "non-dyadic denominator in ordered_volume_3")
    i0, i1 = int(I[0] * den), int(I[1] * den)
    j0, j1 = int(J[0] * den), int(J[1] * den)
    k0, k1 = int(K[0] * den), int(K[1] * den)
    tot6 = 0
    for j in range(j0, j1):
        n_lt = max(0, min(i1, j) - i0)
        n_gt = max(0, k1 - max(k0, j + 1))
        ei = 1 if i0 <= j < i1 else 0
        ek = 1 if k0 <= j < k1 else 0
        tot6 += 6 * n_lt * n_gt + 3 * ei * n_gt + 3 * n_lt * ek + ei * ek
    return Fraction(tot6, 6 * den ** 3)


def parse_and_check_cover(
    raw_leaves: list[Any],
    d: int,
    domain: str,
) -> tuple[list[tuple[tuple[Fraction, Fraction], ...]], list[tuple[tuple[int, ...], ...]]]:
    """Validate that raw_leaves is a pairwise interior-disjoint dyadic cover of the domain."""
    require(isinstance(raw_leaves, list) and len(raw_leaves) >= 1, "cover must be a non-empty list")
    require(domain in ("cube", "ordered_3"), f"unsupported cover domain: {domain!r}")
    if domain == "ordered_3":
        require(d >= 3, "ordered_3 requires d >= 3")

    leaves: list[tuple[tuple[Fraction, Fraction], ...]] = []
    all_bits: list[tuple[tuple[int, ...], ...]] = []
    for raw_box in raw_leaves:
        require(isinstance(raw_box, list) and len(raw_box) == d, f"leaf box must have dimension {d}")
        box: list[tuple[Fraction, Fraction]] = []
        bits_box: list[tuple[int, ...]] = []
        for pair in raw_box:
            require(isinstance(pair, list) and len(pair) == 2
                    and isinstance(pair[0], str) and isinstance(pair[1], str),
                    "leaf bounds must be [str, str] rational strings")
            lo, hi = Fraction(pair[0]), Fraction(pair[1])
            bits_box.append(dyadic_bits(lo, hi))
            box.append((lo, hi))
        leaves.append(tuple(box))
        all_bits.append(tuple(bits_box))

    n_leaves = len(leaves)
    for i in range(n_leaves):
        b1 = leaves[i]
        for j in range(i):
            b2 = leaves[j]
            if all(max(p[0], q[0]) < min(p[1], q[1]) for p, q in zip(b1, b2)):
                raise VerificationError(f"overlapping leaves {j} and {i}")

    if domain == "cube":
        vol = Fraction(0)
        for box in leaves:
            v = Fraction(1)
            for lo, hi in box:
                v *= hi - lo
            vol += v
        require(vol == Fraction(1), f"cube cover volume mismatch: got {vol}, expected 1")
    else:
        vol = Fraction(0)
        for box in leaves:
            v = ordered_volume_3(box[0], box[1], box[2])
            for lo, hi in box[3:]:
                v *= hi - lo
            vol += v
        require(vol == Fraction(1, 6), f"ordered_3 cover volume mismatch: got {vol}, expected 1/6")

    return leaves, all_bits


# ---------------------------------------------------------------------------
# 3. Pure-integer tensor-Bernstein basis, inverse, de Casteljau, strict face check
#    (Linear operators act componentwise on Z or Z[sqrt(5)]!)
# ---------------------------------------------------------------------------

_BERN_MAT_CACHE: dict[int, list[list[int]]] = {}
_INV_MAT_CACHE: dict[int, list[list[int]]] = {}


def _bern_mat(n: int) -> list[list[int]]:
    M = _BERN_MAT_CACHE.get(n)
    if M is None:
        M = [[0] * (j + 1) for j in range(n + 1)]
        facts = [math.factorial(e) * math.factorial(n - e) for e in range(n + 1)]
        for j in range(n + 1):
            row = M[j]
            for e in range(j + 1):
                row[e] = facts[e] * math.comb(j, e)
        _BERN_MAT_CACHE[n] = M
    return M


def _inv_mat(n: int) -> list[list[int]]:
    M = _INV_MAT_CACHE.get(n)
    if M is None:
        M = [[0] * (e + 1) for e in range(n + 1)]
        for e in range(n + 1):
            ce = math.comb(n, e)
            row = M[e]
            for j in range(e + 1):
                sign = -1 if ((e - j) & 1) else 1
                row[j] = sign * ce * math.comb(e, j)
        _INV_MAT_CACHE[n] = M
    return M


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    d = len(shape)
    st = [1] * d
    for ax in range(d - 2, -1, -1):
        st[ax] = st[ax + 1] * shape[ax + 1]
    return tuple(st)


def _apply_lower_tri_axis(
    flat: list[int],
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    ax: int,
    M: list[list[int]],
) -> list[int]:
    m = shape[ax]
    if m <= 1:
        return list(flat)
    stride = strides[ax]
    block = m * stride
    total = len(flat)
    out = [0] * total
    for base_o in range(0, total, block):
        for off in range(stride):
            b0 = base_o + off
            fiber = [flat[b0 + e * stride] for e in range(m)]
            for j in range(m):
                row = M[j]
                s = 0
                for e in range(j + 1):
                    v = fiber[e]
                    if v:
                        s += row[e] * v
                out[b0 + j * stride] = s
    return out


def bernstein_root(flat: list[int], shape: tuple[int, ...]) -> list[int]:
    strides = _strides(shape)
    cur = list(flat)
    for ax, m in enumerate(shape):
        if m > 1:
            cur = _apply_lower_tri_axis(cur, shape, strides, ax, _bern_mat(m - 1))
    return cur


def inverse_bernstein_root(B: list[int], shape: tuple[int, ...]) -> tuple[list[int], int]:
    strides = _strides(shape)
    cur = list(B)
    scale = 1
    for ax, m in enumerate(shape):
        if m > 1:
            n = m - 1
            cur = _apply_lower_tri_axis(cur, shape, strides, ax, _inv_mat(n))
            scale *= math.factorial(n)
    return cur, scale


def restrict_dyadic(
    B: list[int],
    shape: tuple[int, ...],
    box_bits: tuple[tuple[int, ...], ...],
) -> list[int]:
    strides = _strides(shape)
    cur = list(B)
    total = len(cur)
    for ax, bits in enumerate(box_bits):
        m = shape[ax]
        if not bits or m <= 1:
            continue
        n = m - 1
        stride = strides[ax]
        block = m * stride
        for base_o in range(0, total, block):
            for off in range(stride):
                b0 = base_o + off
                vec = [cur[b0 + i * stride] for i in range(m)]
                for bit in bits:
                    nxt = [0] * m
                    if bit == 0:
                        nxt[0] = vec[0] << n
                        for r in range(1, m):
                            vec = [vec[i] + vec[i + 1] for i in range(m - r)]
                            nxt[r] = vec[0] << (n - r)
                    else:
                        nxt[n] = vec[n] << n
                        for r in range(1, m):
                            vec = [vec[i] + vec[i + 1] for i in range(m - r)]
                            nxt[n - r] = vec[n - r] << (n - r)
                    vec = nxt
                for i in range(m):
                    cur[b0 + i * stride] = vec[i]
    return cur


def strict_ok_signs(
    signs: list[int],
    shape: tuple[int, ...],
    box: tuple[tuple[Fraction, Fraction], ...],
    excluded_upper: set[int],
    excluded_lower: set[int],
) -> bool:
    """Every non-excluded closed relative face of `box` has at least one slot with sign > 0."""
    d = len(shape)
    strides = _strides(shape)
    choices: list[tuple[int, ...]] = []
    for ax in range(d):
        if shape[ax] == 1:
            choices.append((2,))
        else:
            ch = [2]
            if not (ax in excluded_lower and box[ax][0] == 0):
                ch.append(0)
            if not (ax in excluded_upper and box[ax][1] == 1):
                ch.append(1)
            choices.append(tuple(ch))

    for face in product(*choices):
        def has_pos(ax: int, base: int) -> bool:
            if ax == d:
                return signs[base] > 0
            f = face[ax]
            st = strides[ax]
            if f == 0:
                return has_pos(ax + 1, base)
            if f == 1:
                return has_pos(ax + 1, base + (shape[ax] - 1) * st)
            for i in range(shape[ax]):
                if has_pos(ax + 1, base + i * st):
                    return True
            return False

        if not has_pos(0, 0):
            return False
    return True


# ---------------------------------------------------------------------------
# 4. Obligation verification (Z and Z[sqrt(5)], cube / ordered_3 / orthant)
# ---------------------------------------------------------------------------

def verify_obligation(rec: dict[str, Any]) -> dict[str, Any]:
    """Verify a single `exact-bernstein-v1` JSON record."""
    require(isinstance(rec, dict), "record must be a JSON object")
    require(rec.get("schema") == SCHEMA_VERSION, f"unexpected schema: {rec.get('schema')!r}")
    suite = rec.get("suite")
    oid = rec.get("id")
    require(isinstance(suite, str) and bool(suite), "missing suite name")
    require(isinstance(oid, str) and bool(oid), "missing obligation id")
    label = f"{suite}:{oid}"

    ring = rec.get("ring")
    require(ring in ("Z", "Z[sqrt5]"), f"{label}: unsupported ring {ring!r}")
    is_quad = ring == "Z[sqrt5]"

    d = rec.get("d")
    require(_is_exact_int(d) and 1 <= d <= 12, f"{label}: invalid spatial dimension {d!r}")
    domain = rec.get("domain")
    strict = rec.get("strict")
    require(type(strict) is bool, f"{label}: strict must be bool")

    slices = rec.get("slices")
    require(isinstance(slices, list) and len(slices) >= 1, f"{label}: slices must be non-empty list")

    # Fast path for shifted non-negative orthant (e.g. (u-1, v-1) coefficientwise positivity)
    if domain == "orthant":
        seen_k: set[int] = set()
        prev_k = -1
        has_k0_const_pos = False
        total_slots = 0
        for sl in slices:
            require(isinstance(sl, dict), f"{label}: slice must be dict")
            k = sl.get("k")
            require(_is_exact_int(k) and k >= 0 and k > prev_k and k not in seen_k, f"{label}: invalid k")
            seen_k.add(k)
            prev_k = k
            terms = sl.get("terms")
            require(isinstance(terms, list) and len(terms) >= 1, f"{label}: empty terms")
            seen_m: set[tuple[int, ...]] = set()
            for term in terms:
                require(isinstance(term, list) and len(term) == d + 1, f"{label}: bad term")
                mon = tuple(term[:d])
                require(all(_is_exact_int(e) and e >= 0 for e in mon) and mon not in seen_m, f"{label}: bad monomial")
                seen_m.add(mon)
                val = term[d]
                if is_quad:
                    require(isinstance(val, list) and len(val) == 2 and _is_exact_int(val[0]) and _is_exact_int(val[1]),
                            f"{label}: expected [int, int] for Z[sqrt5]")
                    sg = sign_zsqrt5(val[0], val[1])
                else:
                    require(_is_exact_int(val), f"{label}: expected int for Z")
                    sg = 1 if val > 0 else (-1 if val < 0 else 0)
                require(sg > 0, f"{label} (k={k}): non-positive orthant coefficient")
                if k == 0 and all(e == 0 for e in mon):
                    has_k0_const_pos = True
                total_slots += 1
        if strict:
            require(has_k0_const_pos, f"{label}: strict orthant obligation missing positive constant term")
        return {
            "suite": suite, "id": oid, "ring": ring, "d": d, "domain": domain,
            "strict": strict, "leaves": 1, "slices": len(slices), "slots": total_slots, "zeros": 0,
        }

    ex_up_raw = rec.get("excluded_upper", [])
    ex_lo_raw = rec.get("excluded_lower", [])
    require(isinstance(ex_up_raw, list) and all(_is_exact_int(a) and 0 <= a < d for a in ex_up_raw),
            f"{label}: invalid excluded_upper")
    require(isinstance(ex_lo_raw, list) and all(_is_exact_int(a) and 0 <= a < d for a in ex_lo_raw),
            f"{label}: invalid excluded_lower")
    ex_up = set(ex_up_raw)
    ex_lo = set(ex_lo_raw)

    leaves, all_bits = parse_and_check_cover(rec.get("leaves"), d, domain)

    seen_k = set()
    prev_k = -1
    has_k0 = False
    total_slots = 0
    total_zeros = 0

    for sl in slices:
        require(isinstance(sl, dict), f"{label}: slice must be dict")
        k = sl.get("k")
        require(_is_exact_int(k) and k >= 0 and k > prev_k and k not in seen_k,
                f"{label}: slice k values must be strictly increasing non-negative ints")
        seen_k.add(k)
        prev_k = k
        if k == 0:
            has_k0 = True

        shape_raw = sl.get("shape")
        require(isinstance(shape_raw, list) and len(shape_raw) == d
                and all(_is_exact_int(s) and s >= 1 for s in shape_raw),
                f"{label} (k={k}): invalid shape {shape_raw!r}")
        shape = tuple(shape_raw)

        terms = sl.get("terms")
        require(isinstance(terms, list) and len(terms) >= 1, f"{label} (k={k}): terms must be non-empty")

        strides = _strides(shape)
        n_slots = math.prod(shape)
        flat_a = [0] * n_slots
        flat_b = [0] * n_slots if is_quad else None
        seen_idx: set[int] = set()

        for term in terms:
            require(isinstance(term, list) and len(term) == d + 1, f"{label} (k={k}): bad term length")
            idx = 0
            for ax in range(d):
                ia = term[ax]
                require(_is_exact_int(ia) and 0 <= ia < shape[ax], f"{label} (k={k}): index out of range")
                idx += ia * strides[ax]
            require(idx not in seen_idx, f"{label} (k={k}): duplicate monomial index")
            seen_idx.add(idx)

            val = term[d]
            if is_quad:
                require(isinstance(val, list) and len(val) == 2
                        and _is_exact_int(val[0]) and _is_exact_int(val[1])
                        and (val[0] != 0 or val[1] != 0),
                        f"{label} (k={k}): term coeff must be nonzero [int, int]")
                flat_a[idx] = val[0]
                flat_b[idx] = val[1]  # type: ignore[index]
            else:
                require(_is_exact_int(val) and val != 0, f"{label} (k={k}): term coeff must be nonzero int")
                flat_a[idx] = val

        # Linear Bernstein transform + round-trip inverse check (acts componentwise on Z[sqrt5]!)
        B_a = bernstein_root(flat_a, shape)
        back_a, scale = inverse_bernstein_root(B_a, shape)
        require(len(back_a) == n_slots and all(back_a[i] == flat_a[i] * scale for i in range(n_slots)),
                f"{label} (k={k}): inverse Bernstein mismatch (component a)")

        B_b: list[int] | None = None
        if is_quad:
            B_b = bernstein_root(flat_b, shape)  # type: ignore[arg-type]
            back_b, scale_b = inverse_bernstein_root(B_b, shape)
            require(scale_b == scale and all(back_b[i] == flat_b[i] * scale for i in range(n_slots)),  # type: ignore[index]
                    f"{label} (k={k}): inverse Bernstein mismatch (component b)")

        for leaf_idx, (box, bits) in enumerate(zip(leaves, all_bits)):
            Bc_a = restrict_dyadic(B_a, shape, bits)
            if is_quad:
                Bc_b = restrict_dyadic(B_b, shape, bits)  # type: ignore[arg-type]
                signs = [sign_zsqrt5(Bc_a[i], Bc_b[i]) for i in range(n_slots)]
                for sg in signs:
                    if sg < 0:
                        raise VerificationError(
                            f"{label} (k={k}, leaf={leaf_idx}): negative Z[sqrt5] Bernstein coefficient"
                        )
                if strict and k == 0:
                    require(strict_ok_signs(signs, shape, box, ex_up, ex_lo),
                            f"{label} (k=0, leaf={leaf_idx}): strict Z[sqrt5] face support missing")
                total_zeros += signs.count(0)
            else:
                for v in Bc_a:
                    if v < 0:
                        raise VerificationError(
                            f"{label} (k={k}, leaf={leaf_idx}): negative Bernstein coefficient"
                        )
                if strict and k == 0:
                    signs = [1 if v > 0 else 0 for v in Bc_a]
                    require(strict_ok_signs(signs, shape, box, ex_up, ex_lo),
                            f"{label} (k=0, leaf={leaf_idx}): strict face support missing")
                total_zeros += Bc_a.count(0)
            total_slots += n_slots

    if strict:
        require(has_k0, f"{label}: strict obligation has no k=0 slice")

    return {
        "suite": suite,
        "id": oid,
        "ring": ring,
        "d": d,
        "domain": domain,
        "strict": strict,
        "leaves": len(leaves),
        "slices": len(slices),
        "slots": total_slots,
        "zeros": total_zeros,
    }


def _verify_line(line: str) -> dict[str, Any]:
    return verify_obligation(json.loads(line))


# ---------------------------------------------------------------------------
# 5. Built-in self-tests (Z and Z[sqrt(5)], positive and negative/rejection)
# ---------------------------------------------------------------------------

def self_test() -> dict[str, Any]:
    # Exact Z[sqrt(5)] sign tests
    require(sign_zsqrt5(0, 0) == 0, "sign 0")
    require(sign_zsqrt5(9, -4) == 1, "9 - 4*sqrt(5) > 0 since 81 > 80")
    require(sign_zsqrt5(-9, 4) == -1, "-9 + 4*sqrt(5) < 0")
    require(sign_zsqrt5(11, -5) == -1, "11 - 5*sqrt(5) < 0 since 121 < 125")
    require(sign_zsqrt5(-11, 5) == 1, "-11 + 5*sqrt(5) > 0")

    # Exact ordered_volume_3 checks
    require(ordered_volume_3((Fraction(0), Fraction(1)), (Fraction(0), Fraction(1)), (Fraction(0), Fraction(1))) == Fraction(1, 6), "ord3 unit")
    require(ordered_volume_3((Fraction(1, 2), Fraction(1)), (Fraction(0), Fraction(1, 2)), (Fraction(0), Fraction(1))) == Fraction(0), "ord3 zero")
    require(ordered_volume_3((Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1)), (Fraction(1, 2), Fraction(1))) == Fraction(1, 16), "ord3 half")

    # Positive Z[sqrt(5)] Bernstein acceptance: (9 - 4*sqrt(5)) + x > 0 on [0, 1]
    verify_obligation({
        "schema": "exact-bernstein-v1", "suite": "_st", "id": "q5_pos", "ring": "Z[sqrt5]",
        "d": 1, "domain": "cube", "strict": True, "excluded_upper": [], "excluded_lower": [],
        "leaves": [[["0", "1"]]],
        "slices": [{"k": 0, "shape": [2], "terms": [[0, [9, -4]], [1, [1, 0]]]}],
    })
    # Positive orthant acceptance
    verify_obligation({
        "schema": "exact-bernstein-v1", "suite": "_st", "id": "orth_pos", "ring": "Z[sqrt5]",
        "d": 2, "domain": "orthant", "strict": True, "excluded_upper": [], "excluded_lower": [],
        "slices": [{"k": 0, "terms": [[0, 0, [9, -4]], [1, 2, [3, 1]]]}],
    })

    # Negative / rejection tests
    rejected: list[str] = []

    def expect_reject(name: str, fn) -> None:
        try:
            fn()
        except VerificationError:
            rejected.append(name)
        else:
            raise VerificationError(f"FALSE ACCEPT: {name}")

    def mk(**ov):
        base = {
            "schema": "exact-bernstein-v1", "suite": "_st", "id": "neg", "ring": "Z",
            "d": 1, "domain": "cube", "strict": False, "excluded_upper": [], "excluded_lower": [],
            "leaves": [[["0", "1"]]], "slices": [{"k": 0, "shape": [1], "terms": [[0, 1]]}],
        }
        base.update(ov)
        return base

    expect_reject("empty_cover", lambda: verify_obligation(mk(leaves=[])))
    expect_reject("missing_vol", lambda: verify_obligation(mk(leaves=[[["0", "1/2"]]])))
    expect_reject("overlap", lambda: verify_obligation(mk(leaves=[[["0", "1"]], [["0", "1/2"]]])))
    expect_reject("non_dyadic", lambda: verify_obligation(mk(leaves=[[["0", "1/3"]], [["1/3", "1"]]])))
    expect_reject("neg_Z", lambda: verify_obligation(mk(slices=[{"k": 0, "shape": [1], "terms": [[0, -1]]}])))
    expect_reject("neg_Zsqrt5", lambda: verify_obligation(mk(
        ring="Z[sqrt5]", slices=[{"k": 0, "shape": [1], "terms": [[0, [11, -5]]]}]
    )))
    expect_reject("interior_dip", lambda: verify_obligation(mk(
        slices=[{"k": 0, "shape": [3], "terms": [[0, 1], [1, -5], [2, 5]]}]
    )))
    expect_reject("false_strict", lambda: verify_obligation(mk(
        strict=True, slices=[{"k": 0, "shape": [2], "terms": [[1, 1]]}]
    )))
    expect_reject("strict_no_k0", lambda: verify_obligation(mk(
        strict=True, slices=[{"k": 1, "shape": [1], "terms": [[0, 1]]}]
    )))
    expect_reject("float_coeff", lambda: verify_obligation(mk(
        slices=[{"k": 0, "shape": [1], "terms": [[0, 1.0]]}]
    )))
    expect_reject("neg_orthant", lambda: verify_obligation(mk(
        domain="orthant", ring="Z[sqrt5]", slices=[{"k": 0, "terms": [[0, [11, -5]]]}]
    )))
    expect_reject("ordered3_deficit", lambda: verify_obligation(mk(
        d=3, domain="ordered_3", leaves=[[["0", "1/2"], ["0", "1/2"], ["0", "1/2"]]],
        slices=[{"k": 0, "shape": [1, 1, 1], "terms": [[0, 0, 0, 1]]}],
    )))

    return {"status": "SELF_TEST_PASS", "rejected": rejected, "rejected_count": len(rejected)}


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------

def _open_lines(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                yield s


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_covers(
    covers_path: Path,
    verified_ids_by_suite: dict[str, set[str]],
    suite_filter: str | None = None,
) -> dict[str, Any]:
    """Cross-verify exact_covers.json.gz structural tables and obligation census against verified IDs."""
    opener = gzip.open if covers_path.suffix == ".gz" else open
    with opener(covers_path, "rt", encoding="utf-8") as fh:
        cov = json.load(fh)
    require(cov.get("schema") == "exact-covers-v1", f"unexpected covers schema: {cov.get('schema')!r}")
    audit = cov.get("boundary_audit")
    tables = cov.get("boundary_tables")
    require(isinstance(audit, dict) and isinstance(tables, dict), "missing boundary_audit/boundary_tables")
    expected_pairs = ("33", "34", "35", "44", "45", "55")
    require(tuple(sorted(audit)) == expected_pairs and tuple(sorted(tables)) == expected_pairs, "incomplete boundary pair set")

    checked_pairs = []
    for key in expected_pairs:
        suite_name = f"boundary_{key}"
        if suite_filter is not None and suite_filter != suite_name:
            continue
        aud = audit[key]
        tbl = tables[key]
        require(aud.get("structural_status") == "PASS", f"{suite_name}: non-PASS audit status")
        ex_keys = {tuple(r["key"]) for r in tbl["exact"]}
        st_keys = {tuple(r["key"]) for r in tbl["strict"]}
        require(len(ex_keys) == len(tbl["exact"]) == aud["exact_word_identities"], f"{suite_name}: exact count mismatch")
        require(len(st_keys) == len(tbl["strict"]) == aud["strict_rows"], f"{suite_name}: strict count mismatch")
        require(not (ex_keys & st_keys), f"{suite_name}: overlapping exact and strict keys")
        all_keys = ex_keys | st_keys
        aa = sorted({k[0] for k in all_keys})
        bb = sorted({k[1] for k in all_keys})
        cc = sorted({k[2] for k in all_keys})
        require(cc == [-1, 0, 1], f"{suite_name}: unexpected c-grid {cc}")
        require(all_keys == {(a, b, c) for a in aa for b in bb for c in cc}, f"{suite_name}: incomplete (a,b,c) grid")

        ids = verified_ids_by_suite.get(suite_name, set())
        near_ids = {i for i in ids if i.startswith("near_")}
        far_ids = {i for i in ids if i.startswith("far_")}
        require(len(near_ids) + len(far_ids) == len(ids), f"{suite_name}: unclassified obligation id")
        require(len(near_ids) == aud["exported_near_obligations"], f"{suite_name}: near obligation count mismatch")
        require(len(far_ids) == aud["exported_far_obligations"], f"{suite_name}: far obligation count mismatch")

        for a, b, c in st_keys:
            for minor in ("m0", "m1", "m2", "m01", "m02", "m12", "m012"):
                require(f"near_{a}_{b}_{c}_{minor}_den" in near_ids, f"{suite_name}: missing near_{a}_{b}_{c}_{minor}_den")
        for a in aa:
            for b in bb:
                for minor in ("m0", "m01", "m012"):
                    orth_ok = (f"far_{a}_{b}_{minor}_orth_den" in far_ids and f"far_{a}_{b}_{minor}_orth_num" in far_ids)
                    far2d_ok = (f"far_{a}_{b}_{minor}_farden_num" in far_ids and f"far_{a}_{b}_{minor}_far2d" in far_ids)
                    require(orth_ok or far2d_ok, f"{suite_name}: missing far certificate for ({a},{b},{minor})")
        checked_pairs.append(key)

    if suite_filter is None:
        rat_n = sum(len(v) for k, v in verified_ids_by_suite.items() if not k.startswith("boundary_"))
        bnd_n = sum(len(v) for k, v in verified_ids_by_suite.items() if k.startswith("boundary_"))
        require(rat_n == cov["rational_obligations"] == 1181, f"rational census mismatch: {rat_n}")
        require(bnd_n == cov["boundary_obligations"] == 2108, f"boundary census mismatch: {bnd_n}")
        require(len(checked_pairs) == 6, "not all 6 boundary pairs verified")

    return {
        "status": "PASS",
        "covers_file": covers_path.name,
        "covers_sha256": _sha256_file(covers_path),
        "checked_boundary_pairs": checked_pairs,
        "full_census_verified": suite_filter is None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", nargs="?", type=Path, help="Path to exact_obligations.jsonl(.gz)")
    ap.add_argument("--covers", type=Path, default=None, help="Path to exact_covers.json.gz (auto-detected if sibling exists)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--suite", default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    st = self_test()
    print(f"[self-test] {st['status']} ({st['rejected_count']} false claims rejected, Z & Z[sqrt5])", flush=True)
    if args.self_test and args.bundle is None:
        return 0
    if args.bundle is None:
        ap.error("bundle path required unless --self-test is given")

    bundle = args.bundle.resolve()
    require(bundle.is_file(), f"bundle not found: {bundle}")
    bundle_sha256 = _sha256_file(bundle)
    bundle_bytes = bundle.stat().st_size

    def line_stream():
        for ln in _open_lines(bundle):
            if args.suite is not None and f'"suite":"{args.suite}"' not in ln[:220]:
                if json.loads(ln).get("suite") != args.suite:
                    continue
            yield ln

    results: list[dict[str, Any]] = []
    if args.jobs > 1:
        max_in_flight = args.jobs * 2
        pending = set()
        idx = 0
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            stream = line_stream()
            exhausted = False
            while not exhausted or pending:
                while not exhausted and len(pending) < max_in_flight:
                    try:
                        ln = next(stream)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.add(pool.submit(_verify_line, ln))
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    res = fut.result()
                    results.append(res)
                    idx += 1
                    if idx % 200 == 0:
                        print(f"[{time.monotonic() - t0:6.1f}s] verified {idx} ({res['suite']}:{res['id']})", flush=True)
    else:
        for idx, ln in enumerate(line_stream(), 1):
            res = _verify_line(ln)
            results.append(res)
            if idx % 200 == 0:
                print(f"[{time.monotonic() - t0:6.1f}s] verified {idx} ({res['suite']}:{res['id']})", flush=True)

    require(len(results) >= 1, "no obligations to verify")
    keys = [(r["suite"], r["id"]) for r in results]
    require(len(keys) == len(set(keys)), "duplicate (suite, id) in bundle")

    by_suite: dict[str, dict[str, Any]] = {}
    verified_ids_by_suite: dict[str, set[str]] = {}
    for r in results:
        e = by_suite.setdefault(r["suite"], {"ring": r["ring"], "obligations": 0, "leaves": 0, "slices": 0, "slots": 0, "zeros": 0})
        e["obligations"] += 1
        e["leaves"] += r["leaves"]
        e["slices"] += r["slices"]
        e["slots"] += r["slots"]
        e["zeros"] += r["zeros"]
        verified_ids_by_suite.setdefault(r["suite"], set()).add(r["id"])

    covers_path = args.covers.resolve() if args.covers is not None else (bundle.parent / "exact_covers.json.gz")
    require(covers_path.is_file(), f"covers manifest not found: {covers_path}")
    covers_rep = verify_covers(covers_path, verified_ids_by_suite, args.suite)
    print(f"[covers] PASS ({covers_rep['covers_file']}, pairs={covers_rep['checked_boundary_pairs']}, full_census={covers_rep['full_census_verified']})", flush=True)

    elapsed = round(time.monotonic() - t0, 2)
    report = {
        "status": "ALL_EXACT_BERNSTEIN_OBLIGATIONS_VERIFIED",
        "schema": SCHEMA_VERSION,
        "python": sys.version.split()[0],
        "verifier_sha256": _sha256_file(Path(__file__).resolve()),
        "bundle": bundle.name,
        "bundle_bytes": bundle_bytes,
        "bundle_sha256": bundle_sha256,
        "covers": covers_rep,
        "self_test": st,
        "seconds": elapsed,
        "totals": {
            "obligations": len(results),
            "leaves": sum(r["leaves"] for r in results),
            "slices": sum(r["slices"] for r in results),
            "slots": sum(r["slots"] for r in results),
            "zeros": sum(r["zeros"] for r in results),
        },
        "by_suite": dict(sorted(by_suite.items())),
    }
    if args.output is not None:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"\nPASS: {report['totals']['obligations']} exact obligations, "
        f"{report['totals']['leaves']} leaves, "
        f"{report['totals']['slices']} slices, "
        f"{report['totals']['slots']:,} Bernstein slots verified in {elapsed:.2f}s (zero third-party deps)",
        flush=True,
    )
    for sname, sstats in report["by_suite"].items():
        print(
            f"  {sname:18s} [{sstats['ring']:8s}]: {sstats['obligations']:4d} obls | "
            f"{sstats['leaves']:5d} leaves | {sstats['slots']:11,d} slots",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
