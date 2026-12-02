"""Exact rational parameter domain specifications for the cusp-collar domains.

Covers both:
  - Symmetric cusp-collar domains D_14, D_15, D_16, D_18 (a, b, c in [alo, 4])
  - Type-B block domains D_10, D_11, D_12, D_13 (a in A_p, b, c in [BLO(p), 4])
"""
from __future__ import annotations

from fractions import Fraction as F
from typing import Any

SYMMETRIC_DOMAINS: dict[int, dict[str, Any]] = {
    14: dict(
        alo=F(19, 5), ahi=F(4), klo=F(1), khi=F(29, 25), ulo=F(-67, 100), uhi=F(-1, 2),
        ylow=(F(853, 1000), F(7, 6), F(79, 50), F(16, 15)),
        margin_hi=F(1, 200), margin_lo=F(1, 10), na=8, nk=4,
        y0_min=F(3, 50), y1_min=F(3, 10),
    ),
    15: dict(
        alo=F(153, 40), ahi=F(4), klo=F(1), khi=F(28, 25), ulo=F(-16, 25), uhi=F(-1, 2),
        ylow=(F(43, 50), F(38, 25), F(161, 100), F(27, 25)),
        margin_hi=F(1, 100), margin_lo=F(1, 10), na=4, nk=4,
        y0_min=F(7, 50), y1_min=F(8, 25),
    ),
    16: dict(
        alo=F(96, 25), ahi=F(4), klo=F(1), khi=F(11, 10), ulo=F(-31, 50), uhi=F(-1, 2),
        ylow=(F(69, 80), F(17, 10), F(27, 16), F(10, 9)),
        margin_hi=F(3, 200), margin_lo=F(1, 10), na=4, nk=4,
        y0_min=F(19, 100), y1_min=F(17, 50),
    ),
    18: dict(
        alo=F(31, 8), ahi=F(4), klo=F(1), khi=F(11, 10), ulo=F(-3, 5), uhi=F(-1, 2),
        ylow=(F(43, 50), F(7, 4), F(7, 4), F(8, 7)),
        margin_hi=F(3, 100), margin_lo=F(1, 10), na=4, nk=4,
        y0_min=F(3, 10), y1_min=F(9, 20),
    ),
}

TYPE_B_ORDERS = (10, 11, 12, 13)
QMIN = {10: 26, 11: 18, 12: 15, 13: 14}
A_P = {
    10: (F(14819, 4096), F(14820, 4096)),
    11: (F(15083, 4096), F(15084, 4096)),
    12: (F(15286, 4096), F(15287, 4096)),
    13: (F(15445, 4096), F(15446, 4096)),
}
BLO = {10: F(394, 100), 11: F(3879, 1000), 12: F(3827, 1000), 13: F(3801, 1000)}
KMAX = {10: F(253, 250), 11: F(511, 500), 12: F(257, 250), 13: F(129, 125)}
TYPE_B_ULO, TYPE_B_UHI = F(-67, 100), F(-1, 2)
QC = {
    10: ("887/8192", "-397/256", "265/256", "155/512", "-129/256", "11/32"),
    11: ("115/512", "-411/256", "547/512", "37/128", "-121/256", "39/128"),
    12: ("81/256", "-421/256", "139/128", "139/512", "-223/512", "71/256"),
    13: ("3187/8192", "-857/512", "561/512", "33/128", "-209/512", "133/512"),
}


def Qp(p: int, b: F, c: F) -> F:
    """Lower outer-region quadratic Q_p(4 - b, 4 - c) on the Type-B block."""
    q = [F(x) for x in QC[p]]
    be, ga = 4 - b, 4 - c
    return q[0] + q[1] * be + q[2] * ga + q[3] * be * be + q[4] * be * ga + q[5] * ga * ga


def Qp_grad_box(p: int, b0: F, b1: F, c0: F, c1: F) -> tuple[tuple[F, F], tuple[F, F]]:
    """Exact rational gradient enclosure (dQ/db, dQ/dc) on [b0, b1] x [c0, c1]."""
    q = [F(x) for x in QC[p]]
    be = (4 - b1, 4 - b0)
    ga = (4 - c1, 4 - c0)

    def aff(k0: F, kb: F, kg: F) -> tuple[F, F]:
        lo = k0 + min(kb * be[0], kb * be[1]) + min(kg * ga[0], kg * ga[1])
        hi = k0 + max(kb * be[0], kb * be[1]) + max(kg * ga[0], kg * ga[1])
        return lo, hi

    dbe = aff(q[1], 2 * q[3], q[4])
    dga = aff(q[2], q[4], 2 * q[5])
    return (-dbe[1], -dbe[0]), (-dga[1], -dga[0])
