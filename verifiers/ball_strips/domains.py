"""Exact rational quadratic Q_p(beta, gamma), Type A/coverage tables, and verification guard
for p in {10, 11, 12, 13}.
"""
from __future__ import annotations

from fractions import Fraction as F


def require(ok: bool, message: str = "verification check failed") -> None:
    """Unconditional proof-assertion guard (never disabled under python -O)."""
    if not ok:
        raise RuntimeError(message)

N_A = {
    10: {10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 16, 16: 17, 17: 19, 18: 21, 19: 24,
         20: 27, 21: 31, 22: 36, 23: 44, 24: 59, 25: 113},
    11: {11: 12, 12: 14, 13: 16, 14: 19, 15: 23, 16: 31, 17: 49},
    12: {12: 17, 13: 22, 14: 33},
    13: {13: 40},
}

N_C = {
    10: {10: 10, 11: 11, 12: 12, 13: 13, 14: 15, 15: 17, 16: 18, 17: 21, 18: 23, 19: 27,
         20: 31, 21: 38, 22: 49, 23: 79},
    11: {11: 13, 12: 15, 13: 18, 14: 22, 15: 30, 16: 53},
    12: {12: 20, 13: 30},
    13: {},
}

Q = {
    10: (F(887, 8192), F(-397, 256), F(265, 256), F(155, 512), F(-129, 256), F(11, 32)),
    11: (F(115, 512), F(-411, 256), F(547, 512), F(37, 128), F(-121, 256), F(39, 128)),
    12: (F(81, 256), F(-421, 256), F(139, 128), F(139, 512), F(-223, 512), F(71, 256)),
    13: (F(3187, 8192), F(-857, 512), F(561, 512), F(33, 128), F(-209, 512), F(133, 512)),
}
