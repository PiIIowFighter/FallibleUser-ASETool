# -*- coding: utf-8 -*-
"""Thin helpers for aggregated evaluation metrics."""

from __future__ import annotations

from typing import Sequence


def mean(xs: Sequence[float]) -> float | None:
    if not xs:
        return None
    return sum(xs) / len(xs)


def rate_hits(hits: Sequence[bool]) -> float | None:
    if not hits:
        return None
    return sum(1 for h in hits if h) / len(hits)
