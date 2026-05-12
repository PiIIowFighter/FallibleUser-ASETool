# -*- coding: utf-8 -*-
"""Infer informational slots from oracle / question text (ReqElicitGym split heuristic)."""

from __future__ import annotations

import re


def _rough_requirement_parts_from_text(text: str) -> list[str]:
    """Mirror rough_requirement_parts_for_split_check on plain requirement text only."""
    t = (text or "").strip()
    if not t:
        return []
    parts = re.split(r",|;|\s+and\s+", t, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]


def infer_required_slots_for_rewrite(oracle_user_answer: str, system_question: str = "") -> list[str]:
    """
    Split oracle (and if needed, system question or their merge) into slot-like fragments.
    If nothing splittable, return [full oracle] when non-empty, else [].
    """
    o = (oracle_user_answer or "").strip()
    q = (system_question or "").strip()

    parts = _rough_requirement_parts_from_text(o)
    if len(parts) >= 2:
        return parts

    q_parts = _rough_requirement_parts_from_text(q)
    if len(q_parts) >= 2:
        return q_parts

    merged = " ".join(x for x in (o, q) if x)
    merged_parts = _rough_requirement_parts_from_text(merged)
    if len(merged_parts) >= 2:
        return merged_parts

    if o:
        return [o]
    return []
