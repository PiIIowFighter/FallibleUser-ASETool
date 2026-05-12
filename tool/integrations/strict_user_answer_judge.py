# -*- coding: utf-8 -*-
"""Strict textual completeness versus oracle-style required information slots."""

from __future__ import annotations

import re
from typing import Sequence


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


class StrictUserAnswerJudge:
    """
    Lightweight strict judge aligned with error-type definitions in root README.md:
    all required_slots must appear as substrings after normalization unless empty list
    (= no slot enforcement, then accept non-empty answers only).
    """

    def explain_miss(self, answer: str, required_slots: Sequence[str]) -> str:
        ans = _normalize_text(answer)
        if not ans:
            return "Empty answer cannot satisfy strict completeness."
        missing = self.missing_slots(answer, required_slots)
        if not missing:
            return "All required informational slots appear present."
        return "Strict miss: the following slots are not adequately surfaced: " + ", ".join(
            repr(m[:80]) for m in missing[:12]
        )

    def missing_slots(self, answer: str, required_slots: Sequence[str]) -> list[str]:
        out: list[str] = []
        ans = _normalize_text(answer)
        for slot in required_slots:
            needle = _normalize_text(str(slot))
            if not needle:
                continue
            if needle not in ans:
                out.append(str(slot))
        return out

    def strict_hit_slots(self, answer: str, required_slots: Sequence[str]) -> tuple[bool, list[str]]:
        ans = _normalize_text(answer)
        if not ans:
            return False, []
        if not required_slots:
            return True, []
        miss = self.missing_slots(answer, required_slots)
        return len(miss) == 0, miss


ERROR_TYPE_DEFINITIONS: dict[str, str] = {
    "slot_omission": (
        "User omits at least one key slot/constraint so the answer cannot fully satisfy the system question."
    ),
    "specificity_reduction": (
        "Slots remain but concrete, verifiable values become vague; exact original values are not recoverable."
    ),
    "referential_ambiguity": (
        "Explicit objects/entities are replaced by vague pointers; the referent is unclear without follow-up."
    ),
}
