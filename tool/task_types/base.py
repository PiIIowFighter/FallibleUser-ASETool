# -*- coding: utf-8 -*-
"""Task-type base types and adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MetricSpec:
    """Metric identifier shown in APIs and Metrics UI."""

    id: str
    description: str


@dataclass
class TaskTypeSpec:
    id: str
    display_name: str
    display_name_en: str
    source_paper: str
    source_repo: str | None
    interaction_unit_name: str
    interaction_unit_name_en: str
    user_answer_field_name: str
    supported_error_types: list[str]
    metrics: list[MetricSpec]
    default_dataset_paths: list[str] = field(default_factory=list)
    is_supported: bool = True
    disabled_reason: str | None = None
    disabled_reason_en: str | None = None
    #: Roles that have distinct model (and matched temperature) fields in the GUI/API.
    #: "interviewer" -> model, "judge" -> judge_model, "user" -> user_model.
    settings_model_roles: tuple[str, ...] = ("user",)
    #: Optional Run / Rewrite hints and defaults for one task type (API + UI).
    ui_preset: dict[str, Any] | None = None


class BaseTaskType(ABC):
    """Contract for task type adapters (see root README.md)."""

    spec: TaskTypeSpec

    @abstractmethod
    def load_items(self, dataset_path: str) -> list[dict[str, Any]]:
        """Raw items from dataset file(s)."""

    @abstractmethod
    def normalize_item(self, raw_item: dict[str, Any]) -> dict[str, Any]:
        """Produce normalized unified record."""

    def build_oracle_answer_context(self, item: dict[str, Any], turn: dict[str, Any] | None = None) -> dict[str, Any]:
        """Optional richer context bundle for rewriting / judging."""
        return {
            "item": item,
            "turn": turn,
            "conversation_history": (turn or {}).get("conversation_history", ""),
            "system_question": item.get("system_question", ""),
            "oracle_user_answer": item.get("oracle_user_answer", ""),
            "required_slots": item.get("required_slots") or [],
        }

    @abstractmethod
    def rewrite_user_answer(
        self,
        oracle_answer: str,
        error_type: str,
        context: dict[str, Any],
        model_config: dict[str, Any],
        *,
        conversation_history: str = "",
        target_slots_text: str = "",
        prompt_dir: str | None = None,
    ) -> dict[str, Any]:
        """LLM-backed unclear rewrite."""

    def evaluate_turn(
        self,
        original_answer: str,
        fallible_answer: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Per-unit evaluation (strict defaults in integrations.strict_user_answer_judge)."""
        from tool.integrations.strict_user_answer_judge import StrictUserAnswerJudge

        item = context.get("item") or {}
        judge = StrictUserAnswerJudge()
        oracle_hit, _omit = judge.strict_hit_slots(original_answer, item.get("required_slots") or [])
        fall_hit, omit = judge.strict_hit_slots(fallible_answer, item.get("required_slots") or [])
        return {
            "oracle_strict_hit": oracle_hit,
            "fallible_strict_hit": fall_hit,
            "omitted_or_ambiguous_slots": omit,
            "strict_note": judge.explain_miss(fallible_answer, item.get("required_slots") or []),
        }

    @abstractmethod
    def compute_metrics(self, turn_results: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate metrics for overall_evaluation."""

    def resolve_default_dataset(self) -> Path | None:
        """First existing path under repo root from spec.default_dataset_paths."""
        from tool.utils import REPO_ROOT

        for rel in self.spec.default_dataset_paths:
            p = REPO_ROOT / rel.replace("\\", "/")
            if p.is_file():
                return p
        return None
