# -*- coding: utf-8 -*-
"""Code clarification Q&A: loads CodeClarQA ``gen_code_*.json`` (``gen_dataset.py`` output) or list samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tool.integrations.codeclarqa_dataset import (
    expand_from_path,
    expand_gen_code_bundle,
    is_gen_code_bundle,
)
from tool.integrations.metric_utils import mean, rate_hits
from tool.integrations.rewrite_engine import rewrite_oracle_answer_once
from tool.task_types.base import BaseTaskType, MetricSpec, TaskTypeSpec
from tool.utils import REPO_ROOT

# Prefer full ``final/gen_code_test.json``; fall back to small hand-written list if missing.
_DEFAULT_PATHS = [
    "tool/datasets/code_clarification__codeclarqa/final/gen_code_test.json",
    "tool/datasets/code_clarification__codeclarqa/final/gen_code_val.json",
    "tool/datasets/code_clarification__codeclarqa/final/gen_code_train.json",
    "tool/datasets/code_clarification__codeclarqa/codeclarqa_sample.json",
    "tool/task_types/code_clarification__codeclarqa/data/codeclarqa_sample.json",
]

_CODECLAR_UI_PRESET: dict[str, Any] = {
    "user_temperature": 0.2,
    "run_blurb_zh": (
        "This task uses CodeClarQA gen_code JSON (src = text + clarification Q/A segments split by '</s>', tgt = reference code) "
        "under tool/datasets/code_clarification__codeclarqa/final/. FallibleUser simulates user answers to clarification questions only; "
        "upstream T5/CodeBLEU codegen evaluation is not run here."
    ),
    "run_blurb_en": (
        "This task uses CodeClarQA gen_code JSON (src = text + clarification Q/A segments split by '</s>', tgt = reference code) "
        "under tool/datasets/code_clarification__codeclarqa/final/. FallibleUser simulates user answers to clarification questions only; "
        "upstream T5/CodeBLEU codegen evaluation is not run here."
    ),
    "default_dataset_hint": "tool/datasets/code_clarification__codeclarqa/final/gen_code_test.json",
    "rewrite_example_note_zh": "Load-example rows are taken from gen_code_train.json in upstream layout.",
    "rewrite_example_note_en": "Load-example rows are taken from gen_code_train.json in upstream layout.",
}


class CodeClarificationCodeClarQATask(BaseTaskType):
    spec = TaskTypeSpec(
        id="code_clarification__codeclarqa",
        display_name="Code clarification Q&A",
        display_name_en="Code clarification Q&A",
        source_paper="Python Code Generation by Asking Clarification Questions (ACL 2023)",
        source_repo="https://github.com/UKPLab/codeclarqa",
        interaction_unit_name="Answer to a clarification question for Python code generation",
        interaction_unit_name_en="Answer to a clarification question for Python code generation",
        user_answer_field_name="clarification_answer",
        supported_error_types=["slot_omission", "specificity_reduction", "referential_ambiguity"],
        metrics=[
            MetricSpec("clarification_answer_completeness_rate", "Strict slot coverage vs oracle"),
            MetricSpec("strict_answer_hit_rate", "Fallible answer still clears strict judge"),
            MetricSpec("omitted_or_ambiguous_slot_rate", "Share of misses"),
        ],
        default_dataset_paths=list(_DEFAULT_PATHS),
        is_supported=True,
        disabled_reason=None,
        settings_model_roles=("user",),
        ui_preset=_CODECLAR_UI_PRESET,
    )

    def load_items(self, dataset_path: str) -> list[dict[str, Any]]:
        p = Path(dataset_path)
        if not p.is_file() and not p.is_dir():
            p = REPO_ROOT / str(dataset_path).replace("\\", "/")
        expanded = expand_from_path(p)
        if expanded is not None:
            return expanded
        if not p.is_file():
            return []
        data = json.loads(p.read_text(encoding="utf-8"))
        if is_gen_code_bundle(data):
            return expand_gen_code_bundle(data, stem=p.stem)
        items = data if isinstance(data, list) else data.get("items") or []
        out: list[dict[str, Any]] = []
        for x in items:
            if isinstance(x, dict):
                out.append(x)
        return out

    def normalize_item(self, raw_item: dict[str, Any]) -> dict[str, Any]:
        cq = raw_item.get("clarifying_question") or raw_item.get("question") or ""
        ora = raw_item.get("oracle_answer") or raw_item.get("gold_answer") or ""
        slots = raw_item.get("required_slots") or raw_item.get("target_slots") or []
        code = raw_item.get("code_context") or raw_item.get("code") or ""
        nl = (
            raw_item.get("nl_user_intent")
            or raw_item.get("initial_nl")
            or raw_item.get("text")
            or ""
        )
        up = raw_item.get("_upstream")
        if not isinstance(up, dict):
            up = {}
        prefix = str(up.get("codeclarqa_src_prefix") or "").strip()
        if prefix:
            initial = prefix
        elif nl and code:
            initial = f"{str(nl).strip()}\n\n{str(code).strip()}"
        else:
            initial = str(code or nl or "").strip()
        ref_code = str(raw_item.get("reference_code") or up.get("reference_code") or "").strip()
        meta: dict[str, Any] = {
            "raw_item_keys": list(raw_item.keys()),
            "codeclarqa_conversation_prefix": prefix or initial,
            "reference_code": ref_code,
            "text": str(nl or "").strip(),
            "clarq_type": str(up.get("clarq_type", "")).strip(),
            "clarq_keyword": str(up.get("clarq_keyword", "")).strip(),
            "codeclarqa_src_full": str(up.get("codeclarqa_src_full", "")).strip(),
        }
        return {
            "task_type": self.spec.id,
            "source": "codeclarqa",
            "task_id": str(raw_item.get("task_id") or raw_item.get("id") or "na"),
            "initial_user_input": initial,
            "system_question": cq,
            "oracle_user_answer": ora,
            "reference_intent": str(raw_item.get("intent") or (str(nl)[:2000] if nl else "")),
            "required_slots": list(slots) if isinstance(slots, list) else [str(slots)],
            "metadata": meta,
        }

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
        item = context.get("item") or {}
        rq = item.get("required_slots") or []
        return rewrite_oracle_answer_once(
            error_type=error_type,
            oracle_user_answer=oracle_answer,
            system_question=str(item.get("system_question", "")),
            required_information=list(rq),
            task_type=self.spec.id,
            conversation_history=conversation_history,
            model_config=model_config,
            prompt_dir=Path(prompt_dir) if prompt_dir else None,
        )

    def compute_metrics(self, turn_results: list[dict[str, Any]]) -> dict[str, Any]:
        rewrite_ok = [bool(t.get("rewrite_ok")) for t in turn_results]
        fall_hit = [bool((t.get("evaluate") or {}).get("fallible_strict_hit")) for t in turn_results]
        miss_len = [len((t.get("evaluate") or {}).get("omitted_or_ambiguous_slots") or []) for t in turn_results]
        return {
            "total_items": len(turn_results),
            "rewrite_success_rate": rate_hits(rewrite_ok),
            "strict_answer_hit_rate": rate_hits(fall_hit),
            "clarification_answer_completeness_rate": rate_hits(fall_hit),
            "omitted_or_ambiguous_slot_rate": mean([float(x > 0) for x in miss_len]),
        }
