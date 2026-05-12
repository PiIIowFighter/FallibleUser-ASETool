# -*- coding: utf-8 -*-
"""Requirements elicitation interview turns (ReqElicitBench-style data)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tool.integrations.metric_utils import mean, rate_hits
from tool.integrations.rewrite_engine import rewrite_oracle_answer_once
from tool.task_types.base import BaseTaskType, MetricSpec, TaskTypeSpec
from tool.utils import REPO_ROOT


class RequirementsElicitationReqElicitGymTask(BaseTaskType):
    spec = TaskTypeSpec(
        id="requirements_elicitation__reqelicitgym",
        display_name="Requirements elicitation (ReqElicitGym)",
        display_name_en="Requirements elicitation (ReqElicitGym)",
        source_paper="ReqElicitGym / ReqElicitBench",
        source_repo="https://github.com/jdm4pku/ReqElicitBench",
        interaction_unit_name="User reply to each interview question per turn (fallible injection may apply)",
        interaction_unit_name_en="User reply to each interview question per turn (fallible injection may apply)",
        user_answer_field_name="user_response_final",
        supported_error_types=["slot_omission", "specificity_reduction", "referential_ambiguity"],
        metrics=[
            MetricSpec("implicit_requirement_elicitation_rate", "IRE-style elicitation ratio"),
            MetricSpec("tkqr", "Turn-level knowledge quality-related metric from ReqElicit"),
            MetricSpec("esr_clarify_probe", "Clarify / probe effectiveness from action types"),
            MetricSpec("aspect_type_elicitation", "Aspect coverage"),
            MetricSpec("strict_qa_hit", "Strict Q&A completeness per turn"),
        ],
        default_dataset_paths=[
            "tool/datasets/default_test.json",
            "data/test.json",
        ],
        is_supported=True,
        disabled_reason=None,
        settings_model_roles=("interviewer", "judge", "user"),
    )

    def load_items(self, dataset_path: str) -> list[dict[str, Any]]:
        p = Path(dataset_path)
        if not p.is_file():
            p = REPO_ROOT / dataset_path
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        return [data]

    def normalize_item(self, raw_item: dict[str, Any]) -> dict[str, Any]:
        reqs = raw_item.get("Implicit Requirements") or []
        texts = []
        if isinstance(reqs, list):
            for r in reqs:
                if isinstance(r, dict) and r.get("RequirementText"):
                    texts.append(str(r["RequirementText"]))
        first = texts[0] if texts else ""
        return {
            "task_type": self.spec.id,
            "source": "reqelicitation_dataset",
            "task_id": raw_item.get("name") or raw_item.get("task_id") or "unknown_task",
            "initial_user_input": raw_item.get("initial_requirements", ""),
            "system_question": "(multi-turn interviewer; evaluate per-turn in gym)",
            "oracle_user_answer": first,
            "reference_intent": raw_item.get("initial_requirements", ""),
            "required_slots": texts[:8],
            "metadata": {"raw_keys": list(raw_item.keys())},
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
        if target_slots_text:
            rq = [target_slots_text]
        return rewrite_oracle_answer_once(
            error_type=error_type,
            oracle_user_answer=oracle_answer,
            system_question=str(context.get("system_question") or item.get("system_question") or ""),
            required_information=list(rq),
            task_type=self.spec.id,
            conversation_history=conversation_history,
            model_config=model_config,
            prompt_dir=Path(prompt_dir) if prompt_dir else None,
        )

    def compute_metrics(self, turn_results: list[dict[str, Any]]) -> dict[str, Any]:
        rewrite_ok = [bool(t.get("rewrite_ok")) for t in turn_results]
        fall_hit = []
        oracle_hit = []
        for t in turn_results:
            ev = t.get("evaluate") or {}
            fall_hit.append(bool(ev.get("fallible_strict_hit")))
            oracle_hit.append(bool(ev.get("oracle_strict_hit")))
        return {
            "total_items": len(turn_results),
            "rewrite_success_rate": rate_hits(rewrite_ok),
            "strict_answer_hit_rate": rate_hits(fall_hit),
            "oracle_reference_hit_rate": rate_hits(oracle_hit),
            "avg_omitted_slots": mean(
                [len((t.get("evaluate") or {}).get("omitted_or_ambiguous_slots") or []) for t in turn_results]
            ),
        }
