# -*- coding: utf-8 -*-
"""
ClarifyGPT-style requirement clarification: pipeline JSONL + legacy prompt_items.json.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from tool.integrations.metric_utils import mean, rate_hits
from tool.integrations.rewrite_engine import rewrite_oracle_answer_once
from tool.task_types.base import BaseTaskType, MetricSpec, TaskTypeSpec
from tool.utils import REPO_ROOT

_DATA_REL_LEGACY = "tool/task_types/code_requirement_clarification__clarifygpt/data/clarifygpt_prompt_items.json"
_PIPELINE_REL = "tool/datasets/code_requirement_clarification__clarifygpt/clarifygpt_mbpp_pipeline.jsonl"
_DEFAULT_PATHS = [
    _PIPELINE_REL,
    "tool/datasets/code_requirement_clarification__clarifygpt/clarifygpt_prompt_items.json",
    _DATA_REL_LEGACY,
]

_NR_PREFIX = re.compile(r"^\d+\.\s+")

_PIPELINE_SNAPSHOT_CACHE: dict[str, dict[str, Any]] | None = None


def _pipeline_snapshots_by_task_id() -> dict[str, dict[str, Any]]:
    """Cache bundled ``clarifygpt_mbpp_pipeline.jsonl`` keyed by ``task_id``."""
    global _PIPELINE_SNAPSHOT_CACHE
    if _PIPELINE_SNAPSHOT_CACHE is not None:
        return _PIPELINE_SNAPSHOT_CACHE
    out: dict[str, dict[str, Any]] = {}
    path = REPO_ROOT / Path(_PIPELINE_REL)
    if path.is_file():
        for row in _load_jsonl(path):
            tid = str(row.get("task_id") or "").strip()
            if tid:
                out[tid] = row
    _PIPELINE_SNAPSHOT_CACHE = out
    return out


_CLAR_UI_PRESET: dict[str, Any] = {
    "user_temperature": 0.2,
    "interviewer_temperature": 0.0,
    "run_blurb_zh": (
        "Full ClarifyGPT-style MBPP slice: needcq → askcq → answercq (Fallible injection on user answers) → refine docstring → synthesize code. "
        "When no custom MBPP jsonl is set, `mbpp_source_demo.jsonl` backs MBPP execution. "
        "Bundled runnable data: clarifygpt_mbpp_pipeline.jsonl — do not pick mbpp_source_demo.jsonl as the run dataset (it is alignment-only; if selected, rows are auto-mapped by task_id to the pipeline snapshot)."
    ),
    "run_blurb_en": (
        "Full ClarifyGPT-style MBPP slice: needcq → askcq → answercq (Fallible injection on user answers) → refine docstring → synthesize code. "
        "When no custom MBPP jsonl is set, `mbpp_source_demo.jsonl` backs MBPP execution. "
        "Bundled runnable data: clarifygpt_mbpp_pipeline.jsonl — do not pick mbpp_source_demo.jsonl as the run dataset (it is alignment-only; if selected, rows are auto-mapped by task_id to the pipeline snapshot)."
    ),
    "default_dataset_hint": _PIPELINE_REL,
    "advanced_keys_zh": (
        "ClarifyGPT: inference three_shot; regenerate-askcq issues one Interviewer LLM call; mbpp-source-jsonl path; exec timeout (s)."
    ),
    "advanced_keys_en": (
        "ClarifyGPT: inference three_shot; regenerate-askcq issues one Interviewer LLM call; mbpp-source-jsonl path; exec timeout (s)."
    ),
}


def _bundled_legacy_items() -> list[dict[str, Any]]:
    p = REPO_ROOT / _DATA_REL_LEGACY.replace("/", os.sep)
    if p.is_file():
        blob = json.loads(p.read_text(encoding="utf-8"))
        return [x for x in blob if isinstance(x, dict)] if isinstance(blob, list) else []
    return []


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        o = json.loads(ln)
        if isinstance(o, dict):
            out.append(o)
    return out


def _legacy_to_pipeline(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("prompt") and row.get("candidate_codes"):
        return row
    init = str(row.get("initial_user_input") or "").strip()
    tid = row.get("task_id") or "legacy_item"
    sq = str(row.get("system_question") or "")
    ora = str(row.get("oracle_user_answer") or "")

    cands_default: dict[str, list[str]] = {
        "mbpp_merge_dictionaries_three": [
            "def merge_dictionaries_three(dict1,dict2, dict3):\n    merged_dict = ct.ChainMap(dict1, dict2, dict3)\n    return dict(merged_dict)",
            "def merge_dictionaries_three(dict1,dict2, dict3):\n    return ct.ChainMap(dict1, dict2, dict3)",
            "def merge_dictionaries_three(dict1, dict2, dict3):\n    return {**dict1, **dict2, **dict3}",
        ],
        "mbpp_lateral_surface": [
            "def lateralsuface_cylinder(r,h):\n    return 2 * 3.1415 * r * h",
            "import math\ndef lateralsuface_cylinder(r,h):\n    return 2 * math.pi * r * h",
        ],
    }
    cands = cands_default.get(str(tid), [])

    if "### Clarifying Questions" not in sq and "Clarifying questions" not in sq:
        cq_lines = sq
    else:
        cq_lines = sq.split(":", 1)[-1].strip()

    analysis = "### Analysis:\nShort analysis derived from ambiguous candidate solutions versus the underspecified MBPP stub.\n"
    askcq_frozen = f"{analysis}\n### Clarifying Questions:\n{cq_lines.strip()}"

    q_lines = [ln.strip() for ln in cq_lines.split("\n") if _NR_PREFIX.match(ln.strip())]
    n_q = max(1, len(q_lines))
    ora_lines = ora.split(". ")
    bullets: list[str] = []
    for i in range(n_q):
        if i < len(ora_lines) and ora_lines[i].strip():
            chunk = ora_lines[i].strip()
            if not chunk.endswith("."):
                chunk += "."
            bullets.append(chunk)
        else:
            bullets.append(ora.strip() or ".")

    ans_body = "\n".join(f"{i + 1}. {bullets[i]}" for i in range(n_q))
    oracle_ans = f"### Answers\n{ans_body}"

    entry = ""
    ep_m = re.search(r"^def\s+(\w+)\s*\(", init, re.M)
    if ep_m:
        entry = ep_m.group(1)

    out = {
        **row,
        "task_type": row.get("task_type") or "code_requirement_clarification__clarifygpt",
        "prompt": init,
        "initial_user_input": init,
        "entry_point": row.get("entry_point") or entry,
        "candidate_codes": row.get("candidate_codes") or cands,
        "askcq_frozen": row.get("askcq_frozen") or askcq_frozen,
        "oracle_answercq_raw": row.get("oracle_answercq_raw") or oracle_ans,
    }
    return out


class CodeRequirementClarificationClarifyGPTTask(BaseTaskType):
    spec = TaskTypeSpec(
        id="code_requirement_clarification__clarifygpt",
        display_name="Code requirement clarification",
        display_name_en="Code requirement clarification",
        source_paper="ClarifyGPT",
        source_repo="https://github.com/ClarifyGPT/ClarifyGPT",
        interaction_unit_name="User reply to clarifying questions about ambiguous requirements",
        interaction_unit_name_en="User reply to clarifying questions about ambiguous requirements",
        user_answer_field_name="clarification_answer",
        supported_error_types=["slot_omission", "specificity_reduction", "referential_ambiguity"],
        metrics=[
            MetricSpec("rewrite_success_rate", "LLM rewrite produced non-empty answer"),
            MetricSpec("ambiguity_resolution_preserved_rate", "Strict completeness after ambiguity"),
            MetricSpec("strict_clarification_hit_rate", "Strict slot hit on fallible answers"),
        ],
        default_dataset_paths=list(_DEFAULT_PATHS),
        is_supported=True,
        disabled_reason=None,
        settings_model_roles=("interviewer", "user"),
        ui_preset=_CLAR_UI_PRESET,
    )

    def load_items(self, dataset_path: str) -> list[dict[str, Any]]:
        candidates = [Path(dataset_path), REPO_ROOT / str(dataset_path).replace("\\", "/")]
        for cand in candidates:
            if not cand.is_file():
                continue
            if cand.suffix == ".jsonl":
                return _load_jsonl(cand)
            if cand.suffix == ".json":
                blob = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(blob, list):
                    return [x for x in blob if isinstance(x, dict)]
                if isinstance(blob.get("items"), list):
                    return [x for x in blob["items"] if isinstance(x, dict)]
        items = _bundled_legacy_items()
        return items if items else []

    def normalize_item(self, raw_item: dict[str, Any]) -> dict[str, Any]:
        raw = dict(raw_item)
        # ``mbpp_source_demo.jsonl`` is MBPP-eval alignment rows (prompt+test+entry_point only).
        # If used as CLI/GUI dataset by mistake, substitute the bundled runnable pipeline snapshot.
        if (
            isinstance(raw.get("test"), str)
            and raw.get("entry_point")
            and isinstance(raw.get("prompt"), str)
            and not raw.get("candidate_codes")
        ):
            tid = str(raw.get("task_id") or "").strip()
            snap = _pipeline_snapshots_by_task_id().get(tid)
            if snap:
                raw = dict(snap)
            elif tid:
                raise ValueError(
                    "This row looks like an MBPP-source jsonl (has test + entry_point, no candidate_codes) "
                    f"but task_id={tid!r} is missing from the bundled clarifygpt_mbpp_pipeline snapshot. "
                    "Use clarifygpt_mbpp_pipeline.jsonl as the ClarifyGPT dataset; reserve mbpp_source_demo.jsonl for the MBPP source field (or the default)."
                )
        return _legacy_to_pipeline(raw)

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
        return rewrite_oracle_answer_once(
            error_type=error_type,
            oracle_user_answer=oracle_answer,
            system_question=str(item.get("system_question", "")),
            required_information=list(item.get("required_slots") or []),
            task_type=self.spec.id,
            conversation_history=conversation_history,
            model_config=model_config,
            prompt_dir=Path(prompt_dir) if prompt_dir else None,
        )

    def compute_metrics(self, turn_results: list[dict[str, Any]]) -> dict[str, Any]:
        rewrite_ok = [bool(t.get("rewrite_ok")) for t in turn_results]
        fall_hit = [bool((t.get("evaluate") or {}).get("fallible_strict_hit")) for t in turn_results]
        exec_vals = []
        for t in turn_results:
            tr = (t.get("clarifygpt_trace") or {}) if isinstance(t.get("clarifygpt_trace"), dict) else {}
            ep = tr.get("eval_passed")
            if ep is None:
                continue
            exec_vals.append(bool(ep))
        out: dict[str, Any] = {
            "total_items": len(turn_results),
            "rewrite_success_rate": rate_hits(rewrite_ok),
            "ambiguity_resolution_preserved_rate": rate_hits(fall_hit),
            "strict_clarification_hit_rate": rate_hits(fall_hit),
            "avg_omitted_slots": mean(
                [len((t.get("evaluate") or {}).get("omitted_or_ambiguous_slots") or []) for t in turn_results]
            ),
        }
        if exec_vals:
            out["mbpp_execution_pass_rate"] = rate_hits(exec_vals)
        return out


__all__ = ["CodeRequirementClarificationClarifyGPTTask"]
