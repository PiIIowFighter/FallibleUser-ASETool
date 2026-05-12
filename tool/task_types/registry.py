# -*- coding: utf-8 -*-
"""Task-type registry singletons."""

from __future__ import annotations

from typing import Any

from tool.task_types.base import BaseTaskType, MetricSpec

from tool.task_types.code_clarification__codeclarqa.adapter import CodeClarificationCodeClarQATask
from tool.task_types.code_requirement_clarification__clarifygpt.adapter import CodeRequirementClarificationClarifyGPTTask
from tool.task_types.requirements_elicitation__reqelicitgym.adapter import RequirementsElicitationReqElicitGymTask

TASK_TYPE_REGISTRY: dict[str, BaseTaskType] = {
    RequirementsElicitationReqElicitGymTask().spec.id: RequirementsElicitationReqElicitGymTask(),
    CodeClarificationCodeClarQATask().spec.id: CodeClarificationCodeClarQATask(),
    CodeRequirementClarificationClarifyGPTTask().spec.id: CodeRequirementClarificationClarifyGPTTask(),
}


def get_task_adapter(task_type_id: str) -> BaseTaskType | None:
    return TASK_TYPE_REGISTRY.get(task_type_id)


TASK_TYPE_IDS: tuple[str, ...] = tuple(TASK_TYPE_REGISTRY.keys())


def resolve_task_registry_entry(
    task_type_id: str,
) -> tuple[BaseTaskType | None, str | None, str | None]:
    """Return (adapter, error_en, error_zh); on success the error strings are None."""
    if not task_type_id:
        return None, "task_type is empty", "task_type is empty"
    a = TASK_TYPE_REGISTRY.get(task_type_id)
    if not a:
        unk = f"Unknown task_type: {task_type_id}"
        return None, unk, unk
    if not a.spec.is_supported:
        en_reason = a.spec.disabled_reason_en or a.spec.disabled_reason or "disabled"
        return (
            a,
            f"Unsupported task_type: {task_type_id}: {en_reason}",
            f"Unsupported task_type: {task_type_id}: {en_reason}",
        )
    return a, None, None


def spec_to_api_dict(adapter: BaseTaskType) -> dict[str, Any]:
    """Fields for Run / Settings UI (no paper titles or repo URLs)."""
    s = adapter.spec
    out: dict[str, Any] = {
        "id": s.id,
        "display_name": s.display_name,
        "display_name_en": s.display_name_en,
        "interaction_unit_name": s.interaction_unit_name,
        "interaction_unit_name_en": s.interaction_unit_name_en,
        "metrics": [{"id": m.id, "description": m.description} for m in s.metrics],
        "default_dataset_paths": list(s.default_dataset_paths),
        "is_supported": s.is_supported,
        "disabled_reason": s.disabled_reason,
        "disabled_reason_en": s.disabled_reason_en,
        "settings_model_roles": list(s.settings_model_roles),
    }
    if s.ui_preset:
        out["ui_preset"] = dict(s.ui_preset)
    return out


__all__ = [
    "TASK_TYPE_REGISTRY",
    "TASK_TYPE_IDS",
    "get_task_adapter",
    "resolve_task_registry_entry",
    "spec_to_api_dict",
    "MetricSpec",
]
