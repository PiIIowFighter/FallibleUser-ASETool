# -*- coding: utf-8 -*-
"""Route run payloads either to ReqElicit Gym runner or integrated single-turn adapters."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal, Tuple

from tool.task_types.registry import resolve_task_registry_entry
from tool.utils import (
    REPO_ROOT,
    build_integration_command,
    build_run_command,
)

RunKind = Literal["reqelicitgym", "integration"]


def prepare_run_commands(
    payload: dict[str, Any],
    *,
    run_script: Path | None = None,
    python: str | None = None,
) -> Tuple[RunKind, list[str]]:
    py = python or sys.executable
    script = run_script if run_script is not None else REPO_ROOT / "run_FallibleUser.python"
    task_type = str(payload.get("task_type") or "requirements_elicitation__reqelicitgym").strip()
    if task_type == "requirements_elicitation__reqelicitgym":
        p2 = dict(payload)
        adapter, _rej_en, _rej_zh = resolve_task_registry_entry(task_type)
        dn = adapter.spec.display_name if adapter else "Requirements elicitation (ReqElicitGym)"
        dn_en = adapter.spec.display_name_en if adapter else "Requirements elicitation (ReqElicitGym)"
        p2["task_type_id"] = task_type
        p2["task_type_display_name"] = dn
        p2["task_type_display_name_en"] = dn_en
        return "reqelicitgym", build_run_command(p2, run_script=script, python=py)
    p3 = dict(payload)
    p3["task_type"] = task_type
    return "integration", build_integration_command(p3, python=py)
