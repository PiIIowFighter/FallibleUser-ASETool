# -*- coding: utf-8 -*-
"""On-disk GUI config under tool/gui_config/run/<task_type_id>/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tool.utils import REPO_ROOT

GUI_CONFIG_RUN_ROOT = REPO_ROOT / "tool" / "gui_config" / "run"

_CREDENTIALS_FILENAME = "credentials.json"
_ADVANCED_FILENAME = "advanced.json"

# Roles that may appear in credentials.json
KNOWN_ROLES = ("interviewer", "judge", "user")


def _sanitize_task_type_id(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        raise ValueError("task_type_id is empty")
    if ".." in s or "/" in s or "\\" in s:
        raise ValueError("invalid task_type_id")
    if not re.match(r"^[a-zA-Z0-9_]+$", s):
        raise ValueError("task_type_id must be alphanumeric plus underscores")
    return s


def task_gui_config_dir(task_type_id: str) -> Path:
    """Absolute directory for one task type's saved GUI config."""
    tid = _sanitize_task_type_id(task_type_id)
    return GUI_CONFIG_RUN_ROOT / tid


def default_credentials_skeleton(roles: list[str]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for r in roles:
        if r in KNOWN_ROLES:
            out[r] = {"api_key": "", "base_url": "", "model": ""}
    return out


def default_advanced() -> dict[str, Any]:
    return {
        "max_steps": 20,
        "seed": 42,
        "fallible_seed": 42,
        "temperature": 0.0,
        "judge_temperature": 0.0,
        "user_temperature": 0.2,
        "max_tokens": 1024,
        "timeout": 120.0,
        "clarifygpt_inference_type": "three_shot",
        "interviewer_temperature": 0.0,
        "interviewer_max_tokens": 2048,
        "regenerate_askcq": False,
        "oracle_from_llm": False,
        "no_synthesize": False,
        "mbpp_source_jsonl": "",
        "mbpp_predict_jsonl": "",
        "exec_timeout": 0.1,
        "codeclarqa_codegen_eval": True,
        "codeclarqa_predictions": "",
    }


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def mask_credentials_for_response(creds: dict[str, Any]) -> dict[str, Any]:
    """Return a copy safe to JSON to browser (no raw api_key)."""
    out: dict[str, Any] = {}
    if not isinstance(creds, dict):
        return out
    for role, block in creds.items():
        if role not in KNOWN_ROLES:
            continue
        if not isinstance(block, dict):
            continue
        key = (block.get("api_key") or "").strip()
        out[role] = {
            "base_url": (block.get("base_url") or "").strip(),
            "model": (block.get("model") or "").strip(),
            "has_api_key": bool(key),
        }
    return out


def load_run_gui_config(task_type_id: str, roles: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load credentials + advanced from disk; merge defaults for missing keys."""
    d = task_gui_config_dir(task_type_id)
    creds_raw = _read_json(d / _CREDENTIALS_FILENAME)
    adv = _read_json(d / _ADVANCED_FILENAME)
    skele = default_credentials_skeleton(roles)
    merged_creds: dict[str, Any] = {}
    for role in skele:
        block = creds_raw.get(role) if isinstance(creds_raw.get(role), dict) else {}
        merged_creds[role] = {
            "api_key": (block.get("api_key") or "") if isinstance(block, dict) else "",
            "base_url": (block.get("base_url") or "") if isinstance(block, dict) else "",
            "model": (block.get("model") or "") if isinstance(block, dict) else "",
        }
    base = default_advanced()
    bool_keys = {
        "regenerate_askcq",
        "oracle_from_llm",
        "no_synthesize",
        "codeclarqa_codegen_eval",
    }
    str_keys = {
        "clarifygpt_inference_type",
        "mbpp_source_jsonl",
        "mbpp_predict_jsonl",
        "codeclarqa_predictions",
    }
    for k in base:
        if k not in adv:
            continue
        v = adv[k]
        if k in (
            "max_steps",
            "seed",
            "fallible_seed",
            "max_tokens",
            "interviewer_max_tokens",
        ):
            try:
                base[k] = int(v)
            except (TypeError, ValueError):
                pass
        elif k in (
            "temperature",
            "judge_temperature",
            "user_temperature",
            "timeout",
            "exec_timeout",
        ):
            try:
                base[k] = float(v)
            except (TypeError, ValueError):
                pass
        elif k in bool_keys:
            base[k] = bool(v)
        elif k in str_keys:
            base[k] = str(v or "").strip()
    raw_adv = adv if isinstance(adv, dict) else {}
    if "fallible_seed" not in raw_adv:
        base["fallible_seed"] = base["seed"]
    return merged_creds, base


def save_run_gui_config(
    task_type_id: str,
    *,
    credentials: dict[str, Any],
    advanced: dict[str, Any],
    roles: list[str],
) -> None:
    """Write credentials.json and advanced.json."""
    d = task_gui_config_dir(task_type_id)
    d.mkdir(parents=True, exist_ok=True)
    allowed = set(roles) & set(KNOWN_ROLES)
    out_cred: dict[str, Any] = {}
    if isinstance(credentials, dict):
        for role in allowed:
            block = credentials.get(role)
            if not isinstance(block, dict):
                block = {}
            out_cred[role] = {
                "api_key": str(block.get("api_key") or "").strip(),
                "base_url": str(block.get("base_url") or "").strip(),
                "model": str(block.get("model") or "").strip(),
            }
    adv_out = default_advanced().copy()
    if isinstance(advanced, dict):
        bool_sv = {
            "regenerate_askcq",
            "oracle_from_llm",
            "no_synthesize",
            "codeclarqa_codegen_eval",
        }
        str_sv = {
            "clarifygpt_inference_type",
            "mbpp_source_jsonl",
            "mbpp_predict_jsonl",
            "codeclarqa_predictions",
        }
        for k in adv_out:
            if k in advanced and advanced[k] is not None:
                v = advanced[k]
                if k in (
                    "max_steps",
                    "seed",
                    "fallible_seed",
                    "max_tokens",
                    "interviewer_max_tokens",
                ):
                    try:
                        adv_out[k] = int(v)
                    except (TypeError, ValueError):
                        pass
                elif k in (
                    "temperature",
                    "judge_temperature",
                    "user_temperature",
                    "timeout",
                    "exec_timeout",
                ):
                    try:
                        adv_out[k] = float(v)
                    except (TypeError, ValueError):
                        pass
                elif k in bool_sv:
                    adv_out[k] = bool(v)
                elif k in str_sv:
                    adv_out[k] = str(v or "").strip()
    (d / _CREDENTIALS_FILENAME).write_text(
        json.dumps(out_cred, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (d / _ADVANCED_FILENAME).write_text(
        json.dumps(adv_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


__all__ = [
    "GUI_CONFIG_RUN_ROOT",
    "KNOWN_ROLES",
    "default_advanced",
    "default_credentials_skeleton",
    "load_run_gui_config",
    "mask_credentials_for_response",
    "save_run_gui_config",
    "task_gui_config_dir",
]
