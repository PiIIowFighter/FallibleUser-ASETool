# -*- coding: utf-8 -*-
"""Shared helpers for FallibleUser local tool (CLI + GUI)."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# FallibleUser repo root = parent of tool/
REPO_ROOT = Path(__file__).resolve().parent.parent

# GUI-managed datasets: uploads go to tool/datasets/<task_type_dir>/
TOOL_DATASETS_DIR = REPO_ROOT / "tool" / "datasets"

# Local tool run results: metrics / conversation / cases / jobs per task_type folder
TOOL_OUTPUT_ROOT = REPO_ROOT / "tool" / "output"
SHOWCASE_TASK_TYPE_DIR = "showcase__unclear_rewrites"


def task_tool_output_dir(task_type_id: str) -> Path:
    """Per-task sandbox under tool/output/<task_type_id>/."""
    tid = (task_type_id or "").strip()
    if not tid:
        raise ValueError("task_type_id is required for tool output paths")
    return TOOL_OUTPUT_ROOT / tid


def metrics_dir_for_task(task_type_id: str) -> Path:
    return task_tool_output_dir(task_type_id) / "metrics"


def conversation_dir_for_task(task_type_id: str) -> Path:
    return task_tool_output_dir(task_type_id) / "conversation"


def cases_dir_for_task(task_type_id: str) -> Path:
    return task_tool_output_dir(task_type_id) / "cases"


def jobs_dir_for_task(task_type_id: str) -> Path:
    return task_tool_output_dir(task_type_id) / "jobs"


def iter_tool_output_task_dirs() -> List[Path]:
    """First-level directories under TOOL_OUTPUT_ROOT (each named by task_type folder)."""
    if not TOOL_OUTPUT_ROOT.is_dir():
        return []
    out = [p for p in TOOL_OUTPUT_ROOT.iterdir() if p.is_dir() and not p.name.startswith(".")]
    out.sort(key=lambda x: x.name)
    return out


def list_all_tool_metrics_files() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for td in iter_tool_output_task_dirs():
        rows.extend(list_files_with_meta(td / "metrics", "*.json"))
    rows.sort(key=lambda x: x["mtime"], reverse=True)
    return rows


def list_all_tool_conversation_files() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for td in iter_tool_output_task_dirs():
        rows.extend(list_files_with_meta(td / "conversation", "*.json"))
    rows.sort(key=lambda x: x["mtime"], reverse=True)
    return rows


def list_all_tool_cases_files() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for td in iter_tool_output_task_dirs():
        d = td / "cases"
        if not d.is_dir():
            continue
        for row in list_files_with_meta(d, "*.jsonl"):
            row2 = dict(row)
            row2.setdefault("task_type", td.name)
            rows.append(row2)
    rows.sort(key=lambda x: x["mtime"], reverse=True)
    return rows


def newest_under_tool_metrics(pattern: str = "*.json") -> Optional[Path]:
    best: Optional[Path] = None
    best_t = 0.0
    for td in iter_tool_output_task_dirs():
        p = newest_file(td / "metrics", pattern)
        if p is not None:
            mt = p.stat().st_mtime
            if mt > best_t:
                best_t = mt
                best = p
    return best


def newest_under_tool_conversation(pattern: str = "*.json") -> Optional[Path]:
    best: Optional[Path] = None
    best_t = 0.0
    for td in iter_tool_output_task_dirs():
        p = newest_file(td / "conversation", pattern)
        if p is not None:
            mt = p.stat().st_mtime
            if mt > best_t:
                best_t = mt
                best = p
    return best


def newest_under_tool_cases(pattern: str = "*.jsonl") -> Optional[Path]:
    best: Optional[Path] = None
    best_t = 0.0
    for td in iter_tool_output_task_dirs():
        p = newest_file(td / "cases", pattern)
        if p is not None:
            mt = p.stat().st_mtime
            if mt > best_t:
                best_t = mt
                best = p
    return best

_DEFAULT_BASE_URL = "https://api.chatanywhere.tech/v1"
DEFAULT_BASE_URL = _DEFAULT_BASE_URL
DEFAULT_MODEL = "gpt-5.2"


def filename_safe(s: str, fallback: str = "file") -> str:
    out = re.sub(r'[<>:"/\\|?*\s]+', "_", (s or "").strip())
    out = re.sub(r"_+", "_", out).strip("._")
    return out or fallback


def normalize_base_url(url: Optional[str]) -> str:
    u = (url or "").strip()
    if not u:
        return DEFAULT_BASE_URL
    u = u.rstrip("/")
    if not u.endswith("/v1"):
        u = u + "/v1"
    return u


def _norm_key(rel: str) -> str:
    return rel.replace("\\", "/").strip("/")


def _is_allowed_relpath(rel_key: str) -> bool:
    if not rel_key:
        return False
    allowed = (
        "output",
        "tool/output",
        "data",
        "ReqElicitGym/data",
        "tool/datasets",
        "prompt",
        "showcase",
        "TypoAgent",
    )
    for p in allowed:
        if rel_key == p or rel_key.startswith(p + "/"):
            return True
    return False


def safe_resolve_path(
    user_path: Optional[str],
    *,
    must_exist: bool = True,
) -> Path:
    """
    Resolve a user-supplied path to an absolute path under REPO_ROOT.
    Rejects '..' and paths outside whitelisted directories.
    """
    if not user_path or not str(user_path).strip():
        raise ValueError("Path is empty")
    raw = Path(str(user_path).strip())
    if ".." in raw.parts:
        raise ValueError("Path must not contain '..'")
    root = REPO_ROOT.resolve()
    if raw.is_absolute():
        try:
            full = raw.resolve()
            rel = full.relative_to(root)
        except (ValueError, OSError) as e:
            raise ValueError("Path must be under the FallibleUser project root") from e
    else:
        full = (REPO_ROOT / raw).resolve()
        try:
            rel = full.relative_to(root)
        except ValueError as e:
            raise ValueError("Path must be under the FallibleUser project root") from e

    rel_key = _norm_key(str(rel))
    if not _is_allowed_relpath(rel_key):
        raise ValueError(
            "Path is not in an allowed directory (output, tool/output, data, ReqElicitGym/data, tool/datasets, prompt, showcase, TypoAgent)"
        )

    if must_exist and not full.exists():
        raise FileNotFoundError(f"File or directory not found: {rel_key}")

    return full


def list_files_with_meta(
    directory: Path,
    pattern: str,
    *,
    max_depth: int = 0,
) -> List[Dict[str, Any]]:
    if not directory.exists():
        return []
    out: List[Dict[str, Any]] = []
    if max_depth == 0:
        for p in sorted(directory.glob(pattern), key=lambda x: x.stat().st_mtime, reverse=True):
            if not p.is_file():
                continue
            st = p.stat()
            out.append(
                {
                    "name": p.name,
                    "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "size": st.st_size,
                    "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                }
            )
    else:
        for p in directory.rglob(pattern):
            if not p.is_file():
                continue
            st = p.stat()
            out.append(
                {
                    "name": p.name,
                    "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "size": st.st_size,
                    "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                }
            )
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def newest_file(directory: Path, pattern: str) -> Optional[Path]:
    if not directory.is_dir():
        return None
    files = [p for p in directory.glob(pattern) if p.is_file()]
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def peek_metrics_file_task_type(rel_key: str) -> Optional[str]:
    """Read task_type field from a metrics JSON (relative to REPO_ROOT)."""
    p = REPO_ROOT / rel_key.replace("/", os.sep)
    if not p.is_file():
        return None
    try:
        data = load_json(p)
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict):
        tt = data.get("task_type")
        return str(tt) if tt else None
    return None


def peek_conversation_file_task_type(rel_key: str) -> Optional[str]:
    """Best-effort task_type from a conversation export (list of tasks or single dict)."""
    p = REPO_ROOT / rel_key.replace("/", os.sep)
    if not p.is_file():
        return None
    try:
        data = load_json(p)
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict):
        tt = data.get("task_type")
        return str(tt) if tt else None
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("task_type"):
                tt = item.get("task_type")
                return str(tt) if tt else None
    return None


def load_pretty_jsonl_objects(text: str) -> List[Dict[str, Any]]:
    dec = json.JSONDecoder()
    idx = 0
    n = len(text)
    out: List[Dict[str, Any]] = []
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            out.append(obj)
        idx = end
    return out


def format_unclear_presets_for_api() -> Tuple[Dict[str, Any], List[str]]:
    from ReqElicitGym.config import UNCLEAR_ERROR_TYPES, UNCLEAR_PRESETS

    presets: Dict[str, Any] = {}
    for k, v in UNCLEAR_PRESETS.items():
        w = v["weights"]
        presets[k] = {
            "p_trigger": v["p_trigger"],
            "weights": [float(w[0]), float(w[1]), float(w[2])],
        }
    return presets, list(UNCLEAR_ERROR_TYPES)


def _empty_fallible_rewrite_summary() -> Dict[str, Any]:
    return {
        "rewrite_back_count": 0,
        "unclear_error_type_counts": {
            "slot_omission": 0,
            "specificity_reduction": 0,
            "referential_ambiguity": 0,
        },
    }


def _normalize_fallible_rewrite_summary(raw: Any) -> Dict[str, Any]:
    empty = _empty_fallible_rewrite_summary()
    if not isinstance(raw, dict):
        return empty
    rb = raw.get("rewrite_back_count")
    try:
        rb_i = int(rb) if rb is not None else 0
    except (TypeError, ValueError):
        rb_i = 0
    c = raw.get("unclear_error_type_counts") or {}
    counts: Dict[str, int] = dict(empty["unclear_error_type_counts"])
    if isinstance(c, dict):
        for k in counts:
            try:
                counts[k] = int(c.get(k, 0) or 0)
            except (TypeError, ValueError):
                counts[k] = 0
    return {"rewrite_back_count": rb_i, "unclear_error_type_counts": counts}


def _fallible_rewrite_summary_from_integrated_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """integration_run / clarifygpt_runner rows with unclear_injected, rewrite_ok, unclear_error_type."""
    out = _empty_fallible_rewrite_summary()
    counts: Dict[str, int] = dict(out["unclear_error_type_counts"])
    rewrite_back = 0
    for r in rows:
        if not isinstance(r, dict):
            continue
        inj = bool(r.get("unclear_injected"))
        et = r.get("unclear_error_type")
        if inj and isinstance(et, str) and et in counts:
            counts[et] += 1
        if not inj:
            continue
        ev = r.get("evaluate") if isinstance(r.get("evaluate"), dict) else {}
        # Rewrite-back: rewrite pipeline fell back to oracle, or fallible failed strict eval (common when oracle hits and fallible misses).
        if r.get("rewrite_ok") is False:
            rewrite_back += 1
        elif ev.get("fallible_strict_hit") is not True:
            rewrite_back += 1
    out["unclear_error_type_counts"] = counts
    out["rewrite_back_count"] = rewrite_back
    return out


def summarize_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    oa = data.get("overall_evaluation") or {}
    task_type = data.get("task_type")
    integrated = task_type and task_type != "requirements_elicitation__reqelicitgym"
    results_view = (
        "codeclarqa"
        if task_type == "code_clarification__codeclarqa"
        else "clarifygpt"
        if task_type == "code_requirement_clarification__clarifygpt"
        else "default"
    )
    summary: Dict[str, Any] = {
        "task_type": task_type,
        "task_type_display_name": data.get("task_type_display_name"),
        "task_type_display_name_en": data.get("task_type_display_name_en"),
        "integrated_mode": integrated,
        "results_view": results_view,
        "dataset_path": data.get("dataset_path"),
        "total_test_samples": oa.get("total_test_samples"),
        "total_hidden_requirements": oa.get("total_hidden_requirements"),
        "total_elicited": oa.get("total_elicited"),
        "average_elicitation_ratio": oa.get("average_elicitation_ratio"),
        "average_tkqr": oa.get("average_tkqr"),
        "average_ora": oa.get("average_ora"),
        "elicitation_ratio_from_totals": oa.get("elicitation_ratio_from_totals"),
        "action_type_effectiveness": oa.get("action_type_effectiveness") or {},
        "aspect_type_elicitation": oa.get("aspect_type_elicitation") or {},
        "application_type_statistics": oa.get("application_type_statistics") or {},
        "code_generation_evaluation": data.get("code_generation_evaluation"),
        "clarifygpt_evaluation": data.get("clarifygpt_evaluation"),
    }
    tr = data.get("task_results") or []
    summary["task_results"] = tr if isinstance(tr, list) else []
    is_integrated_fallible_rows = isinstance(tr, list) and any(
        isinstance(r, dict) and "rewrite_ok" in r for r in tr
    )
    if is_integrated_fallible_rows:
        summary["fallible_rewrite_summary"] = _fallible_rewrite_summary_from_integrated_rows(
            [r for r in tr if isinstance(r, dict)]
        )
    elif isinstance(data.get("fallible_rewrite_summary"), dict) and data.get("fallible_rewrite_summary"):
        summary["fallible_rewrite_summary"] = _normalize_fallible_rewrite_summary(
            data.get("fallible_rewrite_summary")
        )
    else:
        summary["fallible_rewrite_summary"] = _empty_fallible_rewrite_summary()
    if integrated:
        summary["overall_evaluation"] = oa
    return summary


def _task_conversation_summary(task: Dict[str, Any]) -> Dict[str, Any]:
    conv = task.get("conversation") or []
    if not isinstance(conv, list):
        conv = []
    hit_turns = 0
    unclear_turns = 0
    elicited: set = set()
    for turn in conv:
        if not isinstance(turn, dict):
            continue
        if turn.get("is_hit"):
            hit_turns += 1
        if turn.get("unclear_injected"):
            unclear_turns += 1
        ids = turn.get("elicited_requirement_ids") or []
        if isinstance(ids, list):
            for x in ids:
                elicited.add(x)
    return {
        "task_type": task.get("task_type"),
        "task_type_display_name": task.get("task_type_display_name"),
        "task_type_display_name_en": task.get("task_type_display_name_en"),
        "total_turns": len(conv),
        "hit_turns": hit_turns,
        "unclear_injected_turns": unclear_turns,
        "elicited_requirement_ids_unique": sorted(str(x) for x in elicited),
    }


def summarize_conversation_file(data: Union[List, Dict]) -> List[Dict[str, Any]]:
    if isinstance(data, dict):
        tasks = [data]
    else:
        tasks = list(data) if isinstance(data, list) else []
    out: List[Dict[str, Any]] = []
    for t in tasks:
        if not isinstance(t, dict):
            continue
        summ = _task_conversation_summary(t)
        out.append(
            {
                "task_id": t.get("task_id"),
                "task_name": t.get("task_name"),
                "task_type": t.get("task_type"),
                "task_type_display_name": t.get("task_type_display_name"),
                "task_type_display_name_en": t.get("task_type_display_name_en"),
                **summ,
            }
        )
    return out


def append_task_summaries_to_conversation(
    data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out = []
    for t in data:
        if not isinstance(t, dict):
            continue
        t2 = dict(t)
        t2["summary"] = _task_conversation_summary(t2)
        out.append(t2)
    return out


# --- Fallible / unclear weight validation (GUI + CLI) ---

WEIGHT_SUM_TOLERANCE = 1e-5

DEFAULT_GUI_CLI_MODE = "sample"
DEFAULT_GUI_CLI_EXP = "dfs_init_ctx_gate"


def validate_three_weights(w1: float, w2: float, w3: float) -> Tuple[bool, Optional[str]]:
    s = float(w1) + float(w2) + float(w3)
    if abs(s - 1.0) > WEIGHT_SUM_TOLERANCE:
        return False, f"unclear weights must sum to 1, got {s} (tolerance {WEIGHT_SUM_TOLERANCE})"
    return True, None


def parse_comma_weights(s: str) -> Optional[Tuple[float, float, float]]:
    if s is None or not str(s).strip():
        return None
    parts = [p.strip() for p in str(s).split(",")]
    if len(parts) != 3:
        return None
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None


def apply_cli_run_defaults(d: Dict[str, Any]) -> None:
    """Match GUI: minimal `run` uses sample + dfs_init_ctx_gate, no tree_path in payload."""
    if "mode" not in d:
        d["mode"] = DEFAULT_GUI_CLI_MODE
    if "exp" not in d:
        d["exp"] = DEFAULT_GUI_CLI_EXP
    if "task_type" not in d:
        d["task_type"] = "requirements_elicitation__reqelicitgym"


# --- Build subprocess commands (list, no shell) ---


def _optional(cmd: List[str], flag: str, value: Any, *, allow_falsey: bool = False) -> None:
    if value is None and not allow_falsey:
        return
    if not allow_falsey and value == "":
        return
    cmd.extend([flag, str(value)])


def build_run_command(
    args: Dict[str, Any],
    *,
    run_script: Path,
    python: str = sys.executable,
) -> List[str]:
    """
    Map GUI/API or CLI namespace dict to run_FallibleUser.python argv.
    """
    cmd: List[str] = [python, str(run_script)]

    if args.get("exp") is not None:
        _optional(cmd, "--exp", args["exp"])
    if args.get("tree_path") is not None and str(args["tree_path"]).strip():
        _optional(cmd, "--tree-path", str(args["tree_path"]).strip())
    if args.get("mode") is not None:
        _optional(cmd, "--mode", args["mode"])
    if args.get("sample_n") is not None:
        _optional(cmd, "--sample-n", args["sample_n"])
    if args.get("model") is not None and str(args.get("model", "")).strip():
        _optional(cmd, "--model", str(args["model"]).strip())
    if args.get("temperature") is not None:
        _optional(cmd, "--temperature", args["temperature"])
    if args.get("timeout") is not None:
        _optional(cmd, "--timeout", args["timeout"])
    if args.get("api_key") is not None and str(args.get("api_key", "")).strip():
        _optional(cmd, "--api-key", str(args["api_key"]).strip())
    if args.get("base_url") is not None and str(args.get("base_url", "")).strip():
        _optional(cmd, "--base-url", str(args["base_url"]).strip())
    if args.get("interviewer_api_key") is not None and str(args.get("interviewer_api_key", "")).strip():
        _optional(cmd, "--interviewer-api-key", str(args["interviewer_api_key"]).strip())
    if args.get("interviewer_base_url") is not None and str(args.get("interviewer_base_url", "")).strip():
        _optional(cmd, "--interviewer-base-url", str(args["interviewer_base_url"]).strip())
    if args.get("judge_api_key") is not None and str(args.get("judge_api_key", "")).strip():
        _optional(cmd, "--judge-api-key", str(args["judge_api_key"]).strip())
    if args.get("judge_base_url") is not None and str(args.get("judge_base_url", "")).strip():
        _optional(cmd, "--judge-base-url", str(args["judge_base_url"]).strip())
    if args.get("user_api_key") is not None and str(args.get("user_api_key", "")).strip():
        _optional(cmd, "--user-api-key", str(args["user_api_key"]).strip())
    if args.get("user_base_url") is not None and str(args.get("user_base_url", "")).strip():
        _optional(cmd, "--user-base-url", str(args["user_base_url"]).strip())
    if args.get("judge_model") is not None and str(args.get("judge_model", "")).strip():
        _optional(cmd, "--judge-model", str(args["judge_model"]).strip())
    if args.get("user_model") is not None and str(args.get("user_model", "")).strip():
        _optional(cmd, "--user-model", str(args["user_model"]).strip())
    if args.get("judge_temperature") is not None:
        _optional(cmd, "--judge-temperature", args["judge_temperature"])
    if args.get("user_temperature") is not None:
        _optional(cmd, "--user-temperature", args["user_temperature"])
    if args.get("max_tokens") is not None:
        _optional(cmd, "--max-tokens", int(args["max_tokens"]))
    if args.get("output_conversation_dir") is not None and str(
        args.get("output_conversation_dir", "")
    ).strip():
        _optional(cmd, "--output-conversation-dir", str(args["output_conversation_dir"]).strip())
    if args.get("output_metrics_dir") is not None and str(args.get("output_metrics_dir", "")).strip():
        _optional(cmd, "--output-metrics-dir", str(args["output_metrics_dir"]).strip())
    if args.get("data_path") is not None and str(args.get("data_path", "")).strip():
        _optional(cmd, "--data-path", str(args["data_path"]).strip())
    if args.get("max_steps") is not None:
        _optional(cmd, "--max-steps", int(args["max_steps"]))
    if args.get("max_turns_per_category_no_gate") is not None:
        _optional(
            cmd,
            "--max-turns-per-category-no-gate",
            int(args["max_turns_per_category_no_gate"]),
        )
    if args.get("cat_check_threshold") is not None:
        _optional(cmd, "--cat-check-threshold", int(args["cat_check_threshold"]))
    if args.get("followup_threshold") is not None:
        _optional(cmd, "--followup-threshold", int(args["followup_threshold"]))
    if args.get("tree_percentage") is not None:
        _optional(cmd, "--tree-percentage", args["tree_percentage"])
    if args.get("seed") is not None:
        _optional(cmd, "--seed", int(args["seed"]))
    if args.get("fallible_seed") is not None:
        _optional(cmd, "--fallible-seed", int(args["fallible_seed"]))

    verbose = args.get("verbose")
    if verbose is True:
        cmd.append("--verbose")
    if verbose is False:
        cmd.append("--no-verbose")

    if args.get("unclear_error_level") is not None:
        _optional(cmd, "--unclear-error-level", args["unclear_error_level"])
    if args.get("no_unclear_injection") is True or args.get("unclear_injection_enabled") is False:
        cmd.append("--no-unclear-injection")
    if args.get("unclear_p_trigger") is not None:
        _optional(cmd, "--unclear-p-trigger", args["unclear_p_trigger"])
    uw = args.get("unclear_weights")
    if isinstance(uw, (list, tuple)) and len(uw) == 3:
        s = f"{float(uw[0])},{float(uw[1])},{float(uw[2])}"
        cmd.extend(["--unclear-weights", s])
    elif isinstance(uw, str) and uw.strip():
        cmd.extend(["--unclear-weights", uw.strip()])
    if args.get("unclear_prompt_dir") is not None and str(
        args.get("unclear_prompt_dir", "")
    ).strip():
        _optional(cmd, "--unclear-prompt-dir", str(args["unclear_prompt_dir"]).strip())
    if args.get("task_type_id") is not None and str(args.get("task_type_id", "")).strip():
        _optional(cmd, "--task-type-id", str(args["task_type_id"]).strip())
    if args.get("task_type_display_name") is not None and str(
        args.get("task_type_display_name", "")
    ).strip():
        _optional(cmd, "--task-type-display-name", str(args["task_type_display_name"]).strip())
    if args.get("task_type_display_name_en") is not None and str(
        args.get("task_type_display_name_en", "")
    ).strip():
        _optional(cmd, "--task-type-display-name-en", str(args["task_type_display_name_en"]).strip())

    return cmd


def build_run_payload_from_request(body: Dict[str, Any]) -> Dict[str, Any]:
    """Map POST /api/run JSON to build_run_command dict."""
    mode = body.get("mode")
    sample_n = body.get("sample_n")
    if mode == "full":
        sample_n = None
    tt = (body.get("task_type") or "requirements_elicitation__reqelicitgym").strip()
    _seed = body.get("seed")
    _fallible_seed = body.get("fallible_seed")
    if _fallible_seed is None:
        _fallible_seed = _seed
    p: Dict[str, Any] = {
        "task_type": tt,
        "exp": body.get("exp"),
        "mode": mode,
        "model": body.get("model"),
        "api_key": body.get("api_key"),
        "base_url": body.get("base_url"),
        "judge_model": body.get("judge_model"),
        "user_model": body.get("user_model"),
        "sample_n": sample_n,
        "max_steps": body.get("max_steps"),
        "temperature": body.get("temperature"),
        "judge_temperature": body.get("judge_temperature"),
        "user_temperature": body.get("user_temperature"),
        "max_tokens": body.get("max_tokens"),
        "timeout": body.get("timeout"),
        "seed": _seed,
        "fallible_seed": _fallible_seed,
        "data_path": body.get("data_path"),
        "tree_path": body.get("tree_path"),
        "verbose": body.get("verbose", True),
        "unclear_error_level": body.get("unclear_error_level", "medium"),
        "unclear_injection_enabled": body.get("unclear_injection_enabled", True),
        "unclear_p_trigger": body.get("unclear_p_trigger"),
        "unclear_weights": body.get("unclear_weights"),
        "clarifygpt_inference_type": (body.get("clarifygpt_inference_type") or "").strip(),
        "regenerate_askcq": bool(body.get("regenerate_askcq")),
        "oracle_from_llm": bool(body.get("oracle_from_llm")),
        "no_synthesize": bool(body.get("no_synthesize")),
        "mbpp_source_jsonl": (body.get("mbpp_source_jsonl") or "").strip(),
        "mbpp_predict_jsonl": (body.get("mbpp_predict_jsonl") or "").strip(),
        "exec_timeout": body.get("exec_timeout"),
        "codeclarqa_codegen_eval": True
        if body.get("codeclarqa_codegen_eval") is None
        else bool(body.get("codeclarqa_codegen_eval")),
        "codeclarqa_predictions": (body.get("codeclarqa_predictions") or "").strip(),
        "interviewer_temperature": body.get("interviewer_temperature"),
        "interviewer_max_tokens": body.get("interviewer_max_tokens"),
    }
    w = body.get("unclear_weights")
    if w is not None and isinstance(w, dict):
        p["unclear_weights"] = [
            w.get("slot_omission"),
            w.get("specificity_reduction"),
            w.get("referential_ambiguity"),
        ]
    merge_credentials_into_run_payload(p, body)
    return p


def merge_credentials_into_run_payload(p: Dict[str, Any], body: Dict[str, Any]) -> None:
    """Apply body.credentials (per-role api_key/base_url/model) onto run payload."""
    legacy_key = (body.get("api_key") or "").strip()
    legacy_base = (body.get("base_url") or "").strip()
    creds = body.get("credentials")
    if not isinstance(creds, dict):
        return

    def pick(role: str) -> Dict[str, Any]:
        b = creds.get(role)
        return b if isinstance(b, dict) else {}

    iv, jv, uv = pick("interviewer"), pick("judge"), pick("user")
    if (iv.get("model") or "").strip():
        p["model"] = str(iv["model"]).strip()
    if (jv.get("model") or "").strip():
        p["judge_model"] = str(jv["model"]).strip()
    elif not (p.get("judge_model") or "").strip() and (p.get("model") or "").strip():
        p["judge_model"] = str(p["model"]).strip()
    if (uv.get("model") or "").strip():
        p["user_model"] = str(uv["model"]).strip()
    elif not (p.get("user_model") or "").strip() and (p.get("model") or "").strip():
        p["user_model"] = str(p["model"]).strip()

    p["interviewer_api_key"] = (iv.get("api_key") or "").strip() or legacy_key
    p["judge_api_key"] = (jv.get("api_key") or "").strip() or legacy_key
    p["user_api_key"] = (uv.get("api_key") or "").strip() or legacy_key
    p["interviewer_base_url"] = (iv.get("base_url") or "").strip() or legacy_base
    p["judge_base_url"] = (jv.get("base_url") or "").strip() or legacy_base
    p["user_base_url"] = (uv.get("base_url") or "").strip() or legacy_base

    tt = (p.get("task_type") or "").strip()
    if tt == "requirements_elicitation__reqelicitgym":
        p["api_key"] = (
            p["interviewer_api_key"] or p["judge_api_key"] or p["user_api_key"] or legacy_key
        )
        p["base_url"] = (
            p["interviewer_base_url"] or p["judge_base_url"] or p["user_base_url"] or legacy_base
        )
    else:
        p["api_key"] = p["user_api_key"] or legacy_key
        p["base_url"] = p["user_base_url"] or legacy_base
        iv_model = (iv.get("model") or "").strip()
        if tt == "code_requirement_clarification__clarifygpt" and iv_model:
            p["interviewer_model"] = iv_model


def task_dataset_dir(task_type_id: str) -> Path:
    """Subdirectory under tool/datasets/ for one task type's uploaded JSON files.

    Preserves double underscores in task ids (e.g. code_clarification__codeclarqa).
    """
    raw = (task_type_id or "").strip()
    if not raw:
        return TOOL_DATASETS_DIR / "unknown_task"
    # Older bug / manual folder used single "_" between elicitation and reqelicitgym
    if raw == "requirements_elicitation_reqelicitgym":
        raw = "requirements_elicitation__reqelicitgym"
    seg = re.sub(r'[<>:"/\\|?*\s]+', "_", raw).strip("._")
    return TOOL_DATASETS_DIR / (seg or "unknown_task")


def _merge_misspelled_reqelicit_dataset_subdir() -> None:
    """Merge tool/datasets/requirements_elicitation_reqelicitgym/ into the canonical __ folder and remove the typo dir."""
    wrong = TOOL_DATASETS_DIR / "requirements_elicitation_reqelicitgym"
    if not wrong.is_dir():
        return
    canon = TOOL_DATASETS_DIR / "requirements_elicitation__reqelicitgym"
    canon.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.json", "*.jsonl"):
        for p in wrong.glob(pattern):
            dest = canon / p.name
            if dest.exists():
                dest = _unique_dataset_path_in_dir(
                    canon,
                    filename_safe(p.stem, fallback="merged") + "_from_typo_subdir",
                )
            shutil.move(str(p), str(dest))
    shutil.rmtree(wrong, ignore_errors=False)


def migrate_legacy_flat_datasets_json() -> None:
    """Move tool/datasets/*.json into requirements_elicitation__reqelicitgym/ (one-time layout)."""
    req_id = "requirements_elicitation__reqelicitgym"
    if not TOOL_DATASETS_DIR.is_dir():
        return
    _merge_misspelled_reqelicit_dataset_subdir()
    marker = TOOL_DATASETS_DIR / ".migrated_flat_json_to_req_subdir"
    dest_root = task_dataset_dir(req_id)
    flat_files = list(TOOL_DATASETS_DIR.glob("*.json"))
    if not flat_files:
        if not marker.is_file():
            marker.write_text("ok\n", encoding="utf-8")
        return
    dest_root.mkdir(parents=True, exist_ok=True)
    for p in flat_files:
        dest = dest_root / p.name
        if dest.exists():
            dest = _unique_dataset_path_in_dir(
                dest_root,
                filename_safe(Path(p.stem).stem, fallback="dataset") + "_migrated",
            )
        shutil.move(str(p), str(dest))
    marker.write_text("ok\n", encoding="utf-8")


def _copy_adapter_default_datasets_into_subdir(task_type_id: str, adapter: Any) -> None:
    """If a task's folder has no data files yet, copy bundled/default paths from the adapter spec."""
    if not adapter:
        return
    sub = task_dataset_dir(task_type_id)
    has_any = any(sub.glob("*.json")) or any(sub.glob("*.jsonl"))
    if has_any:
        return
    sub.mkdir(parents=True, exist_ok=True)
    for rel in adapter.spec.default_dataset_paths:
        if not rel or str(rel).startswith("embedded"):
            continue
        p = REPO_ROOT / str(rel).replace("\\", "/")
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf not in (".json", ".jsonl"):
            continue
        dest = sub / p.name
        if not dest.exists():
            shutil.copy2(p, dest)


def _gather_paths_from_dir(d: Path, rows: Dict[str, Dict[str, Any]]) -> None:
    if not d.is_dir():
        return
    for pattern in ("*.json", "*.jsonl"):
        for p in d.glob(pattern):
            r = _dataset_row(p)
            rows[r["path"]] = r


def _annotate_dataset_labels(rows: List[Dict[str, Any]]) -> None:
    """Set label for UI: disambiguate duplicate basenames (same name, different paths)."""
    from collections import Counter

    cnt = Counter(r["name"] for r in rows)
    for r in rows:
        if cnt[r["name"]] > 1:
            r["label"] = f"{r['name']} — {r['path']}"
        else:
            r["label"] = r["name"]


def _dataset_file_in_task_scoped_dirs(full: Path, task_type_id: str) -> bool:
    """True if ``full`` is under this task's ``tool/datasets/<task>/`` or ``tool/datasets/integrated/<task>/``."""
    tt = (task_type_id or "").strip()
    if not tt:
        return False
    task_root = task_dataset_dir(tt).resolve()
    integrated_root = (TOOL_DATASETS_DIR / "integrated" / tt).resolve()
    for root in (task_root, integrated_root):
        try:
            full.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def annotate_dataset_deletable(rows: List[Dict[str, Any]], task_type_id: str) -> None:
    """Set ``deletable`` on each row: any dataset file listed for this task may be removed."""
    tt = (task_type_id or "").strip()
    if not tt:
        for r in rows:
            r["deletable"] = False
        return
    for r in rows:
        r["deletable"] = False
        path_str = r.get("path")
        if not path_str:
            continue
        try:
            full = safe_resolve_path(str(path_str), must_exist=True)
        except (ValueError, FileNotFoundError, OSError):
            continue
        if not full.is_file():
            continue
        if _dataset_file_in_task_scoped_dirs(full, tt):
            r["deletable"] = True


def delete_tool_dataset(path: str, task_type_id: str) -> None:
    """Remove a dataset file under this task's dataset or integrated folder."""
    tt = (task_type_id or "").strip()
    if not tt:
        raise ValueError("task_type is required")
    full = safe_resolve_path(path, must_exist=True)
    if not full.is_file():
        raise ValueError("Not a file")
    if not _dataset_file_in_task_scoped_dirs(full, tt):
        raise ValueError("Dataset file is not in this task type's dataset folder")
    full.unlink()


def _ensure_default_gui_dataset_for_req() -> None:
    """
    If requirements_elicitation__reqelicitgym has no JSON in its subfolder yet,
    copy a project test.json to tool/datasets/<req_id>/default_test.json.
    """
    req_id = "requirements_elicitation__reqelicitgym"
    migrate_legacy_flat_datasets_json()
    sub = task_dataset_dir(req_id)
    if any(sub.glob("*.json")):
        return
    sub.mkdir(parents=True, exist_ok=True)
    for src in (REPO_ROOT / "data" / "test.json", REPO_ROOT / "ReqElicitGym" / "data" / "test.json"):
        if src.is_file():
            shutil.copy2(src, sub / "default_test.json")
            return


def _ensure_default_gui_dataset() -> None:
    """Backward compat: ensure ReqElicitGym task folder has a starter file."""
    _ensure_default_gui_dataset_for_req()


def _unique_dataset_path_in_dir(dest_dir: Path, stem: str) -> Path:
    """stem without .json; avoid overwrite within dest_dir."""
    first = dest_dir / f"{stem}.json"
    if not first.exists():
        return first
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return dest_dir / f"{stem}_{ts}.json"


def save_uploaded_dataset_file(file_storage: Any, *, task_type_id: str) -> Dict[str, Any]:
    """
    Save an uploaded .json under tool/datasets/<task_type_id>/.
    file_storage: Werkzeug FileStorage-like (filename, read() -> bytes).
    """
    if file_storage is None:
        raise ValueError("No file uploaded")
    tt = (task_type_id or "").strip()
    if not tt:
        raise ValueError("task_type is required (datasets are stored per task type)")
    fname = getattr(file_storage, "filename", None) or ""
    if not str(fname).strip():
        raise ValueError("No filename")
    raw_name = str(fname).strip()
    if not raw_name.lower().endswith(".json"):
        raise ValueError("Only .json files are allowed")
    base = Path(raw_name).name
    stem = filename_safe(Path(base).stem, fallback="dataset")
    dest_dir = task_dataset_dir(tt)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = _unique_dataset_path_in_dir(dest_dir, stem)
    data_bytes = file_storage.read()
    if not data_bytes:
        raise ValueError("Empty file")
    try:
        text = data_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError("File must be UTF-8 encoded JSON") from e
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}") from e
    if not isinstance(parsed, (list, dict)):
        raise ValueError("JSON root must be a list or object")
    dest.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    st = dest.stat()
    return {
        "name": dest.name,
        "path": str(dest.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size": st.st_size,
        "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "task_type": tt,
    }


def build_showcase_command(
    args: Dict[str, Any],
    *,
    script: Path,
    python: str = sys.executable,
) -> List[str]:
    cmd: List[str] = [python, str(script), "--mode", str(args.get("mode") or "test")]

    if args.get("input") is not None and str(args.get("input", "")).strip():
        _optional(cmd, "--input", str(args["input"]).strip())
    if args.get("output_dir") is not None and str(args.get("output_dir", "")).strip():
        _optional(cmd, "--output-dir", str(args["output_dir"]).strip())
    if args.get("prompt_dir") is not None and str(args.get("prompt_dir", "")).strip():
        _optional(cmd, "--prompt-dir", str(args["prompt_dir"]).strip())
    if args.get("api_key") is not None and str(args.get("api_key", "")).strip():
        _optional(cmd, "--api-key", str(args["api_key"]).strip())
    if args.get("base_url") is not None and str(args.get("base_url", "")).strip():
        _optional(cmd, "--base-url", str(args["base_url"]).strip())
    if args.get("model") is not None and str(args.get("model", "")).strip():
        _optional(cmd, "--model", str(args["model"]).strip())
    if args.get("temperature") is not None:
        _optional(cmd, "--temperature", float(args["temperature"]))
    if args.get("max_tokens") is not None:
        _optional(cmd, "--max-tokens", int(args["max_tokens"]))
    if args.get("timeout") is not None:
        _optional(cmd, "--timeout", float(args["timeout"]))
    ts = args.get("target_slots", "")
    if ts is not None:
        _optional(cmd, "--target-slots", str(ts), allow_falsey=True)
    pr = args.get("primary_rewrite_target", "")
    if pr is not None:
        _optional(
            cmd,
            "--primary-rewrite-target",
            str(pr).strip() if pr else "",
            allow_falsey=True,
        )
    return cmd


def build_integration_command(
    args: Dict[str, Any],
    *,
    python: str = sys.executable,
) -> List[str]:
    """Subprocess argv for lightweight integrated task runners (non ReqElicit)."""
    cmd: List[str] = [python, "-m", "tool.integration_run", "--task-type", str(args["task_type"]).strip()]
    if args.get("data_path"):
        _optional(cmd, "--data-path", str(args["data_path"]).strip())
    mode = args.get("mode") or "test"
    _optional(cmd, "--mode", mode)
    if mode == "sample" and args.get("sample_n") is not None:
        _optional(cmd, "--sample-n", int(args["sample_n"]))
    if args.get("seed") is not None:
        _optional(cmd, "--seed", int(args["seed"]))
    if args.get("fallible_seed") is not None:
        _optional(cmd, "--fallible-seed", int(args["fallible_seed"]))
    if args.get("api_key"):
        _optional(cmd, "--api-key", str(args["api_key"]).strip())
    if args.get("base_url"):
        _optional(cmd, "--base-url", str(args["base_url"]).strip())
    um = (args.get("user_model") or args.get("model") or "").strip()
    if um:
        _optional(cmd, "--user-model", um)
    ut = args.get("user_temperature")
    if ut is None and args.get("temperature") is not None:
        ut = args.get("temperature")
    if ut is not None:
        _optional(cmd, "--user-temperature", float(ut))
    if args.get("max_tokens") is not None:
        _optional(cmd, "--max-tokens", int(args["max_tokens"]))
    if args.get("timeout") is not None:
        _optional(cmd, "--timeout", float(args["timeout"]))

    ulevel = args.get("unclear_error_level", "medium") or "medium"
    if ulevel == "custom":
        _optional(cmd, "--unclear-error-level", "custom")
    else:
        _optional(cmd, "--unclear-error-level", ulevel)

    if args.get("no_unclear_injection") or args.get("unclear_injection_enabled") is False:
        cmd.append("--no-unclear-injection")
    if args.get("unclear_p_trigger") is not None:
        _optional(cmd, "--unclear-p-trigger", args["unclear_p_trigger"])
    uw = args.get("unclear_weights")
    if isinstance(uw, (list, tuple)) and len(uw) == 3:
        s = f"{float(uw[0])},{float(uw[1])},{float(uw[2])}"
        cmd.extend(["--unclear-weights", s])
    elif isinstance(uw, str) and uw.strip():
        cmd.extend(["--unclear-weights", uw.strip()])

    tt = str(args.get("task_type") or "").strip()
    if tt == "code_requirement_clarification__clarifygpt":
        im = (args.get("interviewer_model") or "").strip()
        if im:
            cmd.extend(["--interviewer-model", im])
        it = args.get("interviewer_temperature")
        if it is not None:
            cmd.extend(["--interviewer-temperature", str(float(it))])
        imt = args.get("interviewer_max_tokens")
        if imt is not None:
            cmd.extend(["--interviewer-max-tokens", str(int(imt))])
        ci = (args.get("clarifygpt_inference_type") or "").strip()
        if ci:
            cmd.extend(["--clarifygpt-inference-type", ci])
        if args.get("regenerate_askcq"):
            cmd.append("--regenerate-askcq")
        if args.get("oracle_from_llm"):
            cmd.append("--oracle-from-llm")
        if args.get("no_synthesize"):
            cmd.append("--no-synthesize")
        ms = (args.get("mbpp_source_jsonl") or "").strip()
        if ms:
            cmd.extend(["--mbpp-source-jsonl", ms])
        mp = (args.get("mbpp_predict_jsonl") or "").strip()
        if mp:
            cmd.extend(["--mbpp-predict-jsonl", mp])
        if args.get("exec_timeout") is not None:
            cmd.extend(["--exec-timeout", str(float(args["exec_timeout"]))])

    if tt == "code_clarification__codeclarqa":
        if args.get("codeclarqa_codegen_eval") is False:
            cmd.append("--no-codeclarqa-codegen-eval")
        cp = (args.get("codeclarqa_predictions") or "").strip()
        if cp:
            cmd.extend(["--codeclarqa-predictions", cp])

    return cmd


def _dataset_row(p: Path) -> Dict[str, Any]:
    st = p.stat()
    return {
        "name": p.name,
        "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size": st.st_size,
        "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
    }


def list_compatible_dataset_rows(task_type_id: str) -> List[Dict[str, Any]]:
    from tool.task_types.registry import get_task_adapter

    adapter = get_task_adapter(task_type_id)
    rows: Dict[str, Dict[str, Any]] = {}
    if not adapter:
        return []

    REQ = "requirements_elicitation__reqelicitgym"
    TOOL_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    subdir = task_dataset_dir(task_type_id)

    if task_type_id == REQ:
        _ensure_default_gui_dataset_for_req()
    else:
        migrate_legacy_flat_datasets_json()
        _copy_adapter_default_datasets_into_subdir(task_type_id, adapter)

    if subdir.is_dir():
        _gather_paths_from_dir(subdir, rows)

    integrated_typed = TOOL_DATASETS_DIR / "integrated" / task_type_id
    _gather_paths_from_dir(integrated_typed, rows)

    sorted_rows = sorted(rows.values(), key=lambda x: x["mtime"], reverse=True)
    if task_type_id == "code_requirement_clarification__clarifygpt":
        sorted_rows = [
            r for r in sorted_rows if str(r.get("name") or "").lower() != "mbpp_source_demo.jsonl"
        ]
    _annotate_dataset_labels(sorted_rows)
    annotate_dataset_deletable(sorted_rows, task_type_id)
    return sorted_rows


def list_datasets(task_type: Optional[str] = None) -> List[Dict[str, Any]]:
    if task_type:
        return list_compatible_dataset_rows(task_type)
    TOOL_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    migrate_legacy_flat_datasets_json()
    _ensure_default_gui_dataset_for_req()
    rows_by_path: Dict[str, Dict[str, Any]] = {}
    for sub in TOOL_DATASETS_DIR.iterdir():
        if not sub.is_dir():
            continue
        if sub.name.startswith(".") or sub.name == "integrated":
            continue
        _gather_paths_from_dir(sub, rows_by_path)
    for pattern in ("*.json", "*.jsonl"):
        for p in TOOL_DATASETS_DIR.glob(pattern):
            r = _dataset_row(p)
            rows_by_path[r["path"]] = r
    out = sorted(rows_by_path.values(), key=lambda x: x["mtime"], reverse=True)
    _annotate_dataset_labels(out)
    for r in out:
        r["deletable"] = False
    return out


def list_trees() -> List[Dict[str, Any]]:
    d1 = REPO_ROOT / "output" / "save_tree"
    d2 = d1 / "tool"
    out: List[Dict[str, Any]] = []
    for d in (d1, d2):
        if not d.is_dir():
            continue
        for p in d.glob("*.json"):
            name = p.name
            if "Typo_Tree" in name or "LLMTree" in name:
                st = p.stat()
                out.append(
                    {
                        "name": name,
                        "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "size": st.st_size,
                        "mtime": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    }
                )
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def parse_cases_for_api(row: Dict[str, Any]) -> Dict[str, Any]:
    rewrites = row.get("rewrites") or {}
    return {
        "id": row.get("id", ""),
        "task_id": row.get("task_id", ""),
        "turn": row.get("turn", 0),
        "interviewer": row.get("interviewer", ""),
        "original_answer": row.get("original_answer", ""),
        "rewrites": {
            "slot_omission": rewrites.get("slot_omission"),
            "specificity_reduction": rewrites.get("specificity_reduction"),
            "referential_ambiguity": rewrites.get("referential_ambiguity"),
        },
    }
