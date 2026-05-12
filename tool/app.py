# -*- coding: utf-8 -*-
"""Flask app for FallibleUser tool GUI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flask import Flask, jsonify, request, send_from_directory  # noqa: E402
from flask_cors import CORS  # noqa: E402

from tool.integrations.inferred_slots import infer_required_slots_for_rewrite  # noqa: E402
from tool.integrations.rewrite_engine import rewrite_oracle_answer_once  # noqa: E402
from tool.jobs import manager as job_manager  # noqa: E402
from tool.task_runner import prepare_run_commands  # noqa: E402
from tool.task_types.registry import (  # noqa: E402
    TASK_TYPE_IDS,
    TASK_TYPE_REGISTRY,
    resolve_task_registry_entry,
    spec_to_api_dict,
)
from tool.utils import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    REPO_ROOT,
    SHOWCASE_TASK_TYPE_DIR,
    append_task_summaries_to_conversation,
    build_run_payload_from_request,
    build_showcase_command,
    delete_tool_dataset,
    format_unclear_presets_for_api,
    list_all_tool_cases_files,
    list_all_tool_conversation_files,
    list_all_tool_metrics_files,
    list_datasets,
    list_trees,
    load_json,
    load_pretty_jsonl_objects,
    newest_under_tool_cases,
    newest_under_tool_conversation,
    newest_under_tool_metrics,
    normalize_base_url,
    parse_cases_for_api,
    peek_conversation_file_task_type,
    peek_metrics_file_task_type,
    safe_resolve_path,
    save_uploaded_dataset_file,
    summarize_metrics,
)
from tool.gui_config_store import (  # noqa: E402
    load_run_gui_config,
    mask_credentials_for_response,
    save_run_gui_config,
)

STATIC = Path(__file__).resolve().parent / "static"
app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
CORS(app)


@app.after_request
def _disable_cache_for_tool_assets(resp):
    if request.path.startswith("/static/") and request.path.lower().endswith((".js", ".css")):
        resp.headers["Cache-Control"] = "no-store, max-age=0"
        resp.headers["Pragma"] = "no-cache"
    return resp

RUN_SCRIPT = REPO_ROOT / "run_FallibleUser.python"
SHOWCASE_SCRIPT = REPO_ROOT / "showcase" / "run_showcase_unclear_rewrites.py"

_API_KEY_RUN_EN = (
    "API key required: set Advanced run credentials for this task type (per role), "
    "or set TRUESIM_API_KEY / OPENAI_API_KEY."
)
_API_KEY_RUN_ZH = _API_KEY_RUN_EN


def _resolve_api_key_request(body: dict | None) -> str:
    b = body or {}
    s = (b.get("api_key") or "").strip()
    if s:
        return s
    return (os.environ.get("TRUESIM_API_KEY", "") or "").strip() or (
        os.environ.get("OPENAI_API_KEY", "") or ""
    ).strip()


def _resolve_base_url_request(body: dict | None) -> str:
    b = body or {}
    if b.get("base_url") is not None and str(b.get("base_url", "")).strip():
        return str(b.get("base_url", "")).strip()
    e = (os.environ.get("TRUESIM_BASE_URL", "") or "").strip()
    if e:
        return e
    return DEFAULT_BASE_URL


def _resolve_model_request(body: dict | None) -> str:
    b = body or {}
    if b.get("model") is not None and str(b.get("model", "")).strip():
        return str(b.get("model", "")).strip()
    e = (os.environ.get("TRUESIM_MODEL", "") or "").strip()
    if e:
        return e
    return DEFAULT_MODEL


def _env_from_request_body(body: dict | None) -> dict[str, str]:
    """Environment for jobs that only receive flat api_key/base_url/model in JSON."""
    env = {**os.environ}
    k = _resolve_api_key_request(body)
    if k:
        env["TRUESIM_API_KEY"] = k
        env["OPENAI_API_KEY"] = k
    bu = _resolve_base_url_request(body)
    if bu:
        env["TRUESIM_BASE_URL"] = bu
    m = _resolve_model_request(body)
    if m:
        env["TRUESIM_MODEL"] = m
    return env


def _env_for_subprocess(payload: dict[str, Any], task_type: str) -> dict[str, str]:
    env = {**os.environ}
    tt = (task_type or "").strip()
    if tt == "requirements_elicitation__reqelicitgym":
        k = (payload.get("interviewer_api_key") or payload.get("api_key") or "").strip()
        bu = (payload.get("interviewer_base_url") or payload.get("base_url") or "").strip()
        m = (payload.get("model") or "").strip()
    else:
        k = (payload.get("user_api_key") or payload.get("api_key") or "").strip()
        bu = (payload.get("user_base_url") or payload.get("base_url") or "").strip()
        m = (payload.get("user_model") or payload.get("model") or "").strip()
    if k:
        env["TRUESIM_API_KEY"] = k
        env["OPENAI_API_KEY"] = k
    if bu:
        env["TRUESIM_BASE_URL"] = bu
    if m:
        env["TRUESIM_MODEL"] = m
    return env


def _primary_api_key_after_payload(payload: dict[str, Any], data: dict, task_type: str) -> str:
    legacy = _resolve_api_key_request(data)
    tt = (task_type or "").strip()
    if tt == "requirements_elicitation__reqelicitgym":
        return (
            (payload.get("interviewer_api_key") or "").strip()
            or (payload.get("judge_api_key") or "").strip()
            or (payload.get("user_api_key") or "").strip()
            or legacy
        )
    return (payload.get("user_api_key") or payload.get("api_key") or "").strip() or legacy


@app.route("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.post("/api/test-api")
def test_api():
    from openai import OpenAI

    data = request.get_json(silent=True) or {}
    try:
        api_key = (
            (data.get("api_key") or "").strip()
            or (os.environ.get("TRUESIM_API_KEY", "") or "").strip()
            or (os.environ.get("OPENAI_API_KEY", "") or "").strip()
        )
        if not api_key:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "No API key provided",
                        "error_zh": "API key was not provided.",
                        "message": "Missing API key",
                    }
                ),
                200,
            )
        raw_url = (data.get("base_url") or "").strip() or (os.environ.get("TRUESIM_BASE_URL", "") or "").strip()
        model = (data.get("model") or "").strip() or (os.environ.get("TRUESIM_MODEL", "") or "").strip() or DEFAULT_MODEL
        bu = normalize_base_url(raw_url) if raw_url else normalize_base_url(DEFAULT_BASE_URL)
        client = OpenAI(api_key=api_key, base_url=bu)
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            temperature=0.0,
        )
        text = (r.choices[0].message.content or "").strip() or "(empty)"
        return jsonify({"ok": True, "message": "Connection successful", "response": text[:500]}), 200
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e), "message": "Connection failed"}), 200


@app.get("/api/defaults")
def api_defaults():
    presets, ets = format_unclear_presets_for_api()
    return (
        jsonify(
            {
                "mode": "test",
                "exp": "dfs_init_ctx_gate",
                "model": DEFAULT_MODEL,
                "base_url": DEFAULT_BASE_URL,
                "unclear_error_level": "medium",
                "unclear_presets": presets,
                "error_types": ets,
                "seed": 42,
                "fallible_seed": 42,
            }
        ),
        200,
    )


@app.get("/api/datasets")
def api_datasets():
    tt = request.args.get("task_type")
    ds = list_datasets(task_type=tt) if tt else list_datasets()
    return jsonify({"datasets": ds}), 200


@app.post("/api/datasets/upload")
def api_datasets_upload():
    f = request.files.get("file")
    tt = (request.form.get("task_type") or "").strip()
    if not tt:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "task_type is required for upload (datasets are stored per task type)",
                    "error_zh": "Upload requires task_type (datasets are saved per task type).",
                }
            ),
            400,
        )
    try:
        ds = save_uploaded_dataset_file(f, task_type_id=tt)
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except OSError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True, "dataset": ds}), 200


@app.post("/api/datasets/delete")
def api_datasets_delete():
    data = request.get_json(silent=True) or {}
    path = (data.get("path") or "").strip()
    tt = (data.get("task_type") or "").strip()
    if not path or not tt:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "path and task_type are required",
                    "error_zh": "Delete requires path and task_type.",
                }
            ),
            400,
        )
    try:
        delete_tool_dataset(path, tt)
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except OSError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True}), 200


@app.get("/api/task-types")
def api_task_types():
    order = {tid: i for i, tid in enumerate(TASK_TYPE_IDS)}
    rows = [spec_to_api_dict(TASK_TYPE_REGISTRY[tid]) for tid in TASK_TYPE_IDS if tid in TASK_TYPE_REGISTRY]
    rows.sort(key=lambda r: order.get(r["id"], 10**9))
    return jsonify({"task_types": rows}), 200


@app.get("/api/task-types/<task_type_id>/datasets")
def api_task_type_datasets(task_type_id: str):
    return jsonify({"task_type": task_type_id, "datasets": list_datasets(task_type=task_type_id)}), 200


@app.get("/api/gui-config/run/<task_type_id>")
def api_gui_config_run_get(task_type_id: str):
    adapter, err_en, err_zh = resolve_task_registry_entry(task_type_id)
    if adapter is None:
        return (
            jsonify(
                {"ok": False, "error": err_en or "Unknown task_type", "error_zh": err_zh or err_en},
            ),
            400,
        )
    if err_en:
        return jsonify({"ok": False, "error": err_en, "error_zh": err_zh}), 400
    roles = list(adapter.spec.settings_model_roles)
    creds, adv = load_run_gui_config(task_type_id, roles)
    return jsonify(
        {
            "ok": True,
            "task_type": task_type_id,
            "settings_model_roles": roles,
            "credentials": creds,
            "credentials_summary": mask_credentials_for_response(creds),
            "advanced": adv,
        }
    ), 200


@app.post("/api/gui-config/run/<task_type_id>")
def api_gui_config_run_post(task_type_id: str):
    data = request.get_json(silent=True) or {}
    adapter, err_en, err_zh = resolve_task_registry_entry(task_type_id)
    if adapter is None:
        return (
            jsonify(
                {"ok": False, "error": err_en or "Unknown task_type", "error_zh": err_zh or err_en},
            ),
            400,
        )
    if err_en:
        return jsonify({"ok": False, "error": err_en, "error_zh": err_zh}), 400
    roles = list(adapter.spec.settings_model_roles)
    try:
        save_run_gui_config(
            task_type_id,
            credentials=data.get("credentials") or {},
            advanced=data.get("advanced") or {},
            roles=roles,
        )
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True}), 200


REWRITE_HINT_SLOT_OMISSION_KEY = "rewriteSlotOmissionNeedSlots"
REWRITE_HINT_SLOT_OMISSION_EN = (
    "slot_omission needs at least two separable information slots in the oracle or system question "
    "(for example comma-separated items, or phrases joined by “and”). "
    "Lengthen the answer or add more distinct details."
)


@app.get("/api/rewrite-example-presets")
def api_rewrite_example_presets():
    """First rows from real CodeClarQA ``gen_code_*.json`` for Rewrite Example (Code clarification Q&A)."""
    tt = (request.args.get("task_type") or "").strip()
    if tt != "code_clarification__codeclarqa":
        return jsonify({"presets": []})
    from tool.integrations.codeclarqa_dataset import expand_gen_code_bundle, is_gen_code_bundle

    for rel in (
        "tool/datasets/code_clarification__codeclarqa/final/gen_code_train.json",
        "tool/datasets/code_clarification__codeclarqa/final/gen_code_test.json",
    ):
        p = REPO_ROOT / rel.replace("\\", "/")
        if not p.is_file():
            continue
        try:
            bundle = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not is_gen_code_bundle(bundle):
            continue
        rows = expand_gen_code_bundle(bundle, stem=p.stem)[:3]
        presets = []
        for r in rows:
            presets.append(
                {
                    "oracle_user_answer": r.get("oracle_answer") or "",
                    "system_question": r.get("clarifying_question") or "",
                    "required_information": r.get("required_slots") or [],
                    "task_id": r.get("task_id"),
                }
            )
        return jsonify({"presets": presets, "source": rel.replace("\\", "/")})
    return jsonify({"presets": [], "error": "gen_code_train.json / gen_code_test.json not found"})


@app.post("/api/rewrite-example")
def api_rewrite_example():
    data = request.get_json(silent=True) or {}
    api_key_eff = _resolve_api_key_request(data)
    oracle = (data.get("oracle_user_answer") or "").strip()
    if not oracle:
        return jsonify({"ok": False, "error": "oracle_user_answer is required"}), 400
    et = (data.get("error_type") or "").strip()
    if et not in ("slot_omission", "specificity_reduction", "referential_ambiguity"):
        return jsonify({"ok": False, "error": "unsupported or missing error_type"}), 400
    if not api_key_eff:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "API key missing (configure Advanced run or set TRUESIM_API_KEY)",
                    "error_zh": "Missing API key: set Advanced-run credentials or TRUESIM_API_KEY / OPENAI_API_KEY.",
                },
            ),
            400,
        )

    sq = ((data.get("system_question") or "") or "").strip()
    rq = infer_required_slots_for_rewrite(oracle, sq)
    if et == "slot_omission" and len(rq) < 2:
        return jsonify(
            {
                "ok": False,
                "fallible_user_answer": "",
                "error_type": et,
                "hint_key": REWRITE_HINT_SLOT_OMISSION_KEY,
                "hint": REWRITE_HINT_SLOT_OMISSION_EN,
                "details": {"strict_note": "", "model_details": None},
            }
        ), 200

    mc = {
        "api_key": api_key_eff,
        "base_url": _resolve_base_url_request(data),
        "model": (data.get("user_model") or data.get("model") or "").strip()
        or _resolve_model_request(data),
        "user_model": (data.get("user_model") or data.get("model") or "").strip()
        or _resolve_model_request(data),
        "temperature": float(data.get("user_temperature") or data.get("temperature") or 0.2),
        "max_tokens": int(data.get("max_tokens") or 1024),
        "timeout": float(data.get("timeout") or 120),
    }
    tt = ((data.get("task_type") or "") or "").strip() or "generic_user_answer"
    try:
        out = rewrite_oracle_answer_once(
            error_type=et,
            oracle_user_answer=oracle,
            system_question=sq,
            required_information=rq or None,
            task_type=tt,
            model_config=mc,
        )
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(e)}), 400

    from tool.integrations.strict_user_answer_judge import StrictUserAnswerJudge

    judge = StrictUserAnswerJudge()
    strict_note = judge.explain_miss(out.get("fallible_user_answer", ""), rq)
    return jsonify(
        {
            "ok": bool(out.get("ok")),
            "fallible_user_answer": out.get("fallible_user_answer"),
            "error_type": et,
            "details": {"model_details": out.get("details"), "strict_note": strict_note},
        }
    ), 200


@app.get("/api/trees")
def api_trees():
    return jsonify({"trees": list_trees()}), 200


@app.post("/api/run")
def api_run():
    data = request.get_json(silent=True) or {}
    task_type_raw = ((data.get("task_type")) or "").strip() or "requirements_elicitation__reqelicitgym"
    payload = build_run_payload_from_request(data)
    if not payload.get("base_url"):
        payload["base_url"] = _resolve_base_url_request(data)
    if not payload.get("model"):
        payload["model"] = _resolve_model_request(data)
    jm_eff = payload.get("judge_model") or payload.get("model")
    um_eff = payload.get("user_model") or payload.get("model")
    payload["judge_model"] = jm_eff
    payload["user_model"] = um_eff

    adapter, err_en, err_zh = resolve_task_registry_entry(task_type_raw)
    if adapter is None:
        return (
            jsonify(
                {"ok": False, "error": err_en or "Unknown task_type", "error_zh": err_zh or err_en},
            ),
            400,
        )
    if err_en:
        return jsonify({"ok": False, "error": err_en, "error_zh": err_zh}), 400

    api_key_eff = _primary_api_key_after_payload(payload, data, task_type_raw)
    if not api_key_eff:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": _API_KEY_RUN_EN,
                    "error_zh": _API_KEY_RUN_ZH,
                }
            ),
            400,
        )

    payload["api_key"] = api_key_eff

    kind, cmd = prepare_run_commands(payload, run_script=RUN_SCRIPT)
    env = _env_for_subprocess(payload, task_type_raw)
    job_type = "run" if kind == "reqelicitgym" else "integration"
    job_id = job_manager.create_job(
        job_type, cmd, env=env, task_type_for_output=task_type_raw
    )
    return jsonify({"job_id": job_id, "status": "running"}), 200


@app.get("/api/run/<job_id>")
def api_run_status(job_id: str):
    j = job_manager.get(job_id)
    if not j:
        return jsonify({"error": "Unknown job_id"}), 404
    return jsonify(
        {
            "job_id": j["job_id"],
            "status": j["status"],
            "returncode": j["returncode"],
            "started_at": j["started_at"],
            "ended_at": j["ended_at"],
            "command": j["command"],
            "metrics_path": j.get("metrics_path"),
            "conversation_path": j.get("conversation_path"),
            "cases_path": j.get("cases_path"),
            "error": j.get("error"),
            "type": j.get("type"),
        }
    ), 200


@app.get("/api/run/<job_id>/logs")
def api_run_logs(job_id: str):
    if not job_manager.get(job_id):
        return jsonify({"error": "Unknown job_id"}), 404
    return jsonify({"job_id": job_id, "logs": job_manager.log_text(job_id)}), 200


@app.post("/api/run/<job_id>/stop")
def api_run_stop(job_id: str):
    ok, msg = job_manager.terminate_job(job_id)
    if not ok:
        return jsonify({"ok": False, "error": msg}), 400
    return jsonify({"ok": True, "message": msg}), 200


@app.get("/api/results")
def api_results():
    tt_filter = (request.args.get("task_type") or "").strip()
    m = list_all_tool_metrics_files()
    c = list_all_tool_conversation_files()
    k = list_all_tool_cases_files()
    for row in m:
        row["task_type"] = peek_metrics_file_task_type(row["path"])
    for row in c:
        row["task_type"] = peek_conversation_file_task_type(row["path"])
    if tt_filter:
        m = [row for row in m if row.get("task_type") == tt_filter]
        c = [row for row in c if row.get("task_type") == tt_filter]
        k = [row for row in k if row.get("task_type") == tt_filter]
    return jsonify({"metrics": m, "conversations": c, "cases": k}), 200


def _read_metrics_path(path_param: str | None):
    if path_param and str(path_param).strip():
        p = safe_resolve_path(str(path_param).strip())
    else:
        p = newest_under_tool_metrics("*.json")
        if p is None:
            raise FileNotFoundError("No metrics files under tool/output/*/metrics")
    return p


@app.get("/api/metrics")
def api_metrics():
    path_q = request.args.get("path")
    try:
        p = _read_metrics_path(path_q)
        raw = load_json(p)
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
    except (ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 400
    sm = summarize_metrics(raw)
    return jsonify({"path": rel, "raw": raw, "summary": sm}), 200


def _read_conversation_path(path_param: str | None):
    if path_param and str(path_param).strip():
        p = safe_resolve_path(str(path_param).strip())
    else:
        p = newest_under_tool_conversation("*.json")
        if p is None:
            raise FileNotFoundError("No conversation files under tool/output/*/conversation")
    return p


@app.get("/api/conversation")
def api_conversation():
    path_q = request.args.get("path")
    try:
        p = _read_conversation_path(path_q)
        raw = load_json(p)
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
    except (ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 400
    if isinstance(raw, list):
        tasks = append_task_summaries_to_conversation(raw)
    else:
        tasks = append_task_summaries_to_conversation([raw])
    return jsonify({"path": rel, "tasks": tasks}), 200


@app.post("/api/showcase/run")
def api_showcase_run():
    data = request.get_json(silent=True) or {}
    if not _resolve_api_key_request(data):
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "API key is required (form or TRUESIM_API_KEY / OPENAI_API_KEY).",
                    "error_zh": "API key required in the form or via TRUESIM_API_KEY / OPENAI_API_KEY.",
                }
            ),
            400,
        )
    b = {
        "mode": data.get("mode") or "top3",
        "api_key": _resolve_api_key_request(data),
        "base_url": _resolve_base_url_request(data),
        "model": _resolve_model_request(data),
        "temperature": data.get("temperature"),
        "max_tokens": data.get("max_tokens"),
        "timeout": data.get("timeout"),
        "target_slots": data.get("target_slots", "") or "",
        "primary_rewrite_target": (data.get("primary_rewrite_target") or "") or "",
    }
    for opt in ("input", "output_dir", "prompt_dir"):
        if data.get(opt) is not None and str(data.get(opt, "")).strip():
            b[opt] = str(data[opt]).strip()
    env = _env_from_request_body(data)
    cmd = build_showcase_command(b, script=SHOWCASE_SCRIPT)
    job_id = job_manager.create_job(
        "showcase", cmd, env=env, task_type_for_output=SHOWCASE_TASK_TYPE_DIR
    )
    return jsonify({"job_id": job_id, "status": "running"}), 200


def _read_cases_path(path_param: str | None) -> Path:
    if path_param and str(path_param).strip():
        return safe_resolve_path(str(path_param).strip())
    p = newest_under_tool_cases("*.jsonl")
    if p is None:
        raise FileNotFoundError("No case files under tool/output/*/cases")
    return p


@app.get("/api/cases")
def api_cases():
    path_q = request.args.get("path")
    try:
        p = _read_cases_path(path_q)
        text = p.read_text(encoding="utf-8", errors="replace")
        raw_objs = load_pretty_jsonl_objects(text)
        cases = [parse_cases_for_api(x) for x in raw_objs]
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
    except (ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"path": rel, "cases": cases, "raw_count": len(raw_objs)}), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
