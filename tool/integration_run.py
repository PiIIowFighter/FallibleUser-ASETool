# -*- coding: utf-8 -*-
"""Run supported non-ReqElicit task types (integrated pipelines + lightweight single-turn)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ReqElicitGym.config import UNCLEAR_ERROR_TYPES  # noqa: E402

from tool.task_types.registry import get_task_adapter, resolve_task_registry_entry  # noqa: E402
from tool.utils import REPO_ROOT, normalize_base_url  # noqa: E402

CLARIFYGPT_ID = "code_requirement_clarification__clarifygpt"


def _resolve_api_key(cli_val: str | None) -> str:
    return (cli_val or "").strip() or (os.environ.get("TRUESIM_API_KEY") or "").strip() or (
        os.environ.get("OPENAI_API_KEY") or ""
    ).strip()


def _build_model_config(ns: argparse.Namespace, api_key: str) -> dict[str, Any]:
    return {
        "api_key": api_key,
        "base_url": normalize_base_url((ns.base_url or "").strip() or None),
        "model": ns.user_model,
        "user_model": ns.user_model,
        "temperature": float(ns.user_temperature),
        "max_tokens": int(ns.max_tokens),
        "timeout": float(ns.timeout),
    }


def _build_interviewer_config(ns: argparse.Namespace, api_key: str) -> dict[str, Any]:
    im = (getattr(ns, "interviewer_model", None) or ns.user_model or "").strip()
    ut = getattr(ns, "interviewer_temperature", None)
    if ut is None:
        ut = 0.0
    max_tok = getattr(ns, "interviewer_max_tokens", None)
    if max_tok is None:
        max_tok = int(ns.max_tokens)
    return {
        "api_key": api_key,
        "base_url": normalize_base_url((ns.base_url or "").strip() or None),
        "model": im,
        "user_model": im,
        "temperature": float(ut),
        "max_tokens": int(max_tok),
        "timeout": float(ns.timeout),
    }


def _preset_weights(level: str) -> tuple[float, float, float]:
    from ReqElicitGym.config import UNCLEAR_PRESETS

    p = UNCLEAR_PRESETS[level]
    w = tuple(p["weights"])
    assert len(w) == 3
    return float(w[0]), float(w[1]), float(w[2])


def main() -> int:
    parser = argparse.ArgumentParser(description="FallibleUser integrated task runner")
    parser.add_argument("--task-type", type=str, required=True)
    parser.add_argument("--data-path", type=str, default="")
    parser.add_argument("--mode", choices=("test", "sample", "full"), default="test")
    parser.add_argument("--sample-n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fallible-seed",
        type=int,
        default=None,
        help="RNG seed for fallible injection decisions; defaults to --seed when omitted",
    )
    parser.add_argument("--output-metrics-dir", type=str, default=None)
    parser.add_argument("--output-conversation-dir", type=str, default=None)

    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--user-model", type=str, default=None)
    parser.add_argument("--interviewer-model", type=str, default=None)
    parser.add_argument("--interviewer-temperature", type=float, default=None)
    parser.add_argument("--interviewer-max-tokens", type=int, default=None)

    parser.add_argument("--user-temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120.0)

    parser.add_argument("--unclear-error-level", choices=["low", "medium", "high", "custom"], default="medium")
    parser.add_argument("--no-unclear-injection", action="store_true")
    parser.add_argument("--unclear-p-trigger", type=float, default=None)
    parser.add_argument("--unclear-weights", type=str, default=None)
    parser.add_argument("--unclear-prompt-dir", type=str, default=None)

    # ClarifyGPT / MBPP
    parser.add_argument(
        "--clarifygpt-inference-type",
        type=str,
        default="three_shot",
        help="Upstream prompt bundle key (e.g. three_shot).",
    )
    parser.add_argument("--regenerate-askcq", action="store_true")
    parser.add_argument("--oracle-from-llm", action="store_true")
    parser.add_argument("--no-synthesize", action="store_true")
    parser.add_argument(
        "--mbpp-source-jsonl",
        type=str,
        default="",
        help="ClarifyGPT-compatible MBPP source jsonl (task_id,prompt,test,entry_point,…). Optional.",
    )
    parser.add_argument(
        "--mbpp-predict-jsonl",
        type=str,
        default="",
        help="Explicit path for predict jsonl; default temp path when executing MBPP.",
    )
    parser.add_argument("--exec-timeout", type=float, default=0.1)

    parser.add_argument(
        "--no-codeclarqa-codegen-eval",
        action="store_true",
        default=False,
        help="Skip LLM codegen metrics for CodeClarQA (default: run codegen from sampled fallible answers).",
    )
    parser.add_argument(
        "--codeclarqa-predictions",
        type=str,
        default="",
        help="JSON/JSONL of {task_id, code|prediction|completion} per row for CodeClarQA.",
    )

    ns = parser.parse_args()

    adapter_base, rej_en, _rej_zh = resolve_task_registry_entry(ns.task_type)
    if adapter_base is None:
        print(rej_en or "Unknown task_type", file=sys.stderr)
        return 2
    if rej_en:
        print(rej_en, file=sys.stderr)
        return 2

    adapter = get_task_adapter(ns.task_type)
    assert adapter is not None

    api_key = _resolve_api_key(ns.api_key)
    if not api_key:
        print("Missing API key: use --api-key or TRUESIM_API_KEY / OPENAI_API_KEY", file=sys.stderr)
        return 1

    judge_model_fallback = os.environ.get("TRUESIM_MODEL") or ""
    um = ns.user_model or judge_model_fallback
    if not um:
        print("Specify --user-model or TRUESIM_MODEL", file=sys.stderr)
        return 1
    ns.user_model = um
    im = getattr(ns, "interviewer_model", None) or os.environ.get("TRUESIM_INTERVIEWER_MODEL") or um
    ns.interviewer_model = str(im).strip()

    ds_path = ns.data_path
    if not (ds_path or "").strip():
        first = adapter.resolve_default_dataset()
        if not first:
            print("No dataset path resolved for task type", file=sys.stderr)
            return 1
        ds_path = str(first.relative_to(REPO_ROOT)).replace("\\", "/")

    raw_items = adapter.load_items(ds_path)
    if not raw_items:
        print(f"No items in dataset {ds_path}", file=sys.stderr)
        return 1

    rng = random.Random(ns.seed)
    inj_seed = ns.fallible_seed if ns.fallible_seed is not None else ns.seed
    inj_rng = random.Random(inj_seed)
    if ns.mode == "test":
        selected = raw_items[:1]
    elif ns.mode == "full":
        selected = raw_items
    else:
        k = min(max(1, int(ns.sample_n)), len(raw_items))
        idxs = rng.sample(range(len(raw_items)), k=k)
        selected = [raw_items[i] for i in sorted(idxs)]

    normalized = [adapter.normalize_item(r) for r in selected]

    print(
        f"[integration_run] task_type={ns.task_type} dataset={ds_path} "
        f"normalized_items={len(normalized)} mode={ns.mode}",
        flush=True,
    )

    w1, w2, w3 = _preset_weights(ns.unclear_error_level if ns.unclear_error_level != "custom" else "medium")
    uw = ns.unclear_weights or ""
    if uw.strip():
        parts = [p.strip() for p in uw.split(",")]
        if len(parts) != 3:
            print("--unclear-weights must list three floats", file=sys.stderr)
            return 1
        try:
            w1, w2, w3 = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            print("invalid --unclear-weights", file=sys.stderr)
            return 1
    ssum = w1 + w2 + w3
    weights = [w1 / ssum, w2 / ssum, w3 / ssum]

    from ReqElicitGym.config import UNCLEAR_PRESETS

    level_key = "medium"
    if ns.unclear_error_level in UNCLEAR_PRESETS:
        level_key = ns.unclear_error_level
    p_trigger = (
        ns.unclear_p_trigger if ns.unclear_p_trigger is not None else float(UNCLEAR_PRESETS[level_key]["p_trigger"])
    )

    unclear_dir = Path(ns.unclear_prompt_dir).resolve() if ns.unclear_prompt_dir else (_REPO / "prompt" / "unclear")

    mc_user = _build_model_config(ns, api_key)
    mc_iv = _build_interviewer_config(ns, api_key)
    if ns.interviewer_temperature is None:
        mc_iv["temperature"] = 0.0

    fallible_cfg = {
        "enabled": not ns.no_unclear_injection,
        "p_trigger": p_trigger if not ns.no_unclear_injection else 0.0,
        "weights": weights,
        "error_types": list(UNCLEAR_ERROR_TYPES),
        "unclear_prompt_dir": str(unclear_dir),
        "seed": inj_seed,
        "sampling_seed": ns.seed,
    }

    results: list[dict[str, Any]] = []
    clarifygpt_evaluation: dict[str, Any] | None = None
    runner_version = 1

    if ns.task_type == CLARIFYGPT_ID:
        runner_version = 2
        from tool.integrations.clarifygpt_runner import run_clarifygpt_pipeline

        try:
            results, _preds, clarifygpt_evaluation = run_clarifygpt_pipeline(
                normalized,
                fallible_cfg=fallible_cfg,
                mc_user=mc_user,
                mc_interviewer=mc_iv,
                unclear_dir=unclear_dir,
                inj_rng=inj_rng,
                inference_type=ns.clarifygpt_inference_type,
                regenerate_askcq=bool(ns.regenerate_askcq),
                oracle_from_llm=bool(ns.oracle_from_llm),
                no_synthesize=bool(ns.no_synthesize),
                mbpp_source_path=(ns.mbpp_source_jsonl or "").strip() or None,
                exec_timeout=float(ns.exec_timeout),
                write_predict_jsonl=(ns.mbpp_predict_jsonl or "").strip() or None,
            )
        except FileNotFoundError as e:
            print(str(e), file=sys.stderr)
            return 4
        for idx, row in enumerate(results):
            print(
                f"[integration_run] item {idx + 1}/{len(results)} task_id={row.get('task_id')!r} "
                f"injected={row.get('unclear_injected')} fallible_strict_hit="
                f"{(row.get('evaluate') or {}).get('fallible_strict_hit')} "
                f"mbpp_pass={(row.get('clarifygpt_trace') or {}).get('eval_passed')}",
                flush=True,
            )
    else:
        nt = len(normalized)
        for idx, item in enumerate(normalized):
            tid = item.get("task_id")
            print(f"[integration_run] item {idx + 1}/{nt} task_id={tid!r}", flush=True)
            oracle = str(item.get("oracle_user_answer", "")).strip()
            ctx = adapter.build_oracle_answer_context(item, None)
            injected = False
            err_sel = None
            rewrite_ok = True
            fallible = oracle
            meta_for_conv = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            conv_hist = str(
                meta_for_conv.get("codeclarqa_conversation_prefix")
                or item.get("initial_user_input")
                or ""
            )[:12000]
            if fallible_cfg["enabled"] and inj_rng.random() < p_trigger:
                injected = True
                err_sel = inj_rng.choices(list(UNCLEAR_ERROR_TYPES), weights=weights)[0]
                rw = adapter.rewrite_user_answer(
                    oracle,
                    err_sel,
                    ctx,
                    mc_user,
                    conversation_history=conv_hist,
                    prompt_dir=str(unclear_dir),
                )
                fb = (rw.get("fallible_user_answer") or "").strip()
                rewrite_ok = bool(rw.get("ok")) and bool(fb)
                fallible = fb if rewrite_ok else oracle
                if injected and not rewrite_ok:
                    rewrite_ok = False
            evaluate = adapter.evaluate_turn(oracle, fallible, {**ctx, "item": item})
            print(
                f"[integration_run]   injected={injected} unclear_error_type={err_sel!r} "
                f"rewrite_ok={rewrite_ok} fallible_strict_hit={evaluate.get('fallible_strict_hit')}",
                flush=True,
            )
            results.append(
                {
                    "task_id": item.get("task_id"),
                    "item": item,
                    "oracle_user_answer": oracle,
                    "fallible_user_answer": fallible,
                    "unclear_injected": injected,
                    "unclear_error_type": err_sel,
                    "rewrite_ok": rewrite_ok,
                    "evaluate": evaluate,
                }
            )

    overall = adapter.compute_metrics(results)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_id = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in adapter.spec.id)
    safe_id = safe_id[:96]
    mdir = Path(ns.output_metrics_dir or (_REPO / "tool" / "output" / ns.task_type / "metrics"))
    cdir = Path(ns.output_conversation_dir or (_REPO / "tool" / "output" / ns.task_type / "conversation"))
    mdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)
    stem = f"integrated_{safe_id}_{ts}"
    mpath = mdir / f"{stem}.json"
    cpath = cdir / f"{stem}.json"

    metric_doc: dict[str, Any] = {
        "task_type": adapter.spec.id,
        "task_type_display_name": adapter.spec.display_name,
        "task_type_display_name_en": adapter.spec.display_name_en,
        "dataset_path": ds_path.replace("\\", "/"),
        "fallible_config": fallible_cfg,
        "overall_evaluation": overall,
        "task_results": results,
        "integrated_runner": {"version": runner_version},
    }
    if adapter.spec.id == "code_clarification__codeclarqa":
        from tool.integrations.codeclarqa_upstream_eval import compute_code_generation_evaluation, load_predictions_map

        pp_path = (ns.codeclarqa_predictions or "").strip()
        pmap: dict[str, str] = load_predictions_map(pp_path) if pp_path else {}
        metric_doc["code_generation_evaluation"] = compute_code_generation_evaluation(
            results,
            preds_map=pmap,
            codegen_enabled=not bool(ns.no_codeclarqa_codegen_eval),
            mc_codegen=mc_user,
            predictions_path=pp_path or None,
        )
    if adapter.spec.id == CLARIFYGPT_ID and clarifygpt_evaluation is not None:
        metric_doc["clarifygpt_evaluation"] = clarifygpt_evaluation

    conversations = []
    for row in results:
        it = row["item"]
        if adapter.spec.id == CLARIFYGPT_ID:
            tr = row.get("clarifygpt_trace") or {}
            conv = []
            ask_raw = str(tr.get("askcq_raw") or "")
            conv.append(
                {
                    "turn": 1,
                    "phase": "askcq",
                    "task_type": adapter.spec.id,
                    "interviewer": ask_raw,
                    "generated_code": "",
                    "unclear_injected": False,
                    "unclear_error_type": None,
                    "is_hit": False,
                }
            )
            conv.append(
                {
                    "turn": 2,
                    "phase": "answercq",
                    "task_type": adapter.spec.id,
                    "interviewer": str(tr.get("clarifying_questions_block") or ""),
                    "user": row["fallible_user_answer"],
                    "user_response_final": row["fallible_user_answer"],
                    "user_response_clear": row["oracle_user_answer"],
                    "unclear_injected": row["unclear_injected"],
                    "unclear_error_type": row["unclear_error_type"],
                    "is_hit": bool((row["evaluate"] or {}).get("fallible_strict_hit")),
                }
            )
            conv.append(
                {
                    "turn": 3,
                    "phase": "synthesize",
                    "task_type": adapter.spec.id,
                    "interviewer": "",
                    "clarification_block": str(tr.get("clarification_block") or ""),
                    "refined_requirement": str(tr.get("refined_requirement") or ""),
                    "generated_code": str(tr.get("raw_code_completion") or ""),
                    "mbpp_execution_passed": tr.get("eval_passed"),
                    "unclear_injected": False,
                    "is_hit": bool(tr.get("eval_passed")),
                }
            )
            conversations.append(
                {
                    "task_type": adapter.spec.id,
                    "task_type_display_name": adapter.spec.display_name,
                    "task_type_display_name_en": adapter.spec.display_name_en,
                    "task_id": it.get("task_id"),
                    "task_name": it.get("task_id"),
                    "conversation": conv,
                }
            )
            continue

        conversations.append(
            {
                "task_type": adapter.spec.id,
                "task_type_display_name": adapter.spec.display_name,
                "task_type_display_name_en": adapter.spec.display_name_en,
                "task_id": it.get("task_id"),
                "task_name": it.get("task_id"),
                "conversation": [
                    {
                        "turn": 1,
                        "task_type": adapter.spec.id,
                        "interviewer": it.get("system_question"),
                        "user": row["fallible_user_answer"],
                        "user_response_final": row["fallible_user_answer"],
                        "user_response_clear": row["oracle_user_answer"],
                        "unclear_injected": row["unclear_injected"],
                        "unclear_error_type": row["unclear_error_type"],
                        "is_hit": bool((row["evaluate"] or {}).get("fallible_strict_hit")),
                    }
                ],
            }
        )

    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(metric_doc, f, ensure_ascii=False, indent=2)
    with open(cpath, "w", encoding="utf-8") as f:
        json.dump(conversations, f, ensure_ascii=False, indent=2)

    print(f"[integration_run] metrics written: {mpath.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
