# -*- coding: utf-8 -*-
"""CodeClarQA optional codegen + deterministic metrics vs ``reference_code`` (no fabricated BLEU/CodeBLEU)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tool.integrations.clarifygpt_parse import clean_code_fence
from tool.integrations.llm_client import chat_completion

CODE_METRIC_KEYS = [
    "sacrebleu",
    "exact_match",
    "codebleu",
    "ngram_match_score",
    "weighted_ngram_match_score",
    "syntax_match_score",
    "dataflow_match_score",
    "gen_len",
]


def normalize_code(text: str) -> str:
    return "\n".join(line.rstrip() for line in (text or "").strip().splitlines()).strip()


def build_fallible_src(item: dict[str, Any], fallible_answer: str) -> str:
    md = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    full = str(md.get("codeclarqa_src_full") or "").strip()
    if full:
        parts = [p for p in full.split("</s>") if p != ""]
        if len(parts) >= 3:
            parts[-1] = fallible_answer.strip()
            return "</s>".join(parts)
    iq = str(item.get("initial_user_input") or "").strip()
    sq = str(item.get("system_question") or "").strip()
    fa = fallible_answer.strip()
    if iq and sq:
        return f"{iq}</s>{sq}</s>{fa}"
    return fa


def codegen_single(item: dict[str, Any], fallible_answer: str, mc: dict[str, Any]) -> str:
    src = build_fallible_src(item, fallible_answer)
    user = (
        "Given the following clarification dialogue for Python code generation "
        "(segments joined with </s>), write the complete Python solution.\n\n"
        f"{src}\n\n"
        "Output only Python source code that solves the programming task implied by the dialogue."
    )
    raw = chat_completion(
        api_key=str(mc.get("api_key") or ""),
        base_url=mc.get("base_url"),
        model=str(mc.get("model") or mc.get("user_model") or ""),
        messages=[
            {
                "role": "system",
                "content": "You return only Python code. No markdown fences unless the code itself requires them.",
            },
            {"role": "user", "content": user},
        ],
        temperature=float(mc.get("temperature", 0.2)),
        max_tokens=int(mc.get("max_tokens", 2048)),
        timeout=float(mc.get("timeout", 120.0)),
    )
    return clean_code_fence(raw)


def load_predictions_map(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.is_file():
        return {}
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    out: dict[str, str] = {}
    if raw.startswith("["):
        data = json.loads(raw)
        if isinstance(data, list):
            for row in data:
                if isinstance(row, dict) and row.get("task_id") is not None:
                    tid = str(row["task_id"])
                    code = row.get("code") or row.get("prediction") or row.get("completion") or ""
                    out[tid] = str(code)
        return out
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        tid = str(row.get("task_id") or "")
        if tid:
            out[tid] = str(row.get("code") or row.get("prediction") or row.get("completion") or "")
    return out


def compute_code_generation_evaluation(
    task_results: list[dict[str, Any]],
    *,
    preds_map: dict[str, str],
    codegen_enabled: bool,
    mc_codegen: dict[str, Any],
    predictions_path: str | None,
) -> dict[str, Any]:
    preds = dict(preds_map)
    codegen_errors = 0
    if codegen_enabled:
        for row in task_results:
            tid = str(row.get("task_id") or "")
            if not tid:
                continue
            if str(preds.get(tid, "")).strip():
                continue
            item = row.get("item") if isinstance(row.get("item"), dict) else {}
            fb = str(row.get("fallible_user_answer") or "")
            try:
                preds[tid] = codegen_single(item, fb, mc_codegen)
            except Exception:
                codegen_errors += 1
                preds[tid] = ""

    pairs: list[tuple[str, str]] = []
    for row in task_results:
        tid = str(row.get("task_id") or "")
        it = row.get("item") if isinstance(row.get("item"), dict) else {}
        md = it.get("metadata") if isinstance(it.get("metadata"), dict) else {}
        ref = str(md.get("reference_code") or "").strip()
        pred = str(preds.get(tid, "")).strip()
        if ref and pred:
            pairs.append((pred, ref))

    base_metrics_null = {k: None for k in CODE_METRIC_KEYS}

    if not pairs:
        return {
            "ran": False,
            "metric_keys": CODE_METRIC_KEYS,
            "metrics": dict(base_metrics_null),
            "predictions_path": predictions_path,
            "codegen_used": codegen_enabled,
            "codegen_errors": codegen_errors if codegen_enabled else 0,
            "n_compared": 0,
        }

    em = sum(1 for pr, rf in pairs if normalize_code(pr) == normalize_code(rf)) / len(pairs)
    avg_len = sum(len(pr) for pr, _ in pairs) / len(pairs)
    metrics = dict(base_metrics_null)
    metrics["exact_match"] = em
    metrics["gen_len"] = avg_len

    return {
        "ran": True,
        "metric_keys": CODE_METRIC_KEYS,
        "metrics": metrics,
        "predictions_path": predictions_path,
        "codegen_used": codegen_enabled,
        "codegen_errors": codegen_errors if codegen_enabled else 0,
        "n_compared": len(pairs),
    }


__all__ = [
    "CODE_METRIC_KEYS",
    "build_fallible_src",
    "codegen_single",
    "compute_code_generation_evaluation",
    "load_predictions_map",
    "normalize_code",
]
