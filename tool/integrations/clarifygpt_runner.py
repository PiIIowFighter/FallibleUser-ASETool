# -*- coding: utf-8 -*-
"""ClarifyGPT MBPP-style multi-stage run: needcq context, askcq, answercq (+ Fallible), synthesize, optional MBPP exec."""

from __future__ import annotations

import json
import random
import re
import tempfile
from pathlib import Path
from typing import Any

from ReqElicitGym.config import UNCLEAR_ERROR_TYPES

from tool.integrations.clarifygpt_llm import (
    build_needcq_user_blob,
    build_synthesize_user_blob,
    clarifygpt_complete,
)
from tool.integrations.clarifygpt_parse import clean_code_fence, parse_clarification_mbpp, parse_cq_mbpp, refine_prompt_clarify
from tool.integrations.clarifygpt_prompt_loader import load_prompt_mbpp
from tool.task_types.registry import get_task_adapter
from tool.utils import REPO_ROOT

_MBPP_SOURCE_DEMO = REPO_ROOT / "tool" / "datasets" / "code_requirement_clarification__clarifygpt" / "mbpp_source_demo.jsonl"


def _nq_header_re() -> re.Pattern[str]:
    return re.compile(r"^\d+\.\s+")


# After stripping a leading ``1. ``, remainder may still contain `` 2. ``, `` 3. ``, ...
_INLINE_NUM_BOUNDARY = re.compile(r"\s(?=\d+\.\s)")


def _expand_inline_numbered_segments(parts: list[str]) -> list[str]:
    """Split segments that concatenate multiple numbered answers into one line (common LLM output)."""
    num_prefix = _nq_header_re()
    out: list[str] = []
    for seg in parts:
        seg_st = seg.strip()
        if not seg_st:
            continue
        chunks = _INLINE_NUM_BOUNDARY.split(seg_st)
        for chunk in chunks:
            c = chunk.strip()
            if not c:
                continue
            if num_prefix.match(c):
                c = num_prefix.sub("", c, count=1).strip()
            out.append(c)
    return out


def _answers_body_strip_header(body: str) -> str:
    b = body.strip()
    if b.startswith("### Answers"):
        return "\n".join(b.split("\n")[1:]).strip()
    return b


def _picked_answer_segments(num_questions: int, body: str) -> list[str]:
    """Pick ``num_questions`` plain answer strings from a multiline or inline-numbered fallback body."""
    body = _answers_body_strip_header(body.strip() or "").strip()
    if not body:
        body = "(no answer)"
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    numbered: list[str] = []
    for ln in lines:
        if _nq_header_re().match(ln):
            numbered.append(_nq_header_re().sub("", ln, count=1).strip())
        else:
            numbered.append(ln)
    numbered = _expand_inline_numbered_segments(numbered)
    if len(numbered) >= num_questions:
        picked = numbered[:num_questions]
    elif len(numbered) == 1 and num_questions > 1:
        picked = [numbered[0]] * num_questions
    else:
        picked = list(numbered)
        while len(picked) < num_questions:
            picked.append(numbered[-1] if numbered else body)
    return picked


# Default hedge aligned with ``prompt/unclear/unclear_supplement_slot_omission.txt`` patterns.
SLOT_OMISSION_HEDGE_EN = " There may be other details, but I haven't really thought them through yet."

_HEDGE_MARKERS_EN = (
    "there may be other details",
    "haven't really thought",
    "have not really thought",
    "there are probably other details",
    "nothing else comes to mind right now",
    "can't think of them right now",
    "cannot think of them right now",
    "that's what i can think of for now",
)


def _hedge_snippets_present(text: str) -> bool:
    t = text.lower()
    return any(s in t for s in _HEDGE_MARKERS_EN)


def ensure_slot_omission_multipart_hedge(oracle_plain: str, fallible_plain: str, num_questions: int) -> str:
    """
    LLM rewrites often follow ``unclear_general`` ("smallest edit") and skip the slot-omission hedge.
    Deterministically append the canonical English hedge to the first answer line that differs from oracle.
    """
    if _hedge_snippets_present(fallible_plain):
        return fallible_plain.strip()
    o_seg = _picked_answer_segments(num_questions, oracle_plain)
    f_seg = _picked_answer_segments(num_questions, fallible_plain)
    idx = next((j for j in range(num_questions) if o_seg[j].strip() != f_seg[j].strip()), num_questions - 1)
    if SLOT_OMISSION_HEDGE_EN.strip() not in f_seg[idx] and not _hedge_snippets_present(f_seg[idx]):
        f_seg[idx] = f_seg[idx].rstrip() + SLOT_OMISSION_HEDGE_EN
    return "\n".join(f"{k + 1}. {f_seg[k]}" for k in range(num_questions))


def _balance_numbered_answers(num_questions: int, body: str) -> str:
    """Ensure we have ``num_questions`` numbered lines starting with ``### Answers``."""
    picked = _picked_answer_segments(num_questions, body)
    header = "### Answers"
    out_lines = [header] + [f"{i + 1}. {picked[i]}" for i in range(num_questions)]
    return "\n".join(out_lines)


def run_clarifygpt_pipeline(
    normalized: list[dict[str, Any]],
    *,
    fallible_cfg: dict[str, Any],
    mc_user: dict[str, Any],
    mc_interviewer: dict[str, Any],
    unclear_dir: Path,
    inj_rng: random.Random,
    inference_type: str = "three_shot",
    regenerate_askcq: bool = False,
    oracle_from_llm: bool = False,
    no_synthesize: bool = False,
    mbpp_source_path: str | None = None,
    exec_timeout: float = 0.1,
    write_predict_jsonl: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Returns (task_result_rows, predict_jsonl_lines_as_dicts, clarifygpt_evaluation_bucket).
    """
    mod = load_prompt_mbpp()
    ask_shot = mod.askcq_prompt[inference_type]
    answer_shot = mod.answercq_prompt[inference_type]
    synth_shot = mod.synthesize_prompt[inference_type]

    adapter = get_task_adapter("code_requirement_clarification__clarifygpt")
    assert adapter is not None

    p_trigger = float(fallible_cfg.get("p_trigger") or 0.0)
    enabled = bool(fallible_cfg.get("enabled"))

    results: list[dict[str, Any]] = []
    predict_rows: list[dict[str, Any]] = []

    for item in normalized:
        tid = item.get("task_id")
        prompt = str(item.get("prompt") or item.get("initial_user_input") or "").strip()
        cands = item.get("candidate_codes") or []
        if not isinstance(cands, list):
            cands = []
        cands = [str(c) for c in cands if str(c).strip()]

        askcq_text = (item.get("askcq_frozen") or "").strip()
        if regenerate_askcq or not askcq_text:
            blob = build_needcq_user_blob(prompt, cands)
            askcq_text = clarifygpt_complete(shot_messages=list(ask_shot), user_blob=blob, model_cfg=mc_interviewer)
        if "### Clarifying Question" not in askcq_text:
            raise ValueError(f"askcq output missing clarifying questions header (task_id={tid!r})")

        cq_plain = parse_cq_mbpp(askcq_text)
        n_q = max(1, len([ln for ln in cq_plain.strip().split("\n") if _nq_header_re().match(ln.strip())]))

        oracle_raw = (item.get("oracle_answercq_raw") or "").strip()
        if oracle_from_llm or not oracle_raw:
            u_blob = (
                f"User Requirement:\n{prompt}\n\n### Clarifying Questions:\n{cq_plain.strip()}\n\n### Answers:\n"
            )
            resp = clarifygpt_complete(
                shot_messages=list(answer_shot),
                user_blob=u_blob,
                model_cfg=mc_interviewer,
            )
            oracle_raw = _balance_numbered_answers(n_q, resp.split("### Answers")[-1] if "### Answers" in resp else resp)

        if not oracle_raw.startswith("### Answers"):
            oracle_raw = _balance_numbered_answers(n_q, oracle_raw)

        oracle_body = "\n".join(oracle_raw.split("\n")[1:]).strip()

        ctx_item = dict(item)
        ctx_item["system_question"] = cq_plain.strip()
        ctx_item["oracle_user_answer"] = oracle_body.replace("\n", " ").strip()
        ctx = adapter.build_oracle_answer_context(ctx_item, None)

        injected = False
        err_sel = None
        rewrite_ok = True
        fallible_raw = oracle_raw
        fb_body = oracle_body
        conv_hist = str(item.get("initial_user_input") or prompt)[:12000]

        if enabled and inj_rng.random() < p_trigger:
            injected = True
            w = fallible_cfg.get("weights") or [1 / 3, 1 / 3, 1 / 3]
            err_sel = inj_rng.choices(list(UNCLEAR_ERROR_TYPES), weights=list(w))[0]
            rw = adapter.rewrite_user_answer(
                oracle_body,
                err_sel,
                {**ctx, "item": ctx_item},
                mc_user,
                conversation_history=conv_hist,
                prompt_dir=str(unclear_dir),
            )
            fb_txt = (rw.get("fallible_user_answer") or "").strip()
            rewrite_ok = bool(rw.get("ok")) and bool(fb_txt)
            if rewrite_ok:
                # Multipart CQ answers: enforce slot-omission hedge in-tool (no changes to repo unclear prompts).
                if err_sel == "slot_omission":
                    fb_txt = ensure_slot_omission_multipart_hedge(oracle_body, fb_txt, n_q)
                fallible_raw = _balance_numbered_answers(n_q, fb_txt)
                fb_body = "\n".join(fallible_raw.split("\n")[1:]).strip()
            else:
                fallible_raw = oracle_raw
                fb_body = oracle_body

        clar = parse_clarification_mbpp(askcq_text, fallible_raw)
        refined = refine_prompt_clarify(prompt, clar)
        raw_code = ""
        synth_err = None
        if not no_synthesize:
            try:
                synth_blob = build_synthesize_user_blob(refined)
                raw_code = clarifygpt_complete(
                    shot_messages=list(synth_shot),
                    user_blob=synth_blob,
                    model_cfg=mc_interviewer,
                )
                raw_code = clean_code_fence(raw_code)
            except Exception as e:  # noqa: BLE001
                synth_err = str(e)
                raw_code = ""

        eval_passed: bool | None = None
        eval_err: str | None = synth_err

        trace = {
            "needcq": {
                "prompt_excerpt": prompt[:400],
                "num_candidates": len(cands),
                "exec_results_summary": item.get("exec_results"),
            },
            "askcq_raw": askcq_text,
            "clarifying_questions_block": cq_plain.strip(),
            "oracle_answercq_raw": oracle_raw,
            "fallible_answercq_raw": fallible_raw,
            "clarification_block": clar,
            "refined_requirement": refined,
            "raw_code_completion": raw_code,
            "synthesize_error": synth_err,
            "eval_passed": eval_passed,
            "eval_error": eval_err,
        }

        row_eval = adapter.evaluate_turn(oracle_body.replace("\n", " "), fb_body.replace("\n", " "), {**ctx, "item": ctx_item})

        result_row = {
            "task_id": tid,
            "item": item,
            "oracle_user_answer": oracle_body,
            "fallible_user_answer": fb_body,
            "unclear_injected": injected,
            "unclear_error_type": err_sel,
            "rewrite_ok": rewrite_ok,
            "evaluate": row_eval,
            "clarifygpt_trace": trace,
        }
        results.append(result_row)

        predict_rows.append({"prompt": prompt, "samples": [raw_code] if raw_code else []})

    cge: dict[str, Any] = {
        "ran_execution": False,
        "predict_jsonl_written": None,
        "notes_en": "",
        "notes_zh": "",
        "exec_summary": None,
        "per_sample_execution": [],
    }

    resolved_src = (mbpp_source_path or "").strip()
    if not resolved_src and _MBPP_SOURCE_DEMO.is_file():
        resolved_src = str(_MBPP_SOURCE_DEMO.resolve())
    src = resolved_src
    if src and Path(src).is_file():
        out_path = write_predict_jsonl
        tmp_path_ctx = None
        if not out_path:
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8")
            out_path = tmp.name
            tmp_path_ctx = tmp
        path_obj = Path(out_path)
        try:
            if tmp_path_ctx:
                tmp_path_ctx.close()
            with open(path_obj, "w", encoding="utf-8") as w:
                for pr in predict_rows:
                    json.dump(pr, w, ensure_ascii=False)
                    w.write("\n")

            from tool.integrations.clarifygpt_mbpp_eval import run_mbpp_eval_clarifygpt_alignment

            summary, enriched = run_mbpp_eval_clarifygpt_alignment(
                src,
                path_obj,
                timeout=exec_timeout,
            )
            cge["ran_execution"] = True
            cge["predict_jsonl_written"] = str(path_obj.resolve()).replace("\\", "/")
            cge["exec_summary"] = summary
            cge["per_sample_execution"] = enriched
            by_tid: dict[Any, list[bool]] = {}
            for er in enriched:
                by_tid.setdefault(er.get("task_id"), []).append(bool(er.get("passed")))
            for row in results:
                tid_k = row.get("task_id")
                ps = by_tid.get(tid_k, [])
                if ps:
                    trace = row.get("clarifygpt_trace") or {}
                    if isinstance(trace, dict):
                        trace["eval_passed"] = ps[-1]
                        row["clarifygpt_trace"] = trace
        except Exception as e:  # noqa: BLE001
            cge["ran_execution"] = False
            cge["notes_en"] = f"MBPP evaluation failed: {e}"
            cge["notes_zh"] = cge["notes_en"]
            if tmp_path_ctx:
                Path(out_path).unlink(missing_ok=True)
    else:
        cge["notes_en"] = (
            "No MBPP source jsonl resolved (configure ``--mbpp-source-jsonl`` or ensure "
            "``tool/datasets/code_requirement_clarification__clarifygpt/mbpp_source_demo.jsonl`` exists); skipping MBPP execution."
        )
        cge["notes_zh"] = cge["notes_en"]

    return results, predict_rows, cge


__all__ = [
    "SLOT_OMISSION_HEDGE_EN",
    "ensure_slot_omission_multipart_hedge",
    "run_clarifygpt_pipeline",
    "_balance_numbered_answers",
    "_expand_inline_numbered_segments",
]
