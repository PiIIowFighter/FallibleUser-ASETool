# -*- coding: utf-8 -*-
"""Single-turn unclear rewrite using prompt/unclear templates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tool.integrations.json_parse import parse_output_as_json
from tool.integrations.llm_client import chat_completion
from tool.utils import REPO_ROOT

UNCLEAR_GENERAL_PLACEHOLDERS = (
    "conversation_history",
    "latest_interviewer_question",
    "original_answer",
    "error_type",
    "relevant_requirement_context",
    "target_slots",
    "primary_rewrite_target",
)

SYSTEM_PREAMBLE = (
    "You follow the instructions in the user message. "
    "Return ONLY a single JSON object as specified, with no markdown fences or extra text."
)

RELEVANT_REQUIREMENT_CONTEXT_FALLBACK = (
    "No explicit relevant requirement context was found. Use the original answer and latest question only."
)


def fill_unclear_general(general: str, **values: str) -> str:
    out = general
    for name in UNCLEAR_GENERAL_PLACEHOLDERS:
        if name in values:
            out = out.replace("{" + name + "}", str(values[name]))
    return out


def supplement_filename(error_type: str) -> str:
    return f"unclear_supplement_{error_type}.txt"


def load_unclear_templates(prompt_dir: Path) -> tuple[str, dict[str, str]]:
    general_path = prompt_dir / "unclear_general.txt"
    general = general_path.read_text(encoding="utf-8")
    supplements: dict[str, str] = {}
    for err in ("slot_omission", "specificity_reduction", "referential_ambiguity"):
        sp = prompt_dir / supplement_filename(err)
        supplements[err] = sp.read_text(encoding="utf-8")
    return general, supplements


def rewrite_oracle_answer_once(
    *,
    error_type: str,
    oracle_user_answer: str,
    system_question: str = "",
    required_information: list[str] | None = None,
    task_type: str = "generic_user_answer",
    conversation_history: str = "",
    model_config: dict[str, Any],
    prompt_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Returns dict with fallible_user_answer, details (model JSON), raw_text, error_type.
    """
    if error_type not in ("slot_omission", "specificity_reduction", "referential_ambiguity"):
        raise ValueError(f"unsupported error_type: {error_type}")
    pdir = prompt_dir or (REPO_ROOT / "prompt" / "unclear")
    general, supplements = load_unclear_templates(Path(pdir))
    ctx = conversation_history.strip() or "No prior conversation."
    rq = RELEVANT_REQUIREMENT_CONTEXT_FALLBACK
    if required_information:
        rq = "\n".join(str(x).strip() for x in required_information if str(x).strip())
    target_slots = rq if rq != RELEVANT_REQUIREMENT_CONTEXT_FALLBACK else ""
    user_prompt = supplements[error_type] + "\n\n" + fill_unclear_general(
        general,
        conversation_history=ctx,
        latest_interviewer_question=system_question.strip() or "(no explicit question)",
        original_answer=oracle_user_answer.strip(),
        error_type=error_type,
        relevant_requirement_context=rq,
        target_slots=target_slots,
        primary_rewrite_target="",
    )

    cfg = dict(model_config)
    raw = chat_completion(
        api_key=str(cfg["api_key"]),
        base_url=cfg.get("base_url"),
        model=str(cfg.get("model") or cfg.get("user_model") or ""),
        messages=[
            {"role": "system", "content": SYSTEM_PREAMBLE},
            {"role": "user", "content": user_prompt},
        ],
        temperature=float(cfg.get("temperature", 0.2)),
        max_tokens=int(cfg.get("max_tokens", 1024)),
        timeout=float(cfg.get("timeout", 120)),
    )

    parsed = parse_output_as_json(raw)
    fallible = (
        parsed.get("rewritten_answer")
        or parsed.get("unclear_answer")
        or parsed.get("rewritten_user_answer")
        or parsed.get("answer")
        or ""
    )
    if isinstance(fallible, dict):
        fallible = json.dumps(fallible, ensure_ascii=False)
    return {
        "ok": bool(str(fallible).strip()),
        "fallible_user_answer": str(fallible).strip(),
        "error_type": error_type,
        "task_type": task_type,
        "details": parsed,
        "raw_text": raw,
    }
