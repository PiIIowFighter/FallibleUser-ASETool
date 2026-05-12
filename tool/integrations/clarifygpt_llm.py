# -*- coding: utf-8 -*-
"""Few-shot ClarifyGPT-style chat using OpenAI-compatible API."""

from __future__ import annotations

from typing import Any

from tool.integrations.llm_client import chat_completion


def clarifygpt_shot_to_messages(
    shot_messages: list[dict[str, str]],
    final_user_content: str,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = [{"role": m["role"], "content": str(m["content"])} for m in shot_messages]
    out.append({"role": "user", "content": final_user_content})
    return out


def clarifygpt_complete(
    *,
    shot_messages: list[dict[str, str]],
    user_blob: str,
    model_cfg: dict[str, Any],
) -> str:
    """Call chat completion with ClarifyGPT few-shot prefix + ``user_blob`` as final user message."""
    messages = clarifygpt_shot_to_messages(shot_messages, user_blob)
    api_key = (model_cfg.get("api_key") or "").strip()
    if not api_key:
        raise ValueError("api_key is required")
    model = (model_cfg.get("model") or model_cfg.get("user_model") or "").strip()
    if not model:
        raise ValueError("model is required")
    return chat_completion(
        api_key=api_key,
        base_url=model_cfg.get("base_url"),
        model=model,
        messages=messages,
        temperature=float(model_cfg.get("temperature", 0.2)),
        max_tokens=int(model_cfg.get("max_tokens", 2048)),
        timeout=float(model_cfg.get("timeout", 120.0)),
    )


def build_needcq_user_blob(prompt: str, candidate_codes: list[str]) -> str:
    buf = []
    buf.append(f"User Requirement:\n{prompt.strip()}")
    body = "".join(f"Solution {idx}:\n{c.strip()}\n" for idx, c in enumerate(candidate_codes))
    if body.strip():
        buf.append(body.strip())
    return "\n".join(buf)


def build_answercq_user_blob(requirement_prompt: str, clarifying_cq_block: str) -> str:
    return (
        f"User Requirement:\n{requirement_prompt.strip()}\n\n"
        f"### Clarifying Questions:\n{clarifying_cq_block.strip()}\n\n"
        "### Answers:\n{{insert answers here}}"
    )


def build_synthesize_user_blob(refined_prompt: str) -> str:
    return f"User Requirement:\n{refined_prompt.strip()}"
