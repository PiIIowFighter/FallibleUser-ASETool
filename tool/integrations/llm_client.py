# -*- coding: utf-8 -*-
"""OpenAI-compatible chat client for tool integrations."""

from __future__ import annotations

from openai import OpenAI

from tool.utils import DEFAULT_BASE_URL, normalize_base_url


def chat_completion(
    *,
    api_key: str,
    base_url: str | None,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 120.0,
) -> str:
    bu = normalize_base_url((base_url or "").strip() or DEFAULT_BASE_URL)
    client = OpenAI(api_key=api_key, base_url=bu)
    r = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return (r.choices[0].message.content or "").strip()
