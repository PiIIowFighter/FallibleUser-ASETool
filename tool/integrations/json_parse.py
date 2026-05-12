# -*- coding: utf-8 -*-
"""JSON snippets from LLM rewrite responses (reuse showcase parser)."""

from __future__ import annotations

import json
import re
from typing import Any


def parse_output_as_json(response_text: str) -> dict[str, Any]:
    try:
        return json.loads(response_text.strip())
    except json.JSONDecodeError:
        json_pattern = r"```json\s*(.*?)\s*```"
        matches = re.findall(json_pattern, response_text, re.DOTALL)
        if matches:
            try:
                return json.loads(matches[0].strip())
            except json.JSONDecodeError:
                pass
        brace_pattern = r"\{.*\}"
        matches = re.findall(brace_pattern, response_text, re.DOTALL)
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue
        return {}
