import json
import re
from typing import Any, Dict


def parse_output_as_json(response_text: str) -> Dict[str, Any]:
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


def build_prior_history_text(
    task_conversation: list, current_turn: int
) -> str:
    prior = [c for c in task_conversation if c.get("turn", 0) < current_turn]
    prior.sort(key=lambda x: x.get("turn", 0))
    if not prior:
        return "No previous conversation."
    parts: list = []
    for c in prior:
        iv = c.get("interviewer", "")
        u = c.get("user", "")
        parts.append(f"Interviewer: {iv}\n\nUser: {u}\n")
    return "\n".join(parts).strip()
