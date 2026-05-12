"""
Load relevant_user_turns.json, call the model for three FallibleUser unclear error types
per turn (general + per-type supplement), append each result as a pretty-printed JSON
object (indent=2, blank line between items). Runner mirrors TrueSim run_unclear_rewrites.py
(CLI, env vars, output shape); error types follow FallibleUser/prompt/unclear.
"""

import argparse
import json
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

from openai import OpenAI

from json_utils import parse_output_as_json

# Optional default API key — prefer TRUESIM_API_KEY or `--api-key`.
API_KEY: str = ""
# Default OpenAI-compatible endpoint; override with TRUESIM_BASE_URL or `--base-url`.
BASE_URL: str = "https://api.chatanywhere.tech/v1"
# Default model name override via TRUESIM_MODEL or `--model`.
MODEL_NAME: str = "gpt-5.2"

# Mirrors RELEVANT_REQUIREMENT_CONTEXT_FALLBACK in FallibleUser/ReqElicitGym/env/prompts.py.
RELEVANT_REQUIREMENT_CONTEXT_FALLBACK = (
    "No explicit relevant requirement context was found. Use the original answer and latest question only."
)

ERROR_TYPES: List[str] = [
    "slot_omission",
    "specificity_reduction",
    "referential_ambiguity",
]

# Matches INPUTS placeholders listed in unclear_general.txt. Avoid ``str.format`` because OUTPUT contains JSON `{` tokens.
UNCLEAR_GENERAL_PLACEHOLDERS: Tuple[str, ...] = (
    "conversation_history",
    "latest_interviewer_question",
    "original_answer",
    "error_type",
    "relevant_requirement_context",
    "target_slots",
    "primary_rewrite_target",
)


def fill_unclear_general(general: str, **values: str) -> str:
    out = general
    for name in UNCLEAR_GENERAL_PLACEHOLDERS:
        if name in values:
            out = out.replace("{" + name + "}", str(values[name]))
    return out


SYSTEM_PREAMBLE = (
    "You follow the instructions in the user message. "
    "Return ONLY a single JSON object as specified, with no markdown fences or extra text."
)


def filename_safe_model(value: str) -> str:
    """Strip characters unsafe in Windows filenames, collapse gaps."""
    s = re.sub(r'[<>:"/\\|?*\s]+', "_", (value or "").strip())
    s = re.sub(r"_+", "_", s).strip("._")
    return s or "model"


def supplement_filename(error_type: str) -> str:
    return f"unclear_supplement_{error_type}.txt"


def load_unclear_templates(prompt_dir: str) -> Tuple[str, Dict[str, str]]:
    general_path = os.path.join(prompt_dir, "unclear_general.txt")
    with open(general_path, "r", encoding="utf-8") as f:
        general = f.read()
    supplements: Dict[str, str] = {}
    for err in ERROR_TYPES:
        sp = os.path.join(prompt_dir, supplement_filename(err))
        with open(sp, "r", encoding="utf-8") as f:
            supplements[err] = f.read()
    return general, supplements


def model_call(
    system_prompt: str,
    user_prompt: str,
    model_config: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    if model_config.get("base_url"):
        client = OpenAI(
            api_key=model_config["api_key"],
            base_url=model_config["base_url"],
        )
    else:
        client = OpenAI(api_key=model_config["api_key"])
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_config["model_name"],
                messages=messages,
                temperature=model_config["temperature"],
                max_tokens=model_config["max_tokens"],
                timeout=model_config["timeout"],
            )
            text = (response.choices[0].message.content or "").strip()
            return parse_output_as_json(text), text
        except Exception as e:  # noqa: BLE001
            print(f"[FallibleUser showcase] model call error: {e}")
            if attempt == 2:
                return {}, ""
            time.sleep(2.0)
    return {}, ""


def select_indices_for_mode(n_nonempty: int, mode: str) -> List[int]:
    if n_nonempty == 0:
        return []
    if mode == "test":
        return [0]
    if mode == "top3":
        return list(range(min(3, n_nonempty)))
    if mode == "sample":
        return list(range(min(20, n_nonempty)))
    if mode == "full":
        return list(range(n_nonempty))
    raise ValueError(f"Unknown mode: {mode}")


def relevant_context_for_record(rec: Dict[str, Any]) -> str:
    ctx = rec.get("relevant_requirement_context")
    if isinstance(ctx, str) and ctx.strip():
        return ctx.strip()
    return RELEVANT_REQUIREMENT_CONTEXT_FALLBACK


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    default_in = os.path.join(root, "..", "data", "relevant_user_turns.json")
    default_prompt_dir = os.path.join(root, "..", "prompt", "unclear")
    default_out = os.path.normpath(
        os.path.join(root, "..", "tool", "output", "showcase__unclear_rewrites", "cases")
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=os.path.normpath(default_in))
    ap.add_argument("--output-dir", default=default_out)
    ap.add_argument(
        "--prompt-dir",
        default=os.path.normpath(default_prompt_dir),
        help="Directory containing unclear_general.txt and unclear_supplement_*.txt",
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=["test", "top3", "sample", "full"],
    )
    ap.add_argument(
        "--api-key",
        default="",
        help="Defaults to constants in this file or TRUESIM_API_KEY.",
    )
    ap.add_argument(
        "--base-url",
        default=None,
        help=(
            "If omitted, read TRUESIM_BASE_URL from the environment, else fall back to BASE_URL defined here "
            f"(currently {BASE_URL!r})."
        ),
    )
    ap.add_argument(
        "--model",
        default=None,
        help="If omitted, read TRUESIM_MODEL from the environment, else MODEL_NAME in this file.",
    )
    ap.add_argument(
        "--temperature", type=float, default=float(os.environ.get("TRUESIM_TEMPERATURE", "0.2"))
    )
    ap.add_argument(
        "--max-tokens", type=int, default=int(os.environ.get("TRUESIM_MAX_TOKENS", "1024"))
    )
    ap.add_argument(
        "--timeout", type=float, default=float(os.environ.get("TRUESIM_TIMEOUT", "120"))
    )
    ap.add_argument(
        "--target-slots",
        default="",
        help="Replaces {target_slots} in the prompt for the whole run (default empty).",
    )
    ap.add_argument(
        "--primary-rewrite-target",
        default="",
        help="Replaces {primary_rewrite_target} in the prompt; leave empty if unused.",
    )
    args = ap.parse_args()

    api_key = (
        (args.api_key or "").strip()
        or (os.environ.get("TRUESIM_API_KEY", "") or "").strip()
        or (API_KEY or "").strip()
    )
    if not api_key:
        raise SystemExit(
            "Set API_KEY near the top of run_showcase_unclear_rewrites.py, export TRUESIM_API_KEY, "
            "or pass --api-key."
        )
    base_url = (
        ((args.base_url or "").strip() if args.base_url is not None else "")
        or (os.environ.get("TRUESIM_BASE_URL", "") or "").strip()
        or BASE_URL
    )
    model_name = (
        ((args.model or "").strip() if args.model is not None else "")
        or (os.environ.get("TRUESIM_MODEL", "") or "").strip()
        or (MODEL_NAME or "").strip()
    )
    if not model_name:
        raise SystemExit(
            "Populate MODEL_NAME in run_showcase_unclear_rewrites.py, export TRUESIM_MODEL, or pass --model."
        )

    with open(args.input, "r", encoding="utf-8") as f:
        records: List[Dict[str, Any]] = json.load(f)

    nonempty_idx = [i for i, r in enumerate(records) if (r.get("user") or "").strip()]
    indices = select_indices_for_mode(len(nonempty_idx), args.mode)
    chosen = [nonempty_idx[j] for j in indices]

    general, supplements = load_unclear_templates(args.prompt_dir)
    safe_target_slots = args.target_slots if args.target_slots is not None else ""
    safe_primary_target = (
        (args.primary_rewrite_target or "").strip()
        if args.primary_rewrite_target is not None
        else ""
    )

    model_config = {
        "api_key": api_key,
        "base_url": base_url,
        "model_name": model_name,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"fallible_showcase_rewrite_{filename_safe_model(model_name)}_{args.mode}_{ts}.jsonl"
    out_path = os.path.join(args.output_dir, out_name)
    os.makedirs(args.output_dir, exist_ok=True)

    print(
        f"Model={model_name}, mode={args.mode}, total_nonempty={len(nonempty_idx)}, "
        f"selected={len(chosen)} -> {out_path}"
    )

    for pos, rec_i in enumerate(chosen):
        rec = records[rec_i]
        original = (rec.get("user") or "").strip()
        history = rec.get("conversation_history") or "No previous conversation."
        question = rec.get("interviewer") or ""
        rel_ctx = relevant_context_for_record(rec)
        out_row: Dict[str, Any] = {
            "id": f"{rec.get('task_id', '')}__turn_{rec.get('turn', 0)}",
            "task_id": rec.get("task_id", ""),
            "task_name": rec.get("task_name", ""),
            "turn": rec.get("turn", 0),
            "interviewer": question,
            "original_answer": original,
            "conversation_history": history,
            "rewrites": {},
        }

        for err in ERROR_TYPES:
            user_filled = (
                fill_unclear_general(
                    general,
                    conversation_history=history,
                    latest_interviewer_question=question,
                    original_answer=original,
                    error_type=err,
                    relevant_requirement_context=rel_ctx,
                    target_slots=safe_target_slots,
                    primary_rewrite_target=safe_primary_target,
                )
                + "\n\n"
                + supplements[err]
            )
            parsed, raw = model_call(SYSTEM_PREAMBLE, user_filled, model_config)
            if parsed and "rewritten_answer" in parsed:
                out_row["rewrites"][err] = {
                    "rewritten_answer": parsed.get("rewritten_answer", ""),
                    "applied_error_type": parsed.get("applied_error_type", err),
                    "raw_response": raw,
                }
            else:
                out_row["rewrites"][err] = {
                    "error": "parse_failed_or_empty",
                    "raw_response": raw,
                }

        with open(out_path, "a", encoding="utf-8") as outf:
            outf.write(json.dumps(out_row, ensure_ascii=False, indent=2) + "\n\n")
        print(f"  [{pos + 1}/{len(chosen)}] {out_row['id']}")

    print("Done.")


if __name__ == "__main__":
    main()
