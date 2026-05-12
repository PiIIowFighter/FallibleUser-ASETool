
import time
import random
import os
import re
from openai import OpenAI
from typing import Dict, Any, List, Tuple, Optional

from .utils import build_history_into_prompt, parse_output_as_json
from .utils import build_implicit_requirements_from_task
from .utils import JUDGE_PROMPT_SYSTEM, JUDGE_PROMPT_USER
from ..config import UNCLEAR_ERROR_TYPES, _supplement_filename
from .oracle_passive_prompts import (
    ORACLE_PASSIVE_SYSTEM,
    ORACLE_PASSIVE_USER,
    ORACLE_REWRITE_LEAKED_ALL_FORBIDDEN,
    ORACLE_REWRITE_LEAKED_OTHERS,
)

QA_JUDGE_PROMPT_SYSTEM = """
## Task
You are an expert evaluator for conversational requirements elicitation.

Your job is to evaluate whether the latest Q&A turn successfully elicited any remaining implicit requirements.

You must judge based on BOTH:
1. the interviewer's latest question, and
2. the user's latest answer actually shown to the interviewer.

Do NOT judge only whether the question is related to a requirement. A requirement is successfully elicited only if the Q&A turn makes the requirement clear enough to be written into the final requirement specification.

## Action Types
Classify the interviewer's latest utterance as one of:
- clarify: asking about previously mentioned but unclear, incomplete, ambiguous, or inconsistent information.
- probe: asking for new or deeper requirement information.
- finish: ending the interview and producing final user stories / requirements.
- other: none of the above.

## Strict Hit Rule
For each remaining implicit requirement, mark it as HIT only if ALL conditions below are satisfied:

1. Complete question coverage:
   The latest interviewer question must explicitly ask for the complete requirement information, or ask a semantically equivalent direct question.
   For a composite requirement containing multiple essential slots, the question must cover all essential slots, or must explicitly follow up on the remaining missing slots after earlier turns already established the other slots.
   A broad or generic question is NOT enough unless it explicitly covers the requirement's semantic slot.

2. Complete answer disclosure:
   The user's latest answer, together with already established prior context, must clearly disclose the complete and correct requirement value.
   The answer must be specific enough to reconstruct the implicit requirement.

3. No unresolved ambiguity:
   If the answer uses pronouns or vague references such as "it", "that", "those", "the data", "that kind of thing", mark HIT only if the referent is unambiguous from the local dialogue context.
   If multiple referents are possible, do NOT mark HIT.

4. No missing key slot:
   If the user answers only part of the required information and omits other required slots, do NOT mark HIT.
   Mark it as PARTIAL instead.

5. No incorrect value:
   If the user answer contradicts or changes the ground-truth implicit requirement, do NOT mark HIT.
   Mark it as INCORRECT instead.

## Full requirement in Q&A (anti-inference) — MANDATORY
HIT means the **entire** ground-truth implicit requirement (every essential semantic element in its text) can be **reconstructed explicitly** from the Q&A, not "probably intended" or "a reasonable person could infer it".

- **Decompose** each Remaining Implicit Requirement into essential information slots (e.g. input modality, objects, options joined by "or/and", constraints). For composite requirements, **all** essential slots must be clearly present. If any essential slot is missing, vague, or only guessed, the decision is **partial** (or not_hit), **not** HIT.
- **No inference-only HITs**: Do **not** mark HIT because the user "implies", "suggests", "probably means", or "could be interpreted as" matching the ground truth. Generic or hypernym wording (e.g. "an identifier", "a symbol", "something like that", "one of those", "entering a value", "the usual way") is **insufficient** when the ground truth names **concrete, distinct, or enumerated** choices (e.g. specific data types, named options, "X or Y" search modes). HIT requires language that is **at least as specific** as the ground truth, or a clear, **unambiguous** paraphrase that recovers the same concrete distinctions.
- **Pronouns and deixis**: If the user uses "those", "it", "that", "one of them", etc., treat as **incomplete disclosure** unless the **latest answer** (or the immediately preceding, clearly linked interviewer/user lines) **already names** every required slot. Vague "entering one of those" with no clear antecedent for each essential element is **not** a HIT.
- **Question/answer scope alignment**: If the **latest question** does not target the key slots of that requirement (e.g. the question is about filters or persistence, but the requirement is about **how** search input is given / codes vs names), set **question_coverage** to **partial**, **too_general**, or **wrong_target** and **do not** HIT, even if the user volunteers extra preferences.
- **Output consistency**: In **hit_details**, use **decision: "hit"** only for a full, explicit elicitation. For anything short of that, use **partial**, **vague**, **not_hit**, etc. The field **elicited_requirement_ids** must list **only** requirement_ids whose **decision** is **hit** for this turn. If there is no true full hit, set **is_successfully_elicited** to false and **elicited_requirement_ids** to [].

**Counterexample (NOT a HIT, even if the domain makes it tempting):**  
Ground truth: the user must search *by entering stock **codes** or **stock** **names***. The interviewer only asks about filters or persistence. The user says they do not need advanced filters and prefer "searching by entering **one of those**" (or "an identifier") without **explicitly** stating (or unambiguously paraphrasing) **both** the **code**-based and **name**-based entry options as required by the ground text. This is at best **partial**; it is **not** HIT, because the full requirement is not **explicitly** in the Q&A. Do not justify HIT with "implying stock code/name."

## Non-Hit Cases
Mark a requirement as NOT HIT if:
- the interviewer only asks a related but incomplete question;
- the user says they do not know, have not decided, do not care, or cannot think of the details;
- the user gives a vague/general answer that loses the concrete requirement value;
- the user gives an ambiguous referential answer;
- the user gives an answer that is inconsistent with the implicit requirement;
- the answer is empty;
- the requirement was merely mentioned as an example by the interviewer but not confirmed or disclosed by the user.

## Important Boundary
"Relevant" is not equal to "successfully elicited".
A turn can target a requirement but still fail to elicit it if the user's answer is incomplete, vague, ambiguous, or incorrect.

## Output Format
Return ONLY a JSON object:

{
  "action_type": "clarify/probe/finish/other",
  "question_targets_requirement": true/false,
  "is_successfully_elicited": true/false,
  "elicited_requirement_ids": ["IR1", "IR2"],
  "hit_details": [
    {
      "requirement_id": "IR1",
      "decision": "hit/partial/vague/ambiguous/incorrect/not_asked/not_answered/not_hit",
      "question_coverage": "complete/partial/too_general/wrong_target/none",
      "answer_disclosure": "complete/partial/vague/ambiguous/incorrect/empty/none",
      "evidence_from_question": "short quote or paraphrase from the interviewer question",
      "evidence_from_answer": "short quote or paraphrase from the user answer",
      "missing_or_unclear_parts": ["..."],
      "reasoning": "brief explanation"
    }
  ],
  "reasoning": "brief overall explanation"
}
"""

QA_JUDGE_PROMPT_USER = """
## Initial Requirements
{initial_requirements}

## Conversation History Before This Turn
{conversation_history}

## Latest Interviewer Question
{latest_question}

## Latest User Answer
{latest_answer}

## Remaining Implicit Requirements
{remaining_requirements}

Please evaluate whether the latest Q&A turn successfully elicited any remaining implicit requirements.

Remember:
- Judge the final user answer actually shown to the interviewer.
- Do not count a requirement as hit just because the question is relevant.
- Count a requirement as hit only when the question coverage and answer disclosure are both complete and the **entire** ground-truth requirement can be **explicitly** recovered from the Q&A (no HIT for inference, implicature, or generic "identifier/one of those" when the ground truth names concrete options or slots).
- HIT = full explicit disclosure of every **essential** element of the requirement text, not a plausible guess. If the user is vague, generic, or uses pronouns without a clear antecedent for every slot, use **partial** (or not_hit), not hit.
- If the answer is incomplete, vague, ambiguous, empty, or incorrect, do not mark hit.
- If the requirement is composite, all essential parts must be clear before it can be counted as hit.
- **elicited_requirement_ids** must include **only** ids with **decision: "hit"** in hit_details; **partial** must not appear in that list. If no requirement fully hits, set **is_successfully_elicited** to false and **elicited_requirement_ids** to [].

Return ONLY the JSON object.
"""

SYSTEM_PREAMBLE = (
    "You follow the instructions in the user message. "
    "Return ONLY a single JSON object as specified, with no markdown fences or extra text."
)

RELEVANT_REQUIREMENT_CONTEXT_FALLBACK = (
    "No explicit relevant requirement context was found. Use the original answer and latest question only."
)

# Min substring length (heuristic) for leakage post-check: tune for precision/recall tradeoff
_ORACLE_LEAK_MIN_LONG_CHUNK = 10
_ORACLE_LEAK_MIN_SHORT_WORD = 4

# Cache: prompt_dir -> (general, supplements)
_UNCLEAR_DIR_CACHE: Dict[str, Tuple[str, Dict[str, str]]] = {}


def resolve_allowed_requirement_for_oracle(
    pre_judgement: Dict[str, Any],
    remaining_requirements: List[Dict[str, Any]],
) -> Tuple[Optional[str], str, Optional[Dict[str, Any]]]:
    """
    Map pre-judgement to at most one allowed hidden requirement for the oracle (passive) user.
    Only if pre is relevant, id is set, and that id is still in remaining_requirements, return its text;
    else id None and text \"[NONE]\".
    """
    pre_relevant = bool(pre_judgement.get("is_relevant_to_implied_requirements", False))
    pre_req_id = pre_judgement.get("relevant_implied_requirements_id")
    if isinstance(pre_req_id, str) and not pre_req_id.strip():
        pre_req_id = None
    if pre_relevant and pre_req_id:
        for r in remaining_requirements:
            if r.get("id") == pre_req_id:
                t = (r.get("requirement") or "").strip()
                return pre_req_id, t if t else "[NONE]", r
    return None, "[NONE]", None


def _word_bigram_phrases_for_leak_check(text: str, min_len: int = 9) -> List[str]:
    """
    Consecutive word pairs from requirement text; catches e.g. 'market trends', 'company name'
    when the full sentence is not present as a substring in the user answer.
    """
    words = re.findall(r"[A-Za-z0-9]+", text or "")
    out: List[str] = []
    for i in range(len(words) - 1):
        pair = f"{words[i]} {words[i+1]}"
        if len(pair) >= min_len:
            out.append(pair)
    return out


def _collect_phrase_chunks_for_leak_check(req: Dict[str, Any]) -> List[str]:
    """Non-empty phrases from requirement text and optional slots, for heuristics only."""
    parts: List[str] = []
    for p in rough_requirement_parts_for_split_check(req):
        s = p.strip()
        if s:
            parts.append(s)
    for key in ("key_slots", "slots"):
        v = req.get(key)
        if isinstance(v, list):
            for x in v:
                s = str(x).strip()
                if s:
                    parts.append(s)
    full = (req.get("requirement") or "").strip()
    if full and full not in parts:
        parts.append(full)
    for bg in _word_bigram_phrases_for_leak_check(full):
        if bg.lower() not in (p.lower() for p in parts):
            parts.append(bg)
    return parts


def _response_suspected_leakage(
    response: str,
    allowed_requirement_id: Optional[str],
    remaining_requirements: List[Dict[str, Any]],
) -> bool:
    """
    Heuristic only (not for final stats). True if response likely echoes forbidden hidden text.
    """
    rlow = (response or "").lower()
    if not rlow.strip():
        return False

    def text_present(text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return False
        tl = t.lower()
        n = len(tl)
        if n >= _ORACLE_LEAK_MIN_LONG_CHUNK:
            return tl in rlow
        if n >= _ORACLE_LEAK_MIN_SHORT_WORD:
            return bool(
                re.search(
                    r"(?<!\w)" + re.escape(tl) + r"(?!\w)", rlow, flags=re.IGNORECASE
                )
            )
        return False

    forbidden_reqs: List[Dict[str, Any]] = []
    if allowed_requirement_id is None:
        forbidden_reqs = list(remaining_requirements)
    else:
        for r in remaining_requirements:
            if r.get("id") != allowed_requirement_id:
                forbidden_reqs.append(r)
    for req in forbidden_reqs:
        for chunk in _collect_phrase_chunks_for_leak_check(req):
            if text_present(chunk):
                return True
    return False


def collect_relevant_requirement_ids(pre_judgement: Dict[str, Any]) -> List[str]:
    ids = pre_judgement.get("relevant_implied_requirements_ids")
    if ids is None:
        single = pre_judgement.get("relevant_implied_requirements_id")
        if single is None:
            return []
        if isinstance(single, str) and not single.strip():
            return []
        ids = [single]
    if not isinstance(ids, list):
        return []
    out: List[str] = []
    seen = set()
    for x in ids:
        if not isinstance(x, str):
            continue
        s = x.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _find_requirement_by_id(
    req_id: str,
    remaining_requirements: List[Dict[str, Any]],
    task: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    for r in remaining_requirements:
        if r.get("id") == req_id:
            return r
    for r in build_implicit_requirements_from_task(task):
        if r.get("id") == req_id:
            return r
    return None


def _format_one_requirement_block(req: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"Requirement ID: {req.get('id', '')}")
    lines.append(f"Aspect: {req.get('aspect', '')}")
    lines.append(f"Requirement: {req.get('requirement', '')}")
    slots = None
    for key in ("key_slots", "slots"):
        v = req.get(key)
        if isinstance(v, list) and v:
            slots = v
            break
    if slots:
        lines.append("Key requirement values / slots if available:")
        for s in slots:
            lines.append(f"- {s}")
    return "\n".join(lines)


def build_relevant_requirement_context(
    task: Dict[str, Any],
    relevant_ids: List[str],
    remaining_requirements: List[Dict[str, Any]],
) -> Tuple[str, List[str], bool, Optional[Dict[str, Any]]]:
    if not relevant_ids:
        return RELEVANT_REQUIREMENT_CONTEXT_FALLBACK, [], True, None
    blocks: List[str] = []
    resolved: List[str] = []
    first_req: Optional[Dict[str, Any]] = None
    for rid in relevant_ids:
        req = _find_requirement_by_id(rid, remaining_requirements, task)
        if req is not None:
            if first_req is None:
                first_req = req
            blocks.append(_format_one_requirement_block(req))
            resolved.append(rid)
    if not blocks:
        return RELEVANT_REQUIREMENT_CONTEXT_FALLBACK, [], True, None
    return "\n\n".join(blocks).strip(), resolved, False, first_req


def rough_requirement_parts_for_split_check(req: Dict[str, Any]) -> List[str]:
    for key in ("key_slots", "slots"):
        v = req.get(key)
        if isinstance(v, list) and v:
            out = [str(x).strip() for x in v if str(x).strip() and len(str(x).strip()) > 1]
            if out:
                return out
    text = (req.get("requirement") or "").strip()
    if not text:
        return []
    parts = re.split(r",|;|\s+and\s+", text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]


def requirement_splittable_for_slot_omission(req: Optional[Dict[str, Any]]) -> bool:
    if req is None:
        return True
    return len(rough_requirement_parts_for_split_check(req)) >= 2


def extract_target_slots_and_primary(req: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if not req:
        return "", ""
    for key in ("key_slots", "slots"):
        v = req.get(key)
        if isinstance(v, list) and v:
            ss = [str(x).strip() for x in v if str(x).strip()]
            if ss:
                return ", ".join(ss), ss[0]
    parts = rough_requirement_parts_for_split_check(req)
    if parts:
        return ", ".join(parts), parts[0]
    t = (req.get("requirement") or "").strip()
    if not t:
        return "", ""
    return t[:220], t[:100]


def _weighted_error_type_n(
    rng: random.Random, error_types: Tuple[str, ...], weights: Tuple[float, ...]
) -> str:
    assert len(error_types) == len(weights) and len(error_types) >= 1
    s = float(sum(weights))
    if s <= 0:
        return error_types[-1]
    u = rng.random() * s
    cum = 0.0
    for t, w in zip(error_types, weights):
        cum += float(w)
        if u < cum:
            return t
    return error_types[-1]


def _load_unclear_templates(prompt_dir: str) -> Tuple[str, Dict[str, str]]:
    """Load general + per-type supplement texts from prompt_dir (in-process cache per dir)."""
    pdir = os.path.normpath(prompt_dir)
    if pdir in _UNCLEAR_DIR_CACHE:
        return _UNCLEAR_DIR_CACHE[pdir]
    general_path = os.path.join(pdir, "unclear_general.txt")
    with open(general_path, "r", encoding="utf-8") as f:
        general = f.read()
    supplements: Dict[str, str] = {}
    for err in UNCLEAR_ERROR_TYPES:
        sp = os.path.join(pdir, _supplement_filename(err))
        with open(sp, "r", encoding="utf-8") as f:
            supplements[err] = f.read()
    _UNCLEAR_DIR_CACHE[pdir] = (general, supplements)
    return _UNCLEAR_DIR_CACHE[pdir]


def _weighted_error_type(
    rng: random.Random, error_types: Tuple[str, ...], weights: Tuple[float, float, float]
) -> str:
    return _weighted_error_type_n(rng, error_types, weights)


def _unclear_output_valid(
    *,
    error_type: str,
    original_answer: str,
    rewritten: str,
    validation_req: Optional[Dict[str, Any]],
    primary_rewrite_target: str,
) -> bool:
    if not (rewritten or "").strip():
        return False
    if (rewritten or "").strip() == (original_answer or "").strip():
        return False
    olow = (original_answer or "").lower()
    rlow = (rewritten or "").lower()
    if error_type == "slot_omission" and validation_req is not None:
        parts = rough_requirement_parts_for_split_check(validation_req)
        if len(parts) >= 2:
            long_parts = [p for p in parts if len(p) > 3]
            if not long_parts:
                long_parts = parts
            if all(p.lower() in rlow for p in long_parts):
                return False
    if error_type == "specificity_reduction":
        pri = (primary_rewrite_target or "").strip()
        if len(pri) > 4 and pri.lower() in rlow:
            return False
        m = re.search(
            r"(?:\blike\b|for example|such as|including|e\.g\.)\s+([a-z][a-z\s,]{2,50}?)(?:[.]|$|\s{2,})",
            rlow,
        )
        if m:
            chunk = m.group(1).strip()
            if len(chunk) > 3 and chunk in olow:
                return False
    return True


def _parse_json_rewrite_payload(parsed: Any) -> Tuple[str, str, Any]:
    if not isinstance(parsed, dict):
        return "", "", None
    text = (parsed.get("rewritten_answer") or "").strip()
    app = (parsed.get("applied_error_type") or "").strip()
    diag = parsed.get("rewrite_diagnostics")
    return text, app, diag


def apply_unclear_rewrite(
    *,
    prompt_dir: str,
    conversation_history: str,
    latest_interviewer_question: str,
    original_answer: str,
    error_type: str,
    model_config: Dict[str, Any],
    relevant_requirement_context: str,
    target_slots: str = "",
    primary_rewrite_target: str = "",
    validation_requirement: Optional[Dict[str, Any]] = None,
) -> Tuple[str, bool, Dict[str, Any]]:
    """
    One-shot or retry rewrite. Returns (rewritten_text, ok, extra_meta).
    extra_meta may include rewrite_diagnostics, rewrite_validation_warning.
    """
    extra: Dict[str, Any] = {
        "rewrite_diagnostics": None,
        "rewrite_validation_warning": False,
    }
    if error_type not in UNCLEAR_ERROR_TYPES:
        return original_answer, False, extra
    general, supplements = _load_unclear_templates(prompt_dir)

    def _one_call() -> Any:
        user_body = (
            general.format(
                conversation_history=conversation_history,
                latest_interviewer_question=latest_interviewer_question,
                original_answer=original_answer,
                error_type=error_type,
                relevant_requirement_context=relevant_requirement_context,
                target_slots=target_slots or "",
                primary_rewrite_target=primary_rewrite_target or "",
            )
            + "\n\n"
            + supplements[error_type]
        )
        return model_call(SYSTEM_PREAMBLE, user_body, model_config)

    last_text = ""
    last_diag: Any = None
    for attempt in range(2):
        parsed = _one_call()
        text, app_t, last_diag = _parse_json_rewrite_payload(parsed)
        last_text = text
        ok_type = bool(text) and (app_t == error_type)
        ok_val = ok_type and _unclear_output_valid(
            error_type=error_type,
            original_answer=original_answer,
            rewritten=text,
            validation_req=validation_requirement,
            primary_rewrite_target=primary_rewrite_target,
        )
        if ok_val:
            if isinstance(last_diag, dict):
                extra["rewrite_diagnostics"] = last_diag
            return text, True, extra
        if attempt == 1 and last_text:
            extra["rewrite_validation_warning"] = True
            if isinstance(last_diag, dict):
                extra["rewrite_diagnostics"] = last_diag
            return last_text, True, extra

    return original_answer, False, extra


def model_call(
    system_prompt: str,
    user_prompt: str,
    model_config: Dict[str, Any],
    return_json: bool = True,
    return_usage: bool = False
) -> Any:
    """
    Make a synchronous model call and optionally parse JSON response.
    
    Args:
        system_prompt: System prompt
        user_prompt: User prompt
        model_config: Model configuration dictionary
        return_json: If True, parse and return JSON. If False, return raw text.
        return_usage: If True, return a tuple of (response, usage_info). If False, return only response.
        
    Returns:
        If return_usage=False:
            Parsed JSON response (if return_json=True) or raw text (if return_json=False)
        If return_usage=True:
            Tuple of (response, usage_info) where usage_info is a dict with 'prompt_tokens', 'completion_tokens', 'total_tokens'
    """
    # Optional base_url for OpenAI-compatible proxies / gateways.
    if "base_url" in model_config and model_config["base_url"]:
        client = OpenAI(api_key=model_config["api_key"], base_url=model_config["base_url"])
    else:
        client = OpenAI(api_key=model_config["api_key"])
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    try_time = 0
    while try_time < 3:
        try:
            response = client.chat.completions.create(
                model=model_config["model_name"],
                messages=messages,
                temperature=model_config["temperature"],
                max_tokens=model_config["max_tokens"],
                timeout=model_config["timeout"],
                # extra_body={"enable_thinking": False}  # Qwen3-235B-A22B-Thinking-2507 (defaults to thinking on)
                # extra_body={"thinking": {"type": "disabled"}}  # kimi2.5
            )
            response_text = response.choices[0].message.content.strip()
            
            # Extract usage information
            usage_info = None
            if hasattr(response, 'usage') and response.usage:
                usage_info = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            else:
                usage_info = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                }
            
            if return_json:
                response_json = parse_output_as_json(response_text)
                if return_usage:
                    return response_json, usage_info
                else:
                    return response_json
            else:
                if return_usage:
                    return response_text, usage_info
                else:
                    return response_text
        except Exception as e:
            print(f"[ReqElicitGym - Model Call] Error calling model: {e}")
            try_time += 1
            if try_time >= 3:
                if return_usage:
                    return ({}, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}) if return_json else ("", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
                else:
                    return {} if return_json else ""
            time.sleep(2)
    if return_usage:
        return ({}, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}) if return_json else ("", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    return {} if return_json else ""


def model_call_with_thinking(
    system_prompt: str,
    user_prompt: str,
    model_config: Dict[str, Any],
    return_json: bool = True,
    return_usage: bool = False
) -> Any:
    """
    Make a synchronous model call and optionally parse JSON response.
    
    Args:
        system_prompt: System prompt
        user_prompt: User prompt
        model_config: Model configuration dictionary
        return_json: If True, parse and return JSON. If False, return raw text.
        return_usage: If True, return a tuple of (response, usage_info). If False, return only response.
        
    Returns:
        If return_usage=False:
            Parsed JSON response (if return_json=True) or raw text (if return_json=False)
        If return_usage=True:
            Tuple of (response, usage_info) where usage_info is a dict with 'prompt_tokens', 'completion_tokens', 'total_tokens'
    """
    # Optional base_url for OpenAI-compatible proxies / gateways.
    if "base_url" in model_config and model_config["base_url"]:
        client = OpenAI(api_key=model_config["api_key"], base_url=model_config["base_url"])
    else:
        client = OpenAI(api_key=model_config["api_key"])
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    try_time = 0
    while try_time < 3:
        try:
            response = client.chat.completions.create(
                model=model_config["model_name"],
                messages=messages,
                temperature=model_config["temperature"],
                max_tokens=model_config["max_tokens"],
                timeout=model_config["timeout"],
                # extra_body={"enable_thinking": True}  # glm-4.7
                # extra_body={"thinking": {"type": "enabled"}}  # deepseek-v3.2
                # kimi2.5 enables thinking by default (no extra_body needed)
                extra_body={"enable_thinking": True}  # Qwen3-235B-A22B-Instruct-2507
            )
            response_text = response.choices[0].message.content.strip()
            
            # Extract usage information
            usage_info = None
            if hasattr(response, 'usage') and response.usage:
                usage_info = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            else:
                usage_info = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                }
            
            if return_json:
                response_json = parse_output_as_json(response_text)
                if return_usage:
                    return response_json, usage_info
                else:
                    return response_json
            else:
                if return_usage:
                    return response_text, usage_info
                else:
                    return response_text
        except Exception as e:
            print(f"[ReqElicitGym - Model Call] Error calling model: {e}")
            try_time += 1
            if try_time >= 3:
                if return_usage:
                    return ({}, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}) if return_json else ("", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
                else:
                    return {} if return_json else ""
            time.sleep(2)
    if return_usage:
        return ({}, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}) if return_json else ("", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    return {} if return_json else ""


def judge_interviewer_action(
    action: str,
    task: Dict[str, Any],
    model_config: Dict[str, Any],
    conversation_history: List[Dict[str, str]],
    remaining_requirements: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Judge the type of interviewer action and its relevance to URL.
    
    Args:
        action: The interviewer's question/action (string)
        task: The task description (dictionary)
        model_config: Configuration for the model
        conversation_history: The conversation history (list of dictionaries)
        remaining_requirements: The remaining requirements (list of dictionaries)
    """
    conversation_history_str = build_history_into_prompt(conversation_history, with_note=True)
    initial_requirements_str = task.get("initial_requirements", "")
    
    # Format remaining requirements (v7 schema: Aspect + RequirementText, no Corresponding User Story).
    remaining_requirements_str = ""
    for requirement in remaining_requirements:
        req_id = requirement.get("id", "")
        aspect = requirement.get("aspect", "")
        req_text = requirement.get("requirement", "")
        remaining_requirements_str += f"Requirement ID: {req_id}\tAspect: {aspect}\tRequirement: {req_text}\n\n"
    remaining_requirements_str = remaining_requirements_str.strip()

    system_prompt = JUDGE_PROMPT_SYSTEM
    user_prompt = JUDGE_PROMPT_USER.format(
        initial_requirements=initial_requirements_str,
        conversation_history=conversation_history_str,
        remaining_requirements=remaining_requirements_str if remaining_requirements_str else "No remaining requirements.",
        latest_utterance=action
    )
    response_json = model_call(system_prompt, user_prompt, model_config)
    return response_json


def _format_remaining_requirements_block(remaining_requirements: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for requirement in remaining_requirements:
        req_id = requirement.get("id", "")
        aspect = requirement.get("aspect", "")
        req_text = requirement.get("requirement", "")
        lines.append(f"Requirement ID: {req_id}\tAspect: {aspect}\tRequirement: {req_text}")
    return "\n\n".join(lines).strip() if lines else "No remaining requirements."


def _qa_judge_safe_default(reasoning: str = "Failed to parse judge output.") -> Dict[str, Any]:
    return {
        "action_type": "other",
        "question_targets_requirement": False,
        "is_successfully_elicited": False,
        "elicited_requirement_ids": [],
        "hit_details": [],
        "reasoning": reasoning,
    }


def _parse_qa_judge_response(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    if not isinstance(raw, dict) or not raw:
        return _qa_judge_safe_default(), False
    try:
        ids = raw.get("elicited_requirement_ids", [])
        if not isinstance(ids, list):
            ids = []
        clean_ids: List[str] = []
        for x in ids:
            if isinstance(x, str) and x.strip():
                clean_ids.append(x.strip())
        details = raw.get("hit_details", [])
        if not isinstance(details, list):
            details = []
        out = {
            "action_type": str(raw.get("action_type", "other") or "other"),
            "question_targets_requirement": bool(raw.get("question_targets_requirement", False)),
            "is_successfully_elicited": bool(raw.get("is_successfully_elicited", False)),
            "elicited_requirement_ids": clean_ids,
            "hit_details": details,
            "reasoning": str(raw.get("reasoning", "") or ""),
        }
        return out, True
    except Exception:
        return _qa_judge_safe_default(), False


def _coerce_top_level_json_to_dict(raw: Any) -> Dict[str, Any]:
    """
    model_call + parse_output_as_json may return {} on failure, or a list wrapping one object
    if the model ignores 'single JSON object' instructions. Unwrap a one-element object list.
    """
    if isinstance(raw, dict) and raw:
        return raw
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item:
                return item
    return {}


def _qa_judge_raw_for_log(raw: Any) -> Any:
    """JSON-serializable copy of the model output for conversation logs."""
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, list):
        return list(raw)
    return {}


def judge_qa_turn(
    *,
    latest_question: str,
    latest_answer: str,
    task: Dict[str, Any],
    conversation_history: List[Dict[str, str]],
    remaining_requirements: List[Dict[str, Any]],
    judge_model_config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Q&A-level elicitation judge. Returns a normalized dict; includes qa_judge_raw / qa_judge_parse_failed on issues.
    """
    conversation_history_str = build_history_into_prompt(conversation_history, with_note=True)
    initial_requirements_str = task.get("initial_requirements", "")
    remaining_requirements_str = _format_remaining_requirements_block(remaining_requirements)
    user_prompt = QA_JUDGE_PROMPT_USER.format(
        initial_requirements=initial_requirements_str,
        conversation_history=conversation_history_str,
        latest_question=latest_question,
        latest_answer=latest_answer,
        remaining_requirements=remaining_requirements_str,
    )
    raw: Any = {}
    try:
        parsed: Optional[Dict[str, Any]] = None
        ok = False
        for attempt in range(3):
            raw = model_call(QA_JUDGE_PROMPT_SYSTEM, user_prompt, judge_model_config)
            coerced = _coerce_top_level_json_to_dict(raw)
            parsed, ok = _parse_qa_judge_response(coerced)
            if ok:
                break
            if attempt < 2:
                time.sleep(0.4 * (attempt + 1))
        if not ok or parsed is None:
            parsed = _qa_judge_safe_default(
                "Failed to parse judge output (empty/invalid JSON after retries, or non-dict response)."
            )
            parsed["qa_judge_parse_failed"] = True
        else:
            parsed["qa_judge_parse_failed"] = False
        parsed["qa_judge_raw"] = _qa_judge_raw_for_log(raw)
        return parsed
    except Exception as e:
        fallback = _qa_judge_safe_default(f"Failed to parse judge output. ({e})")
        fallback["qa_judge_parse_failed"] = True
        fallback["qa_judge_raw"] = _qa_judge_raw_for_log(raw)
        return fallback


def generate_user_response(
    action: str,
    action_judgement: Dict[str, Any],
    conversation_history: List[Dict[str, str]],
    simulator_model_config: Dict[str, Any],
    remaining_requirements: List[Dict[str, Any]],
) -> str:
    """
    Generate a simulated user response to the interviewer's action.
    Uses resolve_allowed_requirement_for_oracle: only at most one hidden IR may be used as
    concrete disclosure, and only when in remaining_requirements; else [NONE].

    Args:
        action: The interviewer's question/action (string)
        action_judgement: The judgement of the interviewer's action (pre_judgement dictionary)
        conversation_history: The conversation history (list of dictionaries)
        simulator_model_config: Configuration for the simulator model
        remaining_requirements: Remaining ground-truth requirements (for gate and leakage check)

    Returns:
        The simulated user response (string)
    """
    allowed_id, allowed_text, _ = resolve_allowed_requirement_for_oracle(
        action_judgement, remaining_requirements
    )
    action_type = action_judgement.get("action_type", "probe")
    pre_rel = bool(action_judgement.get("is_relevant_to_implied_requirements", False))
    conversation_history_str = build_history_into_prompt(conversation_history, with_note=False)
    id_display = "null" if allowed_id is None else str(allowed_id)
    user_prompt = ORACLE_PASSIVE_USER.format(
        conversation_history=conversation_history_str,
        latest_utterance=action,
        action_type=action_type,
        is_relevant_to_implied_requirements=str(pre_rel).lower(),
        allowed_requirement_id=id_display,
        allowed_requirement_text=allowed_text,
    )
    response_json = model_call(ORACLE_PASSIVE_SYSTEM, user_prompt, simulator_model_config)
    text = ""
    if isinstance(response_json, dict):
        text = (response_json.get("response") or "").strip()
    if _response_suspected_leakage(text, allowed_id, remaining_requirements):
        retry_tail = (
            ORACLE_REWRITE_LEAKED_OTHERS
            if allowed_id is not None
            else ORACLE_REWRITE_LEAKED_ALL_FORBIDDEN
        )
        user_prompt2 = user_prompt + "\n\n" + retry_tail
        response_json = model_call(ORACLE_PASSIVE_SYSTEM, user_prompt2, simulator_model_config)
        if isinstance(response_json, dict):
            text = (response_json.get("response") or "").strip() or text
    return text


def _merge_judge_meta(
    pre_judgement: Dict[str, Any],
    qa_judgement: Dict[str, Any],
    *,
    newly_elicited_ids: List[str],
    user_response_clear: str,
    final_user_response: str,
    fallible: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merged metadata for one turn. Statistics must use QA judgement + newly_elicited_ids
    (not pre_judgement or raw QA elicited lists). pre_judgement is nested only, not spread.
    """
    pre_at = str(pre_judgement.get("action_type", "other") or "other")
    qa_at = str(qa_judgement.get("action_type", "other") or "other")
    is_hit = len(newly_elicited_ids) > 0
    q_targ = bool(qa_judgement.get("question_targets_requirement", False))
    pre_rel = bool(pre_judgement.get("is_relevant_to_implied_requirements", False))
    out: Dict[str, Any] = {
        "pre_judgement": dict(pre_judgement),
        "qa_judgement": dict(qa_judgement),
        "action_type": qa_at,
        "pre_action_type": pre_at,
        "qa_action_type": qa_at,
        "question_targets_requirement": q_targ,
        "is_relevant_to_url": pre_rel,
        "is_successfully_elicited": is_hit,
        "elicited_requirement_ids": list(newly_elicited_ids),
    }
    hd = qa_judgement.get("hit_details", [])
    out["hit_details"] = hd if isinstance(hd, list) else []
    if "qa_judge_parse_failed" in qa_judgement:
        out["qa_judge_parse_failed"] = qa_judgement["qa_judge_parse_failed"]
    if "qa_judge_raw" in qa_judgement:
        out["qa_judge_raw"] = qa_judgement["qa_judge_raw"]
    out["user_response_clear"] = user_response_clear
    out["user_response_final"] = final_user_response
    out["unclear_injected"] = fallible.get("unclear_injected", False)
    out["unclear_error_type"] = fallible.get("unclear_error_type")
    out["unclear_parse_failed"] = fallible.get("unclear_parse_failed", False)
    out["unclear_injection_skipped_reason"] = fallible.get("unclear_injection_skipped_reason")
    out["unclear_p_trigger_rolled"] = fallible.get("unclear_p_trigger_rolled")
    out["unclear_p_trigger"] = fallible.get("unclear_p_trigger")
    for k in (
        "relevant_requirement_context",
        "relevant_requirement_ids_for_rewrite",
        "relevant_requirement_context_missing",
        "rewrite_diagnostics",
        "rewrite_validation_warning",
        "slot_omission_resampled",
        "resampled_to_error_type",
        "resample_from_slot_omission_reason",
    ):
        if k in fallible:
            out[k] = fallible[k]
    return out


def evaluate_action(
    action: str,
    task: Dict[str, Any],
    judge_model_config: Dict[str, Any],
    user_simulator_config: Dict[str, Any],
    conversation_history: List[Dict[str, str]],
    remaining_requirements: List[Dict[str, Any]],
    user_quality_level: str,
    fallible_params: Optional[Dict[str, Any]] = None,
    rng: Optional[random.Random] = None,
) -> Tuple[str, List[str], float, Dict[str, Any]]:
    """
    Evaluate interviewer action and generate user response.
    
    Args:
        action: The interviewer's question/action (string)
        task: The task description (dictionary)
        judge_model_config: Configuration for the judge model
        user_simulator_config: Configuration for the user simulator model
        conversation_history: The conversation history (list of dictionaries)
        remaining_requirements: The remaining requirements (list of dictionaries)
        user_quality_level: User answer quality level
        fallible_params: from build_fallible_params(); if missing or enabled=False, no unclear rewrite
        rng: random stream for trigger + type sampling
        
    Returns:
        Tuple of (user_response, elicited_requirements, reward, extended_judgement)
    """
    # format: {action_type, is_relevant_to_implied_requirements, relevant_implied_requirements_id, reasoning, ...}
    pre_judgement = judge_interviewer_action(
        action=action,
        task=task,
        model_config=judge_model_config,
        conversation_history=conversation_history,
        remaining_requirements=remaining_requirements,
    )

    if pre_judgement.get("action_type") == "finish":
        meta = {
            "unclear_injected": False,
            "unclear_error_type": None,
            "unclear_parse_failed": False,
            "unclear_injection_skipped_reason": "finish",
            "unclear_p_trigger_rolled": None,
            "unclear_p_trigger": None,
        }
        qa_finish = _qa_judge_safe_default("finish")
        qa_finish["action_type"] = "finish"
        return "", [], 0.0, _merge_judge_meta(
            pre_judgement,
            qa_finish,
            newly_elicited_ids=[],
            user_response_clear="",
            final_user_response="",
            fallible=meta,
        )

    simulated_user_response = generate_user_response(
        action=action,
        action_judgement=pre_judgement,
        conversation_history=conversation_history,
        simulator_model_config=user_simulator_config,
        remaining_requirements=remaining_requirements,
    )
    final_response = simulated_user_response
    fallible: Dict[str, Any] = {
        "unclear_injected": False,
        "unclear_error_type": None,
        "unclear_parse_failed": False,
        "unclear_injection_skipped_reason": None,
        "unclear_p_trigger_rolled": None,
        "unclear_p_trigger": None,
    }

    is_relevant = bool(pre_judgement.get("is_relevant_to_implied_requirements"))

    reward = 0.0

    rgen: random.Random = rng if isinstance(rng, random.Random) else random.Random()
    fp = fallible_params or {"enabled": False}
    if not fp.get("enabled"):
        fallible["unclear_injection_skipped_reason"] = "disabled"
    elif not is_relevant:
        fallible["unclear_injection_skipped_reason"] = "not_relevant"
    else:
        p_tr = float(fp["p_trigger"])
        fallible["unclear_p_trigger"] = p_tr
        roll = rgen.random()
        fallible["unclear_p_trigger_rolled"] = roll
        if roll >= p_tr:
            fallible["unclear_injection_skipped_reason"] = "trigger_not_met"
        else:
            _aid, _atext, arow = resolve_allowed_requirement_for_oracle(
                pre_judgement, remaining_requirements
            )
            if arow is None:
                fallible["unclear_injection_skipped_reason"] = "no_resolved_allowed_requirement"
            else:
                ctx_str = _format_one_requirement_block(arow)
                resolved_ids = [_aid] if _aid else []
                first_req = arow
                ctx_missing = False
                t_slots, prim_tgt = extract_target_slots_and_primary(first_req)
                fallible["relevant_requirement_context"] = ctx_str
                fallible["relevant_requirement_ids_for_rewrite"] = list(resolved_ids)
                fallible["relevant_requirement_context_missing"] = ctx_missing
                et = tuple(fp["error_types"])
                wts3 = (
                    float(fp["weights"][0]),
                    float(fp["weights"][1]),
                    float(fp["weights"][2]),
                )
                _w1, w2, w3 = wts3
                err_t = _weighted_error_type(rgen, et, wts3)
                skip_injection = False
                if err_t == "slot_omission" and not requirement_splittable_for_slot_omission(
                    first_req
                ):
                    ssum = w2 + w3
                    if ssum > 0:
                        err_t = _weighted_error_type_n(
                            rgen,
                            ("specificity_reduction", "referential_ambiguity"),
                            (w2, w3),
                        )
                        fallible["slot_omission_resampled"] = True
                        fallible["resampled_to_error_type"] = err_t
                        fallible["resample_from_slot_omission_reason"] = "indivisible_requirement"
                    else:
                        fallible["unclear_injection_skipped_reason"] = (
                            "insufficient_core_slots_for_slot_omission"
                        )
                        skip_injection = True
                if not skip_injection:
                    ch = build_history_into_prompt(conversation_history, with_note=False)
                    rw, ok, rw_meta = apply_unclear_rewrite(
                        prompt_dir=fp["prompt_dir"],
                        conversation_history=ch,
                        latest_interviewer_question=action,
                        original_answer=simulated_user_response,
                        error_type=err_t,
                        model_config=user_simulator_config,
                        relevant_requirement_context=ctx_str,
                        target_slots=t_slots,
                        primary_rewrite_target=prim_tgt,
                        validation_requirement=first_req,
                    )
                    fallible["unclear_error_type"] = err_t
                    ddiag = rw_meta.get("rewrite_diagnostics")
                    if ddiag is not None:
                        fallible["rewrite_diagnostics"] = ddiag
                    if rw_meta.get("rewrite_validation_warning"):
                        fallible["rewrite_validation_warning"] = True
                    if ok and rw:
                        final_response = rw
                        fallible["unclear_injected"] = True
                    else:
                        fallible["unclear_parse_failed"] = True
                        final_response = simulated_user_response
                        fallible["unclear_injection_skipped_reason"] = "llm_parse_failed"

    qa_judgement = judge_qa_turn(
        latest_question=action,
        latest_answer=final_response,
        task=task,
        conversation_history=conversation_history,
        remaining_requirements=remaining_requirements,
        judge_model_config=judge_model_config,
    )

    remaining_ids = {r.get("id") for r in remaining_requirements if r.get("id")}
    raw_elicited = qa_judgement.get("elicited_requirement_ids", [])
    if not isinstance(raw_elicited, list):
        raw_elicited = []
    elicited_requirements: List[str] = []
    seen = set()
    for rid in raw_elicited:
        if not isinstance(rid, str) or not rid.strip():
            continue
        rid = rid.strip()
        if rid in remaining_ids and rid not in seen:
            elicited_requirements.append(rid)
            seen.add(rid)

    if qa_judgement.get("qa_judge_parse_failed"):
        elicited_requirements = []

    ext = _merge_judge_meta(
        pre_judgement,
        qa_judgement,
        newly_elicited_ids=elicited_requirements,
        user_response_clear=simulated_user_response,
        final_user_response=final_response,
        fallible=fallible,
    )
    return final_response, elicited_requirements, reward, ext


# def generate_proactive_user_response(
#     action: str,
#     requirement: Dict[str, Any],
#     conversation_history: List[Dict[str, str]],
#     simulator_model_config: Dict[str, Any],
# ) -> str:
#     """
#     Generate a proactive user response that actively reveals a hidden requirement.
    
#     Args:
#         action: The interviewer's latest utterance
#         requirement: The requirement to proactively reveal
#         conversation_history: The conversation history
#         simulator_model_config: Configuration for the simulator model
        
#     Returns:
#         The proactive user response (string)
#     """
#     conversation_history_str = build_history_into_prompt(conversation_history, with_note=False)
    
#     requirement_id = requirement.get("id", "")
#     aspect = requirement.get("aspect", "")
#     requirement_text = requirement.get("requirement", "")
    
#     system_prompt = RESPONSE_ELICIT_SYSTEM
#     user_prompt = RESPONSE_ELICIT_USER.format(
#         requirement_id=requirement_id,
#         aspect=aspect,
#         requirement=requirement_text,
#         conversation_history=conversation_history_str,
#         latest_utterance=action
#     )
#     response_json = model_call(system_prompt, user_prompt, simulator_model_config)
#     return response_json.get("response", "")
