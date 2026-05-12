# -*- coding: utf-8 -*-
"""Load CodeClarQA ``gen_code_*.json`` (upstream ``gen_dataset.py`` layout) for FallibleUser."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

# -----------------------------------------------------------------------------
# src parsing: text</s>Q1</s>A1</s>Q2</s>A2 ...
# -----------------------------------------------------------------------------


def parse_gen_code_src(src: str) -> dict[str, Any]:
    """Split upstream ``src`` field into prefix, last QA pair, and nl text segment."""
    s = (src or "").strip()
    parts = [p for p in s.split("</s>") if p != ""]
    if len(parts) < 3:
        return {
            "text": s,
            "prefix": "",
            "clarifying_question": "",
            "oracle_answer": "",
            "n_rounds": 0,
        }
    text = parts[0].strip()
    tail = parts[1:]
    if len(tail) % 2 != 0:
        tail = tail[:-1]
    if len(tail) < 2:
        return {
            "text": text,
            "prefix": text,
            "clarifying_question": "",
            "oracle_answer": "",
            "n_rounds": 0,
        }
    *pairs, last_q, last_a = tail
    prefix_parts = [text]
    for i in range(0, len(pairs), 2):
        prefix_parts.extend([pairs[i], pairs[i + 1]])
    prefix = "</s>".join(prefix_parts)
    n_rounds = len(tail) // 2
    return {
        "text": text,
        "prefix": prefix,
        "clarifying_question": str(last_q).strip(),
        "oracle_answer": str(last_a).strip(),
        "n_rounds": n_rounds,
    }


def required_slots_from_answer(answer: str) -> list[str]:
    """Derive slot strings for ``StrictUserAnswerJudge``; short confirmations stay one slot."""
    a = (answer or "").strip()
    if not a:
        return []
    if len(a) <= 16 and re.fullmatch(r"(?i)(yes\.?|no\.?)", a):
        return [a]
    if len(a) <= 12:
        return [a]
    chunks: list[str] = []
    for piece in re.split(r"[\n;]+", a):
        for sub in re.split(r"(?<=[.!?])\s+", piece):
            t = sub.strip()
            if len(t) >= 3:
                chunks.append(t)
    chunks = chunks[:8]
    return chunks if chunks else [a]


def is_gen_code_bundle(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("data"), list)


def expand_gen_code_bundle(
    bundle: dict[str, Any],
    *,
    stem: str = "gen",
    clarq_lookup: dict[tuple[str, str], dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Expand ``{\"data\": [{\"src\",\"tgt\"}, ...]}`` into per-sample task rows."""
    rows: list[dict[str, Any]] = []
    data = bundle.get("data")
    if not isinstance(data, list):
        return rows
    ls = stem.lower()
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            continue
        src = str(row.get("src", ""))
        tgt = str(row.get("tgt", ""))
        parsed = parse_gen_code_src(src)
        q = parsed["clarifying_question"]
        ora = parsed["oracle_answer"]
        text = parsed["text"]
        # Skip upstream rows with no clarification Q/A (baseline-style src).
        if not str(q).strip() and not str(ora).strip():
            continue
        task_id = f"{stem}_{i}"
        cq_meta: dict[str, str] = {}
        if clarq_lookup and q:
            k = (text.strip(), q.strip())
            hit = clarq_lookup.get(k)
            if hit:
                cq_meta = hit
        raw_item: dict[str, Any] = {
            "task_id": task_id,
            "clarifying_question": q,
            "oracle_answer": ora,
            "gold_answer": ora,
            "text": text,
            "code_context": "",
            "nl_user_intent": text,
            "required_slots": required_slots_from_answer(ora),
            "reference_code": tgt,
            "_upstream": {
                "codeclarqa_src_prefix": parsed["prefix"],
                "codeclarqa_src_full": src,
                "reference_code": tgt,
                "gen_index": i,
                "clarq_type": cq_meta.get("type", ""),
                "clarq_keyword": cq_meta.get("keyword", ""),
            },
        }
        rows.append(raw_item)
    return rows


def pick_clarq_tsv_for_gen_code_file(json_file: Path, stem: str) -> Path | None:
    """Prefer ``clarQ_*.tsv`` next to the JSON or under sibling ``final/`` (common layout)."""
    parent = json_file.parent
    stem_l = stem.lower()
    if "train" in stem_l:
        fname = "clarQ_train.tsv"
    elif "val" in stem_l or "dev" in stem_l:
        fname = "clarQ_dev.tsv"
    else:
        fname = "clarQ_test.tsv"
    for d in (parent, parent / "final"):
        c = d / fname
        if c.is_file():
            return c
    return None


def load_clarq_tsv_map(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Map (text, question) -> {type, keyword}."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for rec in reader:
            if not isinstance(rec, dict):
                continue
            t = (rec.get("text") or "").strip()
            q = (rec.get("question") or "").strip()
            if t and q:
                out[(t, q)] = {
                    "type": (rec.get("type") or "").strip(),
                    "keyword": (rec.get("keyword") or "").strip(),
                }
    return out


def _resolve_final_dir(p: Path) -> Path | None:
    """If ``p`` is repo root or task type dir, locate ``final`` with gen_code JSON."""
    if (p / "final").is_dir():
        return p / "final"
    if p.name == "final" and p.is_dir():
        return p
    if (p / "code_clarification__codeclarqa" / "final").is_dir():
        return p / "code_clarification__codeclarqa" / "final"
    return None


def expand_from_path(p: Path) -> list[dict[str, Any]] | None:
    """Load dataset from file or directory; return None to fall back to generic JSON list."""
    if p.is_dir():
        final_d = _resolve_final_dir(p)
        if final_d is None:
            final_d = p
        # Prefer test split for default dir
        for name in (
            "gen_code_test.json",
            "gen_code_val.json",
            "gen_code_train.json",
        ):
            candidate = final_d / name
            if candidate.is_file():
                try:
                    bundle = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not is_gen_code_bundle(bundle):
                    continue
                stem = candidate.stem
                clarq = pick_clarq_tsv_for_gen_code_file(candidate, stem)
                lk = load_clarq_tsv_map(clarq) if clarq else {}
                return expand_gen_code_bundle(bundle, stem=stem, clarq_lookup=lk or None)
        return None
    if not p.is_file():
        return None
    try:
        text = p.read_text(encoding="utf-8")
        data = json.loads(text)
    except (OSError, json.JSONDecodeError):
        return None
    if is_gen_code_bundle(data):
        stem = p.stem
        clarq = pick_clarq_tsv_for_gen_code_file(p, stem)
        lk = load_clarq_tsv_map(clarq) if clarq else {}
        return expand_gen_code_bundle(data, stem=stem, clarq_lookup=lk or None)
    return None
