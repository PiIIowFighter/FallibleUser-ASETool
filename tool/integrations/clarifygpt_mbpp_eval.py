# -*- coding: utf-8 -*-
"""Run ClarifyGPT ``evaluation/MBPP`` alignment: PostProcessor + ``_execution.check_correctness`` (no execution.py ctypes)."""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tool.utils import REPO_ROOT


def _check_correctness_subprocess(
    task_id: str,
    prompt: str,
    completion: str,
    test: str,
    entry_point: str,
    timeout: float,
) -> dict[str, Any]:
    """Windows-safe harness (ClarifyGPT ``_execution`` relies on ``SIGALRM``, unavailable on Windows)."""
    check_program = prompt + completion + "\n" + test + "\n" + f"check({entry_point})\n"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(check_program)
            tmp_path = tf.name
        path_obj = Path(tmp_path)
        r = subprocess.run(
            [sys.executable, str(path_obj)],
            capture_output=True,
            text=True,
            timeout=max(float(timeout) + 2.0, 3.0),
        )
        ok = r.returncode == 0
        tail = (r.stderr or r.stdout or "").strip()
        msg = "passed" if ok else (tail[:2000] if tail else f"exit {r.returncode}")
        return dict(task_id=task_id, passed=ok, result=msg, completion=completion)
    except subprocess.TimeoutExpired:
        return dict(task_id=task_id, passed=False, result="timed out", completion=completion)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def mbpp_eval_dir() -> Path:
    return REPO_ROOT / "external_repos" / "ClarifyGPT" / "evaluation" / "MBPP"


def run_mbpp_eval_clarifygpt_alignment(
    source_jsonl: str | Path,
    predict_jsonl: str | Path,
    *,
    timeout: float = 0.1,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Source: MBPP-style jsonl (task_id, prompt, test, entry_point, ...).
    Predict: ClarifyGPT jsonl lines {\"prompt\", \"samples\": [...]} .
    Returns (summary_dict, per_sample_rows).
    """
    src = Path(source_jsonl)
    pred = Path(predict_jsonl)
    if not src.is_file():
        raise FileNotFoundError(str(src))
    if not pred.is_file():
        raise FileNotFoundError(str(pred))

    mbpp_root = mbpp_eval_dir()
    if not mbpp_root.is_dir():
        raise FileNotFoundError(str(mbpp_root))

    root_str = str(mbpp_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    from postprocess import PostProcessor  # type: ignore[import-untyped]

    handled, _task_count = PostProcessor.map_task_id_for_solution(str(pred.resolve()), str(src.resolve()))

    use_win = platform.system() == "Windows"

    enriched: list[dict[str, Any]] = []
    for sample in handled:
        if use_win:
            r = _check_correctness_subprocess(
                sample["task_id"],
                sample["prompt"],
                sample["completion"],
                sample["test"],
                sample["entry_point"],
                float(timeout),
            )
        else:
            from _execution import check_correctness  # type: ignore[import-untyped]

            r = check_correctness(
                sample["task_id"],
                sample["prompt"],
                sample["completion"],
                sample["test"],
                sample["entry_point"],
                float(timeout),
            )
        row = dict(sample)
        row["passed"] = bool(r["passed"])
        row["exec_result"] = r.get("result")
        enriched.append(row)

    n = len(enriched)
    passed_n = sum(1 for x in enriched if x.get("passed"))
    summary: dict[str, Any] = {
        "ran": True,
        "total_execution_samples": n,
        "passed_count": passed_n,
        "pass_rate": (passed_n / n) if n else None,
        "source_path": str(src).replace("\\", "/"),
        "predict_path": str(pred).replace("\\", "/"),
        "timeout": float(timeout),
    }

    # pass@k style aggregate from unique task_id × completion (already deduped in map)
    by_task: dict[Any, list[bool]] = {}
    for row in enriched:
        by_task.setdefault(row["task_id"], []).append(bool(row["passed"]))
    task_pass_frac = []
    for _tid, boo in by_task.items():
        if boo:
            task_pass_frac.append(1.0 if any(boo) else 0.0)
    if task_pass_frac:
        summary["pass_at_least_one_per_task_avg"] = sum(task_pass_frac) / len(task_pass_frac)

    return summary, enriched
