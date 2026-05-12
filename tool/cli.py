# -*- coding: utf-8 -*-
"""CLI wrapper for run_FallibleUser.python and showcase script."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tool.task_runner import prepare_run_commands  # noqa: E402
from tool.task_types.registry import resolve_task_registry_entry  # noqa: E402
from tool.utils import (  # noqa: E402
    REPO_ROOT,
    apply_cli_run_defaults,
    list_all_tool_cases_files,
    list_all_tool_conversation_files,
    list_all_tool_metrics_files,
    load_json,
    parse_comma_weights,
    summarize_metrics,
    validate_three_weights,
)


def _stream_process(cmd: list[str]) -> int:
    import subprocess

    p = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=False,
    )
    assert p.stdout is not None
    out = sys.stdout.buffer
    while True:
        chunk = p.stdout.read(4096)
        if not chunk:
            break
        out.write(chunk)
        out.flush()
    return p.wait()


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--exp",
        type=str,
        choices=["dfs", "dfs_init", "dfs_init_gate", "dfs_init_ctx", "dfs_init_ctx_gate"],
        default=None,
    )
    p.add_argument("--tree-path", type=str, default=None)
    p.add_argument(
        "--mode",
        choices=["top3", "sample", "full", "test"],
        default=None,
    )
    p.add_argument("--sample-n", type=int, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--judge-model", type=str, default=None)
    p.add_argument("--user-model", type=str, default=None)
    p.add_argument("--judge-temperature", type=float, default=None)
    p.add_argument("--user-temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--output-conversation-dir", type=str, default=None)
    p.add_argument("--output-metrics-dir", type=str, default=None)
    p.add_argument("--data-path", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-turns-per-category-no-gate", type=int, default=None)
    p.add_argument("--cat-check-threshold", type=int, default=None)
    p.add_argument("--followup-threshold", type=int, default=None)
    p.add_argument("--tree-percentage", type=float, default=None)
    p.add_argument("--seed", type=int, default=42, help="Random seed (default 42, matches FallibleUser run)")
    p.add_argument(
        "--fallible-seed",
        type=int,
        default=None,
        help="Seed for fallible injection RNG; defaults to --seed if omitted",
    )
    p.add_argument("--verbose", action="store_true", help="Verbose subprocess output")
    p.add_argument("--no-verbose", action="store_true", help="Disable verbose output")
    p.add_argument(
        "--unclear-error-level",
        choices=["low", "medium", "high", "custom"],
        default=None,
    )
    p.add_argument("--no-unclear-injection", action="store_true")
    p.add_argument("--unclear-p-trigger", type=float, default=None)
    p.add_argument("--unclear-weights", type=str, default=None)
    p.add_argument("--unclear-prompt-dir", type=str, default=None)
    p.add_argument(
        "--task-type",
        type=str,
        default=None,
        dest="task_type",
        help='e.g. requirements_elicitation__reqelicitgym (default via apply_cli_run_defaults)',
    )


def _ns_to_run_dict(ns: argparse.Namespace) -> dict:
    keys = [
        "exp",
        "tree_path",
        "mode",
        "sample_n",
        "model",
        "temperature",
        "timeout",
        "api_key",
        "base_url",
        "judge_model",
        "user_model",
        "judge_temperature",
        "user_temperature",
        "max_tokens",
        "output_conversation_dir",
        "output_metrics_dir",
        "data_path",
        "max_steps",
        "max_turns_per_category_no_gate",
        "cat_check_threshold",
        "followup_threshold",
        "tree_percentage",
        "seed",
        "fallible_seed",
        "unclear_error_level",
        "unclear_p_trigger",
        "unclear_weights",
        "unclear_prompt_dir",
        "task_type",
    ]
    d: dict = {}
    for k in keys:
        v = getattr(ns, k, None)
        if v is not None and v != "":
            d[k] = v
    if getattr(ns, "verbose", False) and not getattr(ns, "no_verbose", False):
        d["verbose"] = True
    elif getattr(ns, "no_verbose", False) and not getattr(ns, "verbose", False):
        d["verbose"] = False
    if getattr(ns, "no_unclear_injection", False):
        d["unclear_injection_enabled"] = False
    return d


def cmd_run(ns: argparse.Namespace) -> int:
    payload = _ns_to_run_dict(ns)
    apply_cli_run_defaults(payload)
    apik = (
        (payload.get("api_key") or "").strip()
        or (os.environ.get("TRUESIM_API_KEY") or "").strip()
        or (os.environ.get("OPENAI_API_KEY") or "").strip()
    )
    if not apik:
        print("Missing API key: use --api-key or set TRUESIM_API_KEY / OPENAI_API_KEY", file=sys.stderr)
        return 1
    payload["api_key"] = apik

    adapter, rej_en, _rej_zh = resolve_task_registry_entry(str(payload.get("task_type", "")))
    if adapter is None:
        print(rej_en or "Unknown task_type", file=sys.stderr)
        return 2
    if rej_en:
        print(rej_en, file=sys.stderr)
        return 2

    uw = payload.get("unclear_weights")
    if isinstance(uw, str) and uw.strip():
        tup = parse_comma_weights(uw.strip())
        if tup is None:
            print("--unclear-weights must be three comma-separated floats.", file=sys.stderr)
            return 1
        ok, err = validate_three_weights(*tup)
        if not ok:
            print(err, file=sys.stderr)
            return 1
        payload["unclear_weights"] = [tup[0], tup[1], tup[2]]
    ulevel = payload.get("unclear_error_level")
    if ulevel == "custom":
        w = payload.get("unclear_weights")
        if not w:
            print(
                "--unclear-error-level custom requires --unclear-weights W1,W2,W3 (sum to 1).",
                file=sys.stderr,
            )
            return 1
        payload["unclear_error_level"] = "medium"
    kind, cmd = prepare_run_commands(payload, run_script=REPO_ROOT / "run_FallibleUser.python")
    return _stream_process(cmd)


def _add_showcase_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--mode",
        required=True,
        choices=["test", "top3", "sample", "full"],
    )
    p.add_argument("--input", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--prompt-dir", type=str, default=None)
    p.add_argument("--api-key", type=str, default=None)
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument("--target-slots", type=str, default=None)
    p.add_argument("--primary-rewrite-target", type=str, default=None)


def _ns_to_showcase_dict(ns: argparse.Namespace) -> dict:
    m = {
        "mode": ns.mode,
        "input": ns.input,
        "output_dir": ns.output_dir,
        "prompt_dir": ns.prompt_dir,
        "api_key": ns.api_key,
        "base_url": ns.base_url,
        "model": ns.model,
        "temperature": ns.temperature,
        "max_tokens": ns.max_tokens,
        "timeout": ns.timeout,
        "target_slots": ns.target_slots,
        "primary_rewrite_target": ns.primary_rewrite_target,
    }
    return {k: v for k, v in m.items() if v is not None or k in ("target_slots", "primary_rewrite_target", "mode")}


def cmd_showcase(ns: argparse.Namespace) -> int:
    from tool.utils import build_showcase_command

    script = REPO_ROOT / "showcase" / "run_showcase_unclear_rewrites.py"
    payload = _ns_to_showcase_dict(ns)
    cmd = build_showcase_command(payload, script=script)
    return _stream_process(cmd)


def cmd_list_results(_ns: argparse.Namespace) -> int:
    for label, rows in (
        ("metrics", list_all_tool_metrics_files()),
        ("conversations", list_all_tool_conversation_files()),
        ("cases", list_all_tool_cases_files()),
    ):
        print(f"=== {label} (newest first) ===")
        if not rows:
            print("  (empty)\n")
            continue
        for r in rows:
            print(f"  {r['mtime']}  {r['size']}  {r['path']}")
        print()
    return 0


def cmd_inspect_metrics(ns: argparse.Namespace) -> int:
    path = Path(ns.path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    data = load_json(path)
    oa = data.get("overall_evaluation") or {}
    print("Key metrics:")
    for k in (
        "total_test_samples",
        "total_hidden_requirements",
        "total_elicited",
        "average_elicitation_ratio",
        "average_tkqr",
    ):
        print(f"  {k}: {oa.get(k)}")
    print("\naction_type_effectiveness:")
    for at, v in (oa.get("action_type_effectiveness") or {}).items():
        print(f"  {at}: {v}")
    print("\naspect_type_elicitation:")
    for a, v in (oa.get("aspect_type_elicitation") or {}).items():
        print(f"  {a}: {v}")
    print("\napplication_type_statistics:")
    for a, v in (oa.get("application_type_statistics") or {}).items():
        print(f"  {a}: {v}")
    return 0


def _unclear_type_from_turn(turn: dict) -> str:
    t = turn.get("unclear_error_type")
    if t:
        return str(t)
    inj = turn.get("unclear_injection")
    if isinstance(inj, dict) and inj.get("error_type"):
        return str(inj["error_type"])
    return ""


def cmd_inspect_conversation(ns: argparse.Namespace) -> int:
    path = Path(ns.path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    data = load_json(path)
    tasks = data if isinstance(data, list) else [data]
    for task in tasks:
        if not isinstance(task, dict):
            continue
        conv = task.get("conversation") or []
        print(f"task_id: {task.get('task_id')}")
        print(f"task_name: {task.get('task_name')}")
        print(f"total_turns: {len(conv) if isinstance(conv, list) else 0}\n")
        for turn in conv:
            if not isinstance(turn, dict):
                continue
            print(
                f"  turn {turn.get('turn')}: interviewer={turn.get('interviewer', '')[:80]!r}..."
            )
            print(f"    user: {(turn.get('user') or '')[:120]!r}...")
            print(f"    qa_action_type: {turn.get('qa_action_type')}")
            print(f"    pre_action_type: {turn.get('pre_action_type')}")
            print(f"    is_hit: {turn.get('is_hit')}")
            print(f"    elicited_requirement_ids: {turn.get('elicited_requirement_ids')}")
            print(f"    unclear_injected: {turn.get('unclear_injected')}")
            print(f"    unclear_error_type: {_unclear_type_from_turn(turn)}")
        print()
    return 0


def cmd_rewrite_example(ns: argparse.Namespace) -> int:
    import json

    if ns.mock:
        print(
            json.dumps(
                {
                    "ok": True,
                    "fallible_user_answer": "[mock] vague answer",
                    "error_type": ns.error_type,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    key = (ns.api_key or os.environ.get("TRUESIM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        print("API key missing: use --api-key or set TRUESIM_API_KEY / OPENAI_API_KEY", file=sys.stderr)
        return 1
    from tool.integrations.inferred_slots import infer_required_slots_for_rewrite
    from tool.integrations.rewrite_engine import rewrite_oracle_answer_once
    from tool.utils import DEFAULT_MODEL, normalize_base_url

    rq = infer_required_slots_for_rewrite(ns.oracle_answer, ns.question or "")
    if ns.error_type == "slot_omission" and len(rq) < 2:
        print(
            json.dumps(
                {
                    "ok": False,
                    "fallible_user_answer": "",
                    "error_type": ns.error_type,
                    "hint_key": "rewriteSlotOmissionNeedSlots",
                    "hint": (
                        "slot_omission needs at least two separable information slots in the oracle "
                        "or system question (for example comma-separated items, or phrases joined by "
                        "“and”). Lengthen the answer or add more distinct details."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2

    model = (ns.model or os.environ.get("TRUESIM_MODEL") or DEFAULT_MODEL).strip()
    mc = {
        "api_key": key,
        "base_url": normalize_base_url((ns.base_url or "").strip() or None),
        "model": model,
        "user_model": model,
        "temperature": 0.2,
        "max_tokens": 1024,
        "timeout": 120.0,
    }
    out = rewrite_oracle_answer_once(
        error_type=ns.error_type,
        oracle_user_answer=ns.oracle_answer,
        system_question=ns.question or "",
        required_information=rq,
        task_type=ns.task_type or "generic_user_answer",
        model_config=mc,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 2


def main() -> int:
    ap = argparse.ArgumentParser(
        description="FallibleUser tool CLI: run evaluation, showcase, inspect outputs",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run run_FallibleUser.python")
    _add_run_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_sh = sub.add_parser("showcase", help="Run showcase/run_showcase_unclear_rewrites.py")
    _add_showcase_args(p_sh)
    p_sh.set_defaults(func=cmd_showcase)

    p_lr = sub.add_parser("list-results", help="List recent output files")
    p_lr.set_defaults(func=cmd_list_results)

    p_im = sub.add_parser("inspect-metrics", help="Print metrics summary")
    p_im.add_argument("--path", type=str, required=True)
    p_im.set_defaults(func=cmd_inspect_metrics)

    p_ic = sub.add_parser("inspect-conversation", help="Print conversation summary")
    p_ic.add_argument("--path", type=str, required=True)
    p_ic.set_defaults(func=cmd_inspect_conversation)

    p_rw = sub.add_parser("rewrite-example", help="Single-turn FallibleUser unclear rewrite (uses prompt/unclear)")
    p_rw.add_argument(
        "--error-type",
        dest="error_type",
        required=True,
        choices=["slot_omission", "specificity_reduction", "referential_ambiguity"],
    )
    p_rw.add_argument("--oracle-answer", dest="oracle_answer", required=True)
    p_rw.add_argument("--question", dest="question", default="")
    p_rw.add_argument("--task-type", dest="task_type", default="generic_user_answer")
    p_rw.add_argument("--api-key", type=str, default=None)
    p_rw.add_argument("--base-url", type=str, default=None)
    p_rw.add_argument("--model", type=str, default=None)
    p_rw.add_argument("--mock", action="store_true")
    p_rw.set_defaults(func=cmd_rewrite_example)

    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
