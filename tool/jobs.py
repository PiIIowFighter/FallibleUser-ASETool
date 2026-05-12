# -*- coding: utf-8 -*-
"""In-memory job manager with log + metadata on disk."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from tool.utils import (
    REPO_ROOT,
    SHOWCASE_TASK_TYPE_DIR,
    cases_dir_for_task,
    conversation_dir_for_task,
    jobs_dir_for_task,
    metrics_dir_for_task,
    newest_file,
)


# Placeholder for argv stored in job metadata / log header (real key only in subprocess argv).
_REDACTED = "<redacted>"


def _command_for_job_log_header(cmd: List[str]) -> List[str]:
    """
    Sanitize argv duplicated into the *.log header so the Web console stays English:
    replace ``--task-type-display-name`` value with ``--task-type-display-name-en`` when present.
    """
    out = list(cmd)
    en_val: Optional[str] = None
    for i in range(len(out) - 1):
        if out[i] == "--task-type-display-name-en":
            en_val = out[i + 1]
            break
    if en_val:
        for i in range(len(out) - 1):
            if out[i] == "--task-type-display-name":
                out[i + 1] = en_val
                break
    return out


def _job_meta_path_on_disk(job_id: str) -> Optional[Path]:
    """Find ``tool/output/<task>/jobs/<job_id>.json`` after server/worker reload."""
    outp = REPO_ROOT / "tool" / "output"
    if not outp.is_dir():
        return None
    hits = sorted(outp.glob(f"**/jobs/{job_id}.json"))
    return hits[0] if hits else None


def _load_job_meta_from_disk(job_id: str) -> Optional[Dict[str, Any]]:
    p = _job_meta_path_on_disk(job_id)
    if not p or not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _cli_flag_masks_next_secret(flag: str) -> bool:
    """True if CLI flag introduces a positional API key/token value."""
    if not flag.startswith("--"):
        return False
    name = flag[2:].lower().replace("_", "-")
    if name == "api-key" or name.endswith("-api-key"):
        return True
    if name.endswith("-authorization") or name in ("authorization", "proxy-authorization"):
        return True
    if "bearer-token" in name or (name.endswith("-token") and "api" in name):
        # e.g. --some-api-token (narrow: must contain api)
        return "api" in name
    return False


def _redact_command_for_storage(cmd: List[str]) -> List[str]:
    """Copy argv; replace secrets after sensitive flags (--api-key, --interviewer-api-key, …)."""
    if not cmd:
        return []
    out: List[str] = []
    i = 0
    n = len(cmd)
    while i < n:
        a = cmd[i]
        if _cli_flag_masks_next_secret(a):
            out.append(a)
            if i + 1 < n:
                out.append(_REDACTED)
                i += 2
            else:
                out.append(_REDACTED)
                i += 1
        else:
            out.append(a)
            i += 1
    return out


def _env_truthy(name: str) -> bool:
    return (os.environ.get(name, "") or "").strip().lower() in ("1", "true", "yes", "on")


def _purge_disk_job_meta_when_terminal() -> bool:
    """If set: remove job ``*.json`` after pending/running/final write (avoid long-lived copies)."""

    return _env_truthy("FALLIBLE_TOOL_PURGE_JOB_META")


def _purge_disk_job_log_when_terminal() -> bool:
    """If set: remove job ``*.log`` after the process exits (maximum privacy; disables log UI after restart)."""

    return _env_truthy("FALLIBLE_TOOL_PURGE_JOB_LOG")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _maybe_purge_terminal_job_disk_files(job: Dict[str, Any]) -> None:
    """Remove on-disk artifacts after a terminal status (configured via env)."""
    if _purge_disk_job_meta_when_terminal():
        rel = job.get("meta_path")
        if rel:
            p = REPO_ROOT / str(rel).replace("/", os.sep)
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass
    if _purge_disk_job_log_when_terminal():
        rel = job.get("log_path")
        if rel:
            p = REPO_ROOT / str(rel).replace("/", os.sep)
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        # Track subprocess handles so the user can terminate a run from the GUI
        self._procs: Dict[str, "subprocess.Popen"] = {}

    def terminate_job(self, job_id: str) -> tuple[bool, str]:
        with self._lock:
            proc = self._procs.get(job_id)
            job = self._jobs.get(job_id)
        if not job:
            return False, "Unknown job"
        if job.get("status") != "running":
            return False, "Job is not running"
        if not proc or proc.poll() is not None:
            return False, "Process already finished"
        with self._lock:
            job["cancelled_by_user"] = True
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        except OSError as e:
            return False, str(e)
        return True, "terminated"

    def create_job(
        self,
        job_type: str,
        command: List[str],
        env: Optional[Dict[str, str]] = None,
        on_finish: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        *,
        task_type_for_output: str = "",
    ) -> str:
        tt_out = (task_type_for_output or "").strip()
        if not tt_out:
            raise ValueError("task_type_for_output is required for job logs and result path resolution")

        job_id = uuid.uuid4().hex[:16]
        jbase = jobs_dir_for_task(tt_out)
        jbase.mkdir(parents=True, exist_ok=True)
        log_path = jbase / f"{job_id}.log"
        meta_path = jbase / f"{job_id}.json"

        # Subprocess uses full command; metadata omits real API keys
        command_for_subprocess: List[str] = list(command)
        redacted_cmd = _redact_command_for_storage(command_for_subprocess)

        job: Dict[str, Any] = {
            "job_id": job_id,
            "type": job_type,
            "task_type_for_output": tt_out,
            "status": "pending",
            "command": redacted_cmd,
            "started_at": _utc_now_iso(),
            "ended_at": None,
            "returncode": None,
            "log_path": str(log_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "meta_path": str(meta_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "metrics_path": None,
            "conversation_path": None,
            "cases_path": None,
            "error": None,
        }

        with self._lock:
            self._jobs[job_id] = job

        self._write_meta(job_id, job)

        def run() -> None:
            started = _parse_iso(job["started_at"]) or datetime.now(timezone.utc)
            err_text: Optional[str] = None
            code: Optional[int] = None
            merged_env = {**os.environ, **(env or {})}
            # ReqElicitGym / run_FallibleUser.console prints use this to emit English in the job log UI
            merged_env["FALLIBLE_TOOL_JOB_LOG_EN"] = "1"
            # Unbuffered child stdout so the GUI log updates during long runs (Windows + piped)
            merged_env["PYTHONUNBUFFERED"] = "1"
            # Windows: piped stdout defaults to ANSI/GBK; logs are read as UTF-8 — force UTF-8 from the child
            merged_env["PYTHONIOENCODING"] = "utf-8"
            merged_env["PYTHONUTF8"] = "1"
            try:
                with open(log_path, "wb") as logf:
                    proc = subprocess.Popen(
                        command_for_subprocess,
                        cwd=str(REPO_ROOT),
                        env=merged_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        shell=False,
                        bufsize=0,
                    )
                    with self._lock:
                        self._procs[job_id] = proc
                    job["status"] = "running"
                    self._write_meta(job_id, job)
                    head = (
                        f"[tool] job {job_id} started\n"
                        f"{json.dumps(_command_for_job_log_header(redacted_cmd), ensure_ascii=False)}\n"
                    )
                    logf.write(head.encode("utf-8", errors="replace"))
                    logf.flush()
                    assert proc.stdout is not None
                    for chunk in iter(lambda: proc.stdout.read(4096), b""):
                        if not chunk:
                            break
                        logf.write(chunk)
                        logf.flush()
                    code = proc.wait()
            except Exception as e:  # noqa: BLE001
                err_text = str(e)
                code = -1
                try:
                    with open(log_path, "a", encoding="utf-8", errors="replace") as logf:
                        logf.write(f"\n[tool] exception: {err_text}\n")
                except OSError:
                    pass
            finally:
                with self._lock:
                    self._procs.pop(job_id, None)

            job["ended_at"] = _utc_now_iso()
            job["returncode"] = code
            if job.get("cancelled_by_user"):
                job["status"] = "cancelled"
                job["error"] = "Cancelled by user"
            elif code != 0:
                job["status"] = "failed"
                job["error"] = err_text or f"Process exited with code {code}"
            else:
                job["status"] = "completed"
                job["error"] = err_text
                if not err_text:
                    job["error"] = None

            mdir = metrics_dir_for_task(tt_out)
            cdir = conversation_dir_for_task(tt_out)

            if job_type == "run" and job.get("status") == "completed":
                m = newest_file(mdir, "*.json")
                c = newest_file(cdir, "*.json")
                if m and m.stat().st_mtime >= started.timestamp():
                    job["metrics_path"] = str(m.relative_to(REPO_ROOT)).replace("\\", "/")
                if c and c.stat().st_mtime >= started.timestamp():
                    job["conversation_path"] = str(c.relative_to(REPO_ROOT)).replace("\\", "/")
            elif job_type == "integration" and job.get("status") == "completed":
                md = newest_file(mdir, "integrated_*.json")
                cd = newest_file(cdir, "integrated_*.json")
                if md and md.stat().st_mtime >= started.timestamp():
                    job["metrics_path"] = str(md.relative_to(REPO_ROOT)).replace("\\", "/")
                if cd and cd.stat().st_mtime >= started.timestamp():
                    job["conversation_path"] = str(cd.relative_to(REPO_ROOT)).replace("\\", "/")
            elif job_type == "showcase" and job.get("status") == "completed":
                cases_d = cases_dir_for_task(SHOWCASE_TASK_TYPE_DIR)
                latest = newest_file(cases_d, "*.jsonl")
                if latest and latest.stat().st_mtime >= started.timestamp():
                    job["cases_path"] = str(latest.relative_to(REPO_ROOT)).replace("\\", "/")

            with self._lock:
                self._jobs[job_id] = job
            self._write_meta(job_id, job)
            _maybe_purge_terminal_job_disk_files(job)
            if on_finish:
                on_finish(job_id, job)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return job_id

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            if j:
                return dict(j)
        disk = _load_job_meta_from_disk(job_id)
        return dict(disk) if disk else None

    def log_text(self, job_id: str) -> str:
        with self._lock:
            j = self._jobs.get(job_id)
        lp = (j.get("log_path") or "") if j else ""
        if not lp:
            dj = _load_job_meta_from_disk(job_id)
            if isinstance(dj, dict):
                lp = dj.get("log_path") or ""
        if not lp:
            logp = _job_meta_path_on_disk(job_id)
            if logp and logp.suffix == ".json":
                alt = logp.with_suffix(".log")
                lp = str(alt.relative_to(REPO_ROOT)).replace("\\", "/") if alt.is_file() else ""
        if not lp:
            return ""
        p = REPO_ROOT / lp.replace("/", os.sep)
        if not p.is_file():
            return ""
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def _write_meta(self, job_id: str, job: Dict[str, Any]) -> None:
        mp = job.get("meta_path")
        if not mp:
            return
        meta_path = REPO_ROOT / str(mp).replace("/", os.sep)
        try:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(
                json.dumps(job, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass


manager = JobManager()
