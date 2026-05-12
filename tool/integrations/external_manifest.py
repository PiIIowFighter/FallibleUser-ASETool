# -*- coding: utf-8 -*-
"""Read external_repos/manifest.json; optional integrations markdown removed (see root README)."""

from __future__ import annotations

import json
from typing import Any

from tool.utils import REPO_ROOT

MANIFEST_PATH = REPO_ROOT / "external_repos" / "manifest.json"


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return {"generated_at": None, "repos": [], "error": "manifest_missing"}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return {"generated_at": None, "repos": [], "error": str(e)}


def parse_integrations_md() -> dict[str, Any]:
    """Legacy hook: integrations prose now lives in repository root README.md."""
    return {"path": "README.md", "sections": {}, "raw": ""}


def build_integrations_summary() -> dict[str, Any]:
    m = load_manifest()
    doc = parse_integrations_md()
    rows = []
    for r in m.get("repos") or []:
        summ = r.get("inspection_summary") or {}
        rows.append(
            {
                "name": r.get("name"),
                "paper": r.get("paper"),
                "url": r.get("url"),
                "local_path": r.get("local_path"),
                "status": r.get("status"),
                "last_checked": r.get("last_checked"),
                "task_type_candidates": r.get("task_type_candidates", []),
                "readme_present": summ.get("readme_present"),
                "data_dir_candidates": summ.get("data_dir_candidates", []),
                "sample_files_preview": summ.get("sample_files_preview", []),
                "notes": r.get("notes", []),
            }
        )
    return {
        "manifest": {"generated_at": m.get("generated_at"), "repos": rows},
        "integrations_doc": doc,
    }
