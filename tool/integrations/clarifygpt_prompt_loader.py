# -*- coding: utf-8 -*-
"""Load ClarifyGPT ``prompt_mbpp.py`` from ``external_repos`` without installing the upstream package."""

from __future__ import annotations

import importlib.util
from types import ModuleType

from tool.utils import REPO_ROOT


def prompt_mbpp_path() -> str:
    return str(
        REPO_ROOT / "external_repos" / "ClarifyGPT" / "src" / "prompt" / "prompt_mbpp.py"
    )


def load_prompt_mbpp() -> ModuleType:
    """Raise FileNotFoundError if ClarifyGPT clone is missing."""
    path = prompt_mbpp_path()
    spec = importlib.util.spec_from_file_location("prompt_mbpp_fallible", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod
