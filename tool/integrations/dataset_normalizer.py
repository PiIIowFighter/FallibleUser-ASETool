# -*- coding: utf-8 -*-
"""Helpers to normalize external records into unified FallibleUser item shape."""

from __future__ import annotations

from typing import Any


def ensure_metadata(item: dict[str, Any]) -> dict[str, Any]:
    if "metadata" not in item or item["metadata"] is None:
        item["metadata"] = {}
    return item
