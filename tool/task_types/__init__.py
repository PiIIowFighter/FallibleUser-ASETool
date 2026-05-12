# -*- coding: utf-8 -*-
"""Pluggable FallibleUser task-type adapters."""

from tool.task_types.registry import TASK_TYPE_IDS, TASK_TYPE_REGISTRY, get_task_adapter, resolve_task_registry_entry

__all__ = [
    "TASK_TYPE_IDS",
    "TASK_TYPE_REGISTRY",
    "get_task_adapter",
    "resolve_task_registry_entry",
]
