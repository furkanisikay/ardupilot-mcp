# SPDX-License-Identifier: AGPL-3.0-only
"""Check framework + catalogue.

Importing this package registers every check via ``@register_check`` side effects.
Adding a check = create a module here and add it to ``_CHECK_MODULES`` below.
"""

from __future__ import annotations

from .base import Check, clear_registry, get_check, get_checks, order_registry, register_check

# Check modules to import for their registration side effects. Order here is the
# order the checks run and appear in the catalogue, and of two findings that sort alike the one of the earlier check comes first.
_CHECK_MODULES = [
    "integrity",
    "power",
    "rcin",
    "vibration",
    "firmware",
    "events",
    "ekf",
    "gps",
    "compass",
    "circling",
    "attitude",
    "launch",
    "landing",
    "motors",
    "thrust_loss",
    "esc",
    "timing",
    "health",
    "config",
    "calibration",
    "sensors",
    "baro",
    "prearm",
    "param_audit",
]


def load_checks() -> None:
    """Import all check modules so they register. Idempotent and fault-tolerant.

    A check module that fails to import (not yet implemented, or a broken
    third-party check) is skipped with a warning rather than taking down the
    whole server. This also keeps partial/parallel builds importable.
    """
    import importlib
    import sys

    for name in _CHECK_MODULES:
        try:
            importlib.import_module(f"{__name__}.{name}")
        except Exception as exc:  # noqa: BLE001 - never let one check break import
            print(f"ardupilot_mcp: skipping check module {name!r}: {exc}", file=sys.stderr)
    order_registry(_CHECK_MODULES)  # one module may import another before its turn


load_checks()

__all__ = ["Check", "register_check", "get_checks", "get_check", "clear_registry", "load_checks"]
