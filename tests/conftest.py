from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config, items):
    flag = os.environ.get("EXPRO_LIVE_TEST") or os.environ.get("AIAUN_LIVE_TEST") or "0"
    if flag.strip().lower() in {"1", "true", "yes"}:
        return
    skip = pytest.mark.skip(reason="set EXPRO_LIVE_TEST=1 to hit Kaggle/Drive")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
