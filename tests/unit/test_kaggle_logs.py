from __future__ import annotations

import json
import threading
import time

from expro.kaggle_ops import TERMINAL_STATUSES, _event_lines, decode_log_text, read_log_window


def _events(n, start=0):
    return [{"stream_name": "stdout", "time": float(i), "data": f"line {i}\n"} for i in range(start, n)]


def test_decode_saved_log_json_array():
    raw = json.dumps(_events(3) + [{"stream_name": "stderr", "time": 3.0, "data": "boom\n"}])
    lines = _event_lines(decode_log_text(raw))
    assert lines == ["line 0", "line 1", "line 2", "[stderr] boom"]


def test_decode_unknown_format_falls_back_to_lines():
    assert _event_lines(decode_log_text("plain\ntext\n")) == ["plain", "text"]


def test_window_returns_all_and_ended_for_finished_stream():
    w = read_log_window(lambda: iter(_events(5)), cursor=0, wait_s=2)
    assert w["ended"] is True
    assert w["next_cursor"] == 5
    assert len(w["events"]) == 5


def test_window_skips_already_seen_events():
    """Kaggle replays the whole log on each connect; the cursor drops what was already returned."""
    w = read_log_window(lambda: iter(_events(8)), cursor=5, wait_s=2)
    assert [e["data"] for e in w["events"]] == ["line 5\n", "line 6\n", "line 7\n"]
    assert w["next_cursor"] == 8


def test_window_is_bounded_on_a_quiet_live_stream():
    release = threading.Event()

    def live():
        yield from _events(2)
        release.wait(5)  # a running kernel that prints nothing for a while
        yield from _events(3, start=2)

    t0 = time.monotonic()
    w = read_log_window(live, cursor=0, wait_s=0.6)
    elapsed = time.monotonic() - t0
    release.set()
    assert elapsed < 2.0
    assert w["ended"] is False
    assert w["next_cursor"] == 2


def test_window_reports_stream_error():
    def broken():
        yield _events(1)[0]
        raise ConnectionError("dropped")

    w = read_log_window(broken, cursor=0, wait_s=2)
    assert w["next_cursor"] == 1
    assert isinstance(w["error"], ConnectionError)


def test_terminal_statuses():
    assert {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"} == set(TERMINAL_STATUSES)
    assert "RUNNING" not in TERMINAL_STATUSES
