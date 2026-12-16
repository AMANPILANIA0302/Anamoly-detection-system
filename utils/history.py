"""Tiny JSON-backed analysis history for the dashboard (summaries only; no video content)."""
from __future__ import annotations
import json, time
import config as C


def load_history() -> list[dict]:
    try:
        return json.loads(C.HISTORY_PATH.read_text())
    except Exception:
        return []


def add_history(rec: dict) -> None:
    h = [r for r in load_history() if r.get("sha1") != rec.get("sha1")]   # re-analysis replaces the old entry
    rec = dict(rec, analysed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    h.append(rec)
    C.HISTORY_PATH.write_text(json.dumps(h[-500:], indent=1))


def clear_history() -> None:
    C.HISTORY_PATH.write_text("[]")
