from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_history(history_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(history_path):
        return []
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return []
    except Exception:
        return []


def append_history(history_path: str, record: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(history_path))
    hist = load_history(history_path)
    hist.insert(0, record)  # newest first
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")
