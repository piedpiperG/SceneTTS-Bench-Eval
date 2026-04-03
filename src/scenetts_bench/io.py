from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def dump_json(path: str | Path, data: Dict[str, Any]) -> Path:
    target = ensure_parent(path)
    with target.open("w", encoding="utf-8") as file_obj:
        json.dump(data, file_obj, ensure_ascii=False, indent=2)
    return target

