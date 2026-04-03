from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _normalize_line_id(line_id: Any) -> str:
    s = str(line_id or "").strip()
    if not s:
        return ""
    try:
        return str(int(s))
    except Exception:
        return s.lstrip("0") or "0"


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_tts_data(script_json_path: str) -> List[Dict[str, Any]]:
    obj = load_json(script_json_path)
    if isinstance(obj, dict):
        data = obj.get("sentences", [])
        if not isinstance(data, list) or not data:
            data = obj.get("data", [])
        return data if isinstance(data, list) else []
    if isinstance(obj, list):
        return obj
    return []


def derive_parsed_path(script_json_path: str) -> Optional[str]:
    p = Path(script_json_path)
    # .../tts_ready/S001_xxx/backend.json -> .../parsed/S001_xxx/S001_xxx.json
    if p.parent.name.startswith("S"):
        script_id = p.parent.name
    else:
        return None
    parts = list(p.parts)
    try:
        i = parts.index("tts_ready")
    except ValueError:
        return None
    parsed_dir = Path(*parts[:i], "parsed", script_id)
    candidate = parsed_dir / f"{script_id}.json"
    return str(candidate) if candidate.is_file() else None


def load_parsed_dialogue_map(parsed_json_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not parsed_json_path or not os.path.isfile(parsed_json_path):
        return {}
    obj = load_json(parsed_json_path)
    dialogues = obj.get("dialogues", []) if isinstance(obj, dict) else []
    out: Dict[str, Dict[str, Any]] = {}
    for d in dialogues:
        if not isinstance(d, dict):
            continue
        line_id = _normalize_line_id(d.get("id"))
        if not line_id:
            continue
        out[line_id] = d
    return out


def resolve_text(item: Dict[str, Any], parsed_item: Optional[Dict[str, Any]]) -> str:
    if parsed_item:
        text = str(parsed_item.get("text", "")).strip()
        if text:
            return text
    for key in ("target_text", "text", "ref_text"):
        val = str(item.get(key, "")).strip()
        if val:
            return val
    return ""


def resolve_role(item: Dict[str, Any], parsed_item: Optional[Dict[str, Any]]) -> str:
    if parsed_item:
        role = str(parsed_item.get("character", "")).strip()
        if role:
            return role
    return str(item.get("role", "")).strip()


def find_audio_path(audio_dir: str, line_id: Any, role: str = "") -> Optional[str]:
    if not os.path.isdir(audio_dir):
        return None
    lid = _normalize_line_id(line_id)
    if not lid:
        return None
    lid_int = None
    try:
        lid_int = int(lid)
    except Exception:
        lid_int = None

    patterns: List[str] = []
    if lid_int is not None:
        patterns.extend(
            [
                f"{lid_int:03d}_*.wav",
                f"{lid_int:03d}_*.mp3",
                f"{lid_int}.wav",
                f"{lid_int}.mp3",
            ]
        )
    patterns.extend([f"{lid}_*.wav", f"{lid}_*.mp3", f"{lid}.wav", f"{lid}.mp3"])

    # Prefer role-specific files when available (e.g. 001_周放.wav)
    if role:
        safe_role = re.sub(r"\s+", "", role)
        role_patterns = []
        if lid_int is not None:
            role_patterns.extend([f"{lid_int:03d}_{safe_role}.wav", f"{lid_int:03d}_{safe_role}.mp3"])
        role_patterns.extend([f"{lid}_{safe_role}.wav", f"{lid}_{safe_role}.mp3"])
        patterns = role_patterns + patterns

    for pattern in patterns:
        matches = sorted(Path(audio_dir).glob(pattern))
        if matches:
            return str(matches[0])
    return None


@dataclass
class EvalSample:
    line_id: str
    role: str
    text: str
    audio_path: str
    parsed: Dict[str, Any]
    item: Dict[str, Any]


def iter_eval_samples(script_json_path: str, audio_dir: str) -> List[EvalSample]:
    tts_data = load_tts_data(script_json_path)
    parsed_map = load_parsed_dialogue_map(derive_parsed_path(script_json_path))
    samples: List[EvalSample] = []

    for item in tts_data:
        if not isinstance(item, dict):
            continue
        line_id = _normalize_line_id(item.get("id"))
        if not line_id:
            continue
        parsed_item = parsed_map.get(line_id)
        role = resolve_role(item, parsed_item)
        text = resolve_text(item, parsed_item)
        audio_path = find_audio_path(audio_dir, line_id, role=role)
        if not audio_path:
            continue
        samples.append(
            EvalSample(
                line_id=line_id,
                role=role,
                text=text,
                audio_path=audio_path,
                parsed=parsed_item or {},
                item=item,
            )
        )
    samples.sort(key=lambda x: int(x.line_id) if x.line_id.isdigit() else 10**9)
    return samples


def ensure_parent(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_json(path: str, obj: Any) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
