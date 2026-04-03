from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PROMPT_PREFIX = "You are a helpful assistant."
PROMPT_END_TOKEN = "<|endofprompt|>"
EXPLICIT_SPEED_HINT_RE = re.compile(
    r"(?:"
    r"语速|节奏|偏快|偏慢|较快|较慢|快一些|慢一些|中速|"
    r"放慢|放缓|加速|加快|慢半拍|快半拍|慢一拍|快一拍|"
    r"faster pace|slower pace|faster|slower|medium pace|"
    r"\bfast\b|\bslow\b"
    r")",
    re.IGNORECASE,
)

PUNCT_CLEAN_RE = re.compile(r"[\s\u3000，。！？；：、“”‘’（）()《》【】,.!?;:'\"`~\-_/\\|@#$%^&*+=<>]+")


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def clamp_intensity(value: Any, default: float = 0.5) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if numeric < 0.0:
        return 0.0
    if numeric > 1.0:
        return 1.0
    return numeric


def clean_char_count(text: str) -> int:
    return len(PUNCT_CLEAN_RE.sub("", normalize_text(text)))


def count_natural_segments(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[。！？!?；;，,、：:]+", normalize_text(text)) if p.strip()]
    return len(parts)


def contains_explicit_speed_hint(text: str) -> bool:
    return EXPLICIT_SPEED_HINT_RE.search(normalize_text(text)) is not None


def strip_explicit_speed_hints(text: str) -> str:
    s = normalize_text(text)
    if not s:
        return ""
    s = EXPLICIT_SPEED_HINT_RE.sub("", s)
    s = re.sub(r"[，,、 ]{2,}", "，", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ，,、")
    return s


def _split_prompt_wrapper(text: str) -> Tuple[bool, bool, str]:
    raw = normalize_text(text)
    has_end = PROMPT_END_TOKEN in raw
    raw = raw.replace(PROMPT_END_TOKEN, "").strip()
    has_prefix = raw.startswith(PROMPT_PREFIX)
    if has_prefix:
        raw = raw[len(PROMPT_PREFIX) :].strip()
    return has_prefix, has_end, raw


def merge_prompts(base_prompt: str, suffix: str) -> str:
    has_prefix, has_end, base_body = _split_prompt_wrapper(base_prompt)
    base = strip_explicit_speed_hints(base_body)
    extra = strip_explicit_speed_hints(suffix)
    if not base:
        merged = extra
    elif not extra:
        merged = base
    elif base.endswith(("。", ".", "!", "！", "?", "？")):
        merged = f"{base}{extra}"
    else:
        merged = f"{base}。{extra}"
    if not merged:
        return ""
    if has_prefix:
        merged = f"{PROMPT_PREFIX} {merged}".strip()
    if has_end:
        merged = f"{merged}{PROMPT_END_TOKEN}"
    return merged


def build_stress_expression_profile(
    order: int,
    size: int,
    base_emotion: str,
    base_intensity: float,
) -> Dict[str, Any]:
    subdued_emotions = {"压抑", "无奈", "焦虑", "冷静", "平静"}
    base_emotion = normalize_text(base_emotion)
    base_intensity = clamp_intensity(base_intensity, default=0.5)

    if order <= 1:
        emotion = base_emotion if base_emotion in subdued_emotions else "压抑"
        return {
            "stage": "start",
            "emotion": emotion or "压抑",
            "intensity": min(0.58, max(0.42, base_intensity * 0.8)),
            "tension_target": "normal",
        }

    if order >= size:
        return {
            "stage": "end",
            "emotion": "愤怒" if size >= 3 else "焦虑",
            "intensity": max(0.82, base_intensity),
            "tension_target": "high_dominance",
        }

    if order % 2 == 0:
        return {
            "stage": "push",
            "emotion": "焦虑",
            "intensity": max(0.78, base_intensity),
            "tension_target": "high_arousal",
        }

    return {
        "stage": "release",
        "emotion": "无奈",
        "intensity": min(0.48, max(0.35, base_intensity * 0.75)),
        "tension_target": "normal",
    }


def build_track_prompt_suffix(
    detector_track: str,
    order: int,
    size: int,
    role: str,
    text: str,
    emotion: str,
    tension_target: str,
    context: str,
    emotion_reason: str,
) -> str:
    del role, text, emotion, context, emotion_reason
    stage = "middle"
    if order <= 1:
        stage = "start"
    elif order >= size:
        stage = "end"

    if detector_track == "stress":
        templates = {
            "start": "先把判断压在心里，换气和留白要更明显，像在试探，但别把话说满。",
            "middle": "开始贴着结论往前逼，咬字更紧，转折别摊平，像在把对方一步步压住。",
            "end": "像把结论钉住，压迫感继续上扬，收口利落，不回头修饰。",
        }
    else:
        if normalize_text(tension_target).lower() == "high_dominance":
            templates = {
                "start": "保持克制压迫，先把气场压住，句尾别散。",
                "middle": "判断继续收束，咬字更稳，压迫感往前推，但仍然留有控制。",
                "end": "像把话落在桌面上，收尾更硬一些，别把力量泄掉。",
            }
        else:
            templates = {
                "start": "像在压住判断，留一点换气和悬念，先别把底牌亮完。",
                "middle": "判断开始收束，句与句之间贴得更近，情绪往前推，但保持理智。",
                "end": "像把结论轻轻钉住，收口更干净，别把尾音放散。",
            }
    return templates[stage]


def _iter_same_role_runs(rows: Sequence[Dict[str, Any]]) -> Iterable[List[Dict[str, Any]]]:
    current: List[Dict[str, Any]] = []
    current_role = ""
    for row in rows:
        if not isinstance(row, dict):
            continue
        text = normalize_text(row.get("text") or row.get("target_text"))
        role = normalize_text(row.get("role"))
        if not text or not role:
            continue
        if not current or role == current_role:
            current.append(row)
            current_role = role
            continue
        if current:
            yield current
        current = [row]
        current_role = role
    if current:
        yield current


def iter_pair_indices(size: int, compare_scope: str) -> List[Tuple[int, int]]:
    if size <= 1:
        return []
    if compare_scope == "adjacent":
        return [(i, i + 1) for i in range(size - 1)]
    out: List[Tuple[int, int]] = []
    for i in range(size):
        for j in range(i + 1, size):
            out.append((i, j))
    return out


def judge_pair_jump(
    rate_ratio: float,
    silence_gap: float,
    max_pause_ratio: float,
    detector_profile: str,
    rate_threshold: float,
) -> bool:
    if detector_profile == "stress":
        return bool(
            rate_ratio > max(1.28, rate_threshold - 0.20)
            or (rate_ratio > 1.18 and (silence_gap > 0.12 or max_pause_ratio > 1.45))
        )
    if detector_profile == "realistic":
        return bool(
            rate_ratio > max(1.40, rate_threshold - 0.05)
            or (rate_ratio > 1.28 and (silence_gap > 0.18 and max_pause_ratio > 1.65))
        )
    return bool(rate_ratio > rate_threshold)


def derive_stress_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    min_group_chars: int = 14,
    min_group_segments: int = 2,
    detector_track: str = "stress",
    max_groups: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    eligible_runs: List[Tuple[int, int, List[Dict[str, Any]]]] = []
    run_index = 0

    for run in _iter_same_role_runs(rows):
        run_text = "".join(normalize_text(row.get("text") or row.get("target_text")) for row in run)
        run_index += 1
        if len(run) < 2:
            continue
        char_count = clean_char_count(run_text)
        if char_count < min_group_chars:
            continue
        if count_natural_segments(run_text) < min_group_segments:
            continue
        eligible_runs.append((char_count, run_index, run))

    eligible_runs.sort(key=lambda item: (-item[0], item[1]))
    if max_groups > 0:
        eligible_runs = eligible_runs[:max_groups]

    out_rows: List[Dict[str, Any]] = []
    group_idx = 1
    for _, _, run in eligible_runs:
        group_id = f"ST4G{group_idx:03d}"
        size = len(run)
        for order, original in enumerate(run, start=1):
            row = copy.deepcopy(original)
            profile = build_stress_expression_profile(
                order=order,
                size=size,
                base_emotion=normalize_text(row.get("emotion")),
                base_intensity=clamp_intensity(row.get("intensity", 0.5), default=0.5),
            )
            suffix = build_track_prompt_suffix(
                detector_track=detector_track,
                order=order,
                size=size,
                role=normalize_text(row.get("role")),
                text=normalize_text(row.get("text") or row.get("target_text")),
                emotion=normalize_text(profile["emotion"]),
                tension_target=normalize_text(profile["tension_target"]) or "normal",
                context=normalize_text(row.get("context")),
                emotion_reason=normalize_text(row.get("emotion_reason") or row.get("emotionreason")),
            )
            row["task4"] = True
            row["task4_group_id"] = group_id
            row["task4_group_order"] = order
            row["task4_group_size"] = size
            row["task4_track"] = detector_track
            row["task4_prompt_suffix"] = suffix
            row["task4_original_emotion"] = normalize_text(row.get("emotion"))
            row["task4_original_intensity"] = clamp_intensity(row.get("intensity", 0.5), default=0.5)
            row["task4_emotion_profile_stage"] = profile["stage"]
            row["emotion"] = profile["emotion"]
            row["intensity"] = round(float(profile["intensity"]), 2)
            row["tension_target"] = profile["tension_target"]
            row["instruct_prompt"] = merge_prompts(str(row.get("instruct_prompt", "")), suffix)
            if normalize_text(row.get("instruct_text")):
                row["instruct_text"] = merge_prompts(str(row.get("instruct_text", "")), suffix)
            out_rows.append(row)
        group_idx += 1

    return out_rows, {"total_groups": group_idx - 1, "total_rows": len(out_rows), "track": detector_track}
