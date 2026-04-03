"""
Timbre-Jump Benchmark - Stage 3 (CosyVoice Instruct)
将 Stage 2 的 parsed JSON 转换为 CosyVoice instruct2 可直接消费的 tts_ready_cosyvoice JSON。

输入: parsed/**/*.json
输出: tts_ready_cosyvoice/**/*.json
"""

import argparse
import glob
import json
import os
import re
import traceback
from typing import Any, Dict, List

from scenetts_bench.paths import BENCHMARK_OUTPUT_ROOT, PROJECT_ROOT as REPO_ROOT
from scenetts_bench.data.prompt_normalization import (
    build_norm_en,
    build_norm_zh,
    canonical_emotion_fields,
    ensure_cosy_instruct_prompt,
)


PROJECT_ROOT = str(REPO_ROOT)
INPUT_DIR = os.path.join(str(BENCHMARK_OUTPUT_ROOT), "test", "parsed")
OUTPUT_DIR = os.path.join(str(BENCHMARK_OUTPUT_ROOT), "test", "tts_ready_cosyvoice")
PROMPT_PREFIX = "You are a helpful assistant. "


def norm_text(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v or "")).strip()


def parse_intensity(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.5
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def ensure_instruct_prompt(instruct: str) -> str:
    return ensure_cosy_instruct_prompt(instruct)


def build_role_desc_map(characters: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not isinstance(characters, list):
        return out
    for c in characters:
        if not isinstance(c, dict):
            continue
        name = norm_text(c.get("name"))
        desc = norm_text(c.get("description"))
        if name:
            out[name] = desc
    return out


def infer_monologue_target(dialogue_count: int) -> int:
    if dialogue_count >= 56:
        return 4
    if dialogue_count >= 36:
        return 3
    if dialogue_count >= 24:
        return 2
    return 1


def split_turn_into_groups(turn: List[Dict[str, Any]], groups: int) -> List[List[Dict[str, Any]]]:
    n = len(turn)
    if groups <= 1 or n < 2:
        return [turn]
    groups = max(1, min(groups, n // 2))
    if groups <= 1:
        return [turn]
    sizes = [2] * groups
    remain = n - 2 * groups
    idx = 0
    while remain > 0:
        sizes[idx % groups] += 1
        remain -= 1
        idx += 1
    out: List[List[Dict[str, Any]]] = []
    start = 0
    for size in sizes:
        out.append(turn[start : start + size])
        start += size
    if start < n and out:
        out[-1].extend(turn[start:])
    return out


def plan_turn_groups(turns: List[List[Dict[str, Any]]], target_task4_units: int) -> List[List[List[Dict[str, Any]]]]:
    grouped: List[List[List[Dict[str, Any]]]] = [[turn] for turn in turns]
    current = sum(1 for turn in turns if len(turn) >= 2)
    extra_needed = max(0, target_task4_units - current)
    if extra_needed <= 0:
        return grouped

    candidates = sorted(
        [(idx, len(turn)) for idx, turn in enumerate(turns) if len(turn) >= 4],
        key=lambda x: (-x[1], x[0]),
    )
    for idx, turn_len in candidates:
        if extra_needed <= 0:
            break
        max_parts = max(1, turn_len // 2)
        if max_parts <= 1:
            continue
        use_parts = min(max_parts, 1 + extra_needed)
        grouped[idx] = split_turn_into_groups(turns[idx], use_parts)
        extra_needed -= (use_parts - 1)
    return grouped


def join_turn_texts(texts: List[str]) -> str:
    clean = [norm_text(x) for x in texts if norm_text(x)]
    if not clean:
        return ""
    if any(re.search(r"[\u4e00-\u9fff]", t) for t in clean):
        return "".join(clean)
    out = " ".join(clean)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def count_natural_segments(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[。！？!?；;，,、：:]+", norm_text(text)) if p.strip()]
    return len(parts)


def is_task4_monologue_group(group: List[Dict[str, Any]], text: str) -> bool:
    if len(group) < 2:
        return False
    clean = norm_text(text)
    if not clean:
        return False
    text_len = len(clean)
    seg_count = count_natural_segments(clean)
    # Task4 只保留真正的长独白/长段连续发言：
    # 1) 至少两句连续发言
    # 2) 总长度足够长，避免把短促证据抛出句误记为长独白
    # 3) 结构上至少有 3 个自然停顿片段，方便后续 ASR 对齐与局部节奏分析
    return text_len >= 30 and seg_count >= 3


def should_split_turn(turn: List[Dict[str, Any]], text: str) -> bool:
    clean = norm_text(text)
    if len(turn) >= 3:
        return True
    if len(clean) >= 40:
        return True
    return count_natural_segments(clean) >= 3


def split_turn_for_synthesis(turn: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    if not turn:
        return []
    text = join_turn_texts([d.get("text", "") for d in turn])
    if not should_split_turn(turn, text):
        return [turn]

    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    current_chars = 0
    current_segments = 0

    for d in turn:
        seg_text = norm_text(d.get("text", ""))
        seg_chars = len(seg_text)
        seg_count = max(1, count_natural_segments(seg_text))
        if current and (
            len(current) >= 2
            or current_chars + seg_chars > 36
            or current_segments + seg_count > 3
        ):
            groups.append(current)
            current = []
            current_chars = 0
            current_segments = 0
        current.append(d)
        current_chars += seg_chars
        current_segments += seg_count

    if current:
        groups.append(current)

    return groups or [turn]


def build_sentence_units(dialogues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    valid_dialogues = [d for d in dialogues if isinstance(d, dict) and norm_text(d.get("text"))]
    if not valid_dialogues:
        return []

    turns: List[List[Dict[str, Any]]] = []
    current_turn: List[Dict[str, Any]] = []
    current_role = ""
    for d in valid_dialogues:
        role = norm_text(d.get("character")) or "Unknown"
        if not current_turn or role == current_role:
            current_turn.append(d)
            current_role = role
            continue
        turns.append(current_turn)
        current_turn = [d]
        current_role = role
    if current_turn:
        turns.append(current_turn)

    sentences: List[Dict[str, Any]] = []
    unit_id = 1
    task4_group_idx = 1
    for turn in turns:
        if not turn:
            continue
        turn_text = join_turn_texts([d.get("text", "") for d in turn])
        split_groups = split_turn_for_synthesis(turn)
        enable_task4 = len(split_groups) >= 2 and is_task4_monologue_group(turn, turn_text)
        group_id = f"T4G{task4_group_idx:03d}" if enable_task4 else ""
        if enable_task4:
            task4_group_idx += 1

        for order_idx, group in enumerate(split_groups, start=1):
            first = group[0]
            role = norm_text(first.get("character")) or "Unknown"
            text = join_turn_texts([d.get("text", "") for d in group])
            if not text:
                continue
            base_dialogue = {
                "text": text,
                "role": role,
                "task4": enable_task4,
                "emotion": norm_text(first.get("emotion", "")),
                "emotion_instruct": norm_text(first.get("emotion_instruct", "")),
                "intensity": parse_intensity(first.get("intensity", 0.5)),
                "tension_target": norm_text(first.get("tension_target", "normal")) or "normal",
                "context": norm_text(first.get("context", "")),
                "emotion_reason": norm_text(first.get("emotion_reason", first.get("emotionreason", ""))),
            }
            emotion_fields = canonical_emotion_fields(
                {
                    "emotion": base_dialogue["emotion"],
                    "emotion_instruct": base_dialogue["emotion_instruct"],
                },
                base_dialogue["tension_target"],
            )
            norm_instruct_text = build_norm_zh(base_dialogue)
            norm_instruct_text_en = build_norm_en(base_dialogue)
            sentences.append(
                {
                    "id": str(unit_id),
                    "role": role,
                    "text": text,
                    "task4": enable_task4,
                    "task4_group_id": group_id or None,
                    "task4_group_order": order_idx if enable_task4 else None,
                    "task4_group_size": len(split_groups) if enable_task4 else None,
                    "emotion_raw": emotion_fields["emotion_raw"],
                    "emotion_instruct": emotion_fields["emotion_instruct"],
                    "emotion_canonical": emotion_fields["emotion_canonical"],
                    "emotion": emotion_fields["emotion_instruct"],
                    "intensity": base_dialogue["intensity"],
                    "tension_target": base_dialogue["tension_target"],
                    "context": base_dialogue["context"],
                    "emotion_reason": base_dialogue["emotion_reason"],
                    "norm_instruct_text": norm_instruct_text,
                    "norm_instruct_text_en": norm_instruct_text_en,
                    "instruct_text": norm_instruct_text,
                    "instruct_source": "geng_docs_norm_v1",
                    "instruct_prompt": ensure_instruct_prompt(norm_instruct_text),
                }
            )
            unit_id += 1
    return sentences


def convert_file(input_path: str, output_path: str) -> Dict[str, Any]:
    with open(input_path, "r", encoding="utf-8") as f:
        src = json.load(f)

    characters = src.get("characters", [])
    dialogues = src.get("dialogues", [])
    if not isinstance(dialogues, list):
        raise ValueError("字段 dialogues 不是数组")

    role_desc = build_role_desc_map(characters)
    data: List[Dict[str, Any]] = []
    missing_role_desc = 0

    for idx, d in enumerate(dialogues, start=1):
        if not isinstance(d, dict):
            continue
        line_id = str(d.get("id", idx))
        role = norm_text(d.get("character", "")) or "Unknown"
        target_text = norm_text(d.get("text", ""))
        if not target_text:
            continue

        desc = role_desc.get(role, "")
        if not desc:
            missing_role_desc += 1

        task4 = False
        raw_emotion = norm_text(d.get("emotion", ""))
        instruct_emotion = norm_text(d.get("emotion_instruct", ""))
        tension_target = norm_text(d.get("tension_target", "normal")) or "normal"
        emotion_fields = canonical_emotion_fields(
            {
                "emotion": raw_emotion,
                "emotion_instruct": instruct_emotion,
            },
            tension_target,
        )
        norm_instruct_text = build_norm_zh(
            {
                "text": target_text,
                "task4": task4,
                "emotion": raw_emotion,
                "emotion_instruct": instruct_emotion,
                "intensity": parse_intensity(d.get("intensity", 0.5)),
                "tension_target": tension_target,
                "context": norm_text(d.get("context", "")),
                "emotion_reason": norm_text(d.get("emotion_reason", d.get("emotionreason", ""))),
            }
        )
        norm_instruct_text_en = build_norm_en(
            {
                "text": target_text,
                "task4": task4,
                "emotion": raw_emotion,
                "emotion_instruct": instruct_emotion,
                "intensity": parse_intensity(d.get("intensity", 0.5)),
                "tension_target": tension_target,
                "context": norm_text(d.get("context", "")),
                "emotion_reason": norm_text(d.get("emotion_reason", d.get("emotionreason", ""))),
            }
        )
        instruct_prompt = ensure_instruct_prompt(norm_instruct_text)

        data.append(
            {
                "id": line_id,
                "role": role,
                "target_text": target_text,
                "norm_instruct_text": norm_instruct_text,
                "norm_instruct_text_en": norm_instruct_text_en,
                "instruct_text": norm_instruct_text,
                "instruct_source": "geng_docs_norm_v1",
                "instruct_prompt": instruct_prompt,
                "emotion_raw": emotion_fields["emotion_raw"],
                "emotion_instruct": emotion_fields["emotion_instruct"],
                "emotion_canonical": emotion_fields["emotion_canonical"],
                "emotion": emotion_fields["emotion_instruct"],
                "intensity": parse_intensity(d.get("intensity", 0.5)),
                "tension_target": tension_target,
                "context": norm_text(d.get("context", "")),
                "emotion_reason": norm_text(d.get("emotion_reason", d.get("emotionreason", ""))),
            }
        )

    sentence_units = build_sentence_units(dialogues)

    out = {
        "format": "cosyvoice_instruct_ready_v1",
        "inference_api": "inference_instruct2",
        "prompt_prefix": PROMPT_PREFIX,
        "characters": characters,
        "data": data,
        "sentences": sentence_units,
        "total": len(data),
        "stats": {
            "input_dialogues": len(dialogues),
            "output_data": len(data),
            "output_sentences": len(sentence_units),
            "task4_sentences": sum(1 for row in sentence_units if bool(row.get("task4"))),
            "missing_role_desc": missing_role_desc,
        },
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    return out["stats"]


def collect_json_files(input_dir: str, recursive: bool = True, pattern: str = "*.json") -> List[str]:
    root = os.path.abspath(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    if recursive:
        files = glob.glob(os.path.join(root, "**", pattern), recursive=True)
    else:
        files = glob.glob(os.path.join(root, pattern), recursive=False)
    return sorted([p for p in files if os.path.isfile(p)])


def run(
    input_dir: str,
    output_dir: str,
    pattern: str = "*.json",
    recursive: bool = True,
    skip_existing: bool = False,
    max_files: int = 0,
) -> None:
    files = collect_json_files(input_dir, recursive=recursive, pattern=pattern)
    if max_files > 0:
        files = files[:max_files]
    if not files:
        print(f"未找到可处理文件: {input_dir}")
        return

    print("=" * 58)
    print("Stage3 (CosyVoice Instruct): parsed -> tts_ready_cosyvoice")
    print(f"输入目录: {os.path.abspath(input_dir)}")
    print(f"输出目录: {os.path.abspath(output_dir)}")
    print(f"文件数: {len(files)}")
    print(f"跳过已有: {skip_existing}")
    print("=" * 58)

    ok = 0
    skipped = 0
    failed = 0

    for i, in_path in enumerate(files, start=1):
        rel = os.path.relpath(in_path, os.path.abspath(input_dir))
        out_path = os.path.join(os.path.abspath(output_dir), rel)
        print(f"\n[{i}/{len(files)}] {in_path}")

        if skip_existing and os.path.isfile(out_path):
            print(f"  - 跳过: {out_path}")
            skipped += 1
            continue

        try:
            stats = convert_file(in_path, out_path)
            print(
                f"  ✓ 完成: input={stats['input_dialogues']} "
                f"output={stats['output_data']} sentences={stats['output_sentences']} "
                f"task4={stats['task4_sentences']} missing_desc={stats['missing_role_desc']}"
            )
            ok += 1
        except Exception as e:
            print(f"  [ERROR] {e}")
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 58)
    print(f"完成: 成功 {ok}, 跳过 {skipped}, 失败 {failed}")
    print("=" * 58)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage3 CosyVoice: convert parsed JSON to instruct-ready format"
    )
    parser.add_argument("--input_dir", type=str, default=INPUT_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--glob", type=str, default="*.json", help="文件匹配模式")
    parser.add_argument("--no_recursive", action="store_true", help="关闭递归扫描")
    parser.add_argument("--skip_existing", action="store_true", help="输出已存在则跳过")
    parser.add_argument("--max_files", type=int, default=0, help="仅处理前N个文件(0=全部)")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        pattern=args.glob,
        recursive=not bool(args.no_recursive),
        skip_existing=bool(args.skip_existing),
        max_files=max(0, int(args.max_files)),
    )


if __name__ == "__main__":
    main()
