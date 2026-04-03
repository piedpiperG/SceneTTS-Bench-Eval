"""
Timbre-Jump Benchmark - Stage 3
将 Stage 2 的对话解析JSON 转换为 TTS 可用格式
纯LLM情感映射,分块处理

输入: parsed/**/*.json (stage2输出, 支持按剧本分目录)
输出: tts_ready/**/*.json (TTS格式, 保持相对目录结构)

情感向量: 8维 {happy, angry, sad, afraid, disgusted, melancholic, surprised, calm}
强度范围: 0.0 ~ 2.0
"""

import os
import sys
import io
import json
import time
import glob
import traceback
import re

try:
    from openai import AzureOpenAI
except Exception:
    AzureOpenAI = None

from scenetts_bench.paths import BENCHMARK_OUTPUT_ROOT, PROJECT_ROOT as REPO_ROOT

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# ======================== API 配置 ========================
API_KEY = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_API_KEY", os.getenv("AZURE_OPENAI_API_KEY", ""))
ENDPOINT = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_ENDPOINT", os.getenv("AZURE_OPENAI_ENDPOINT", ""))
API_VERSION = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
DEPLOYMENT_NAME = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_DEPLOYMENT", "gpt-5.2")

PROJECT_ROOT = str(REPO_ROOT)
INPUT_DIR = os.path.join(str(BENCHMARK_OUTPUT_ROOT), "test", "parsed")
OUTPUT_DIR = os.path.join(str(BENCHMARK_OUTPUT_ROOT), "test", "tts_ready")
API_CALL_DELAY = 0.8

# 每次送给LLM的对话数量
CHUNK_SIZE = 8
MAX_RETRIES = 2

EMOTION_DIMS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]


# ======================== LLM 调用 ========================
def create_client():
    if AzureOpenAI is None:
        raise RuntimeError("openai package is required for Stage 3 emotion mapping")
    if not API_KEY or not ENDPOINT:
        raise RuntimeError(
            "Missing Azure OpenAI configuration. Set SCENETTS_BENCH_AZURE_OPENAI_API_KEY "
            "and SCENETTS_BENCH_AZURE_OPENAI_ENDPOINT."
        )
    return AzureOpenAI(
        azure_endpoint=ENDPOINT,
        api_key=API_KEY,
        api_version=API_VERSION,
    )


def call_llm(client, system_prompt, user_prompt, temperature=0.3, max_tokens=2000):
    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_completion_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content


def parse_json_response(text):
    s = text.strip()
    if "```json" in s:
        start = s.find("```json") + 7
        end = s.find("```", start)
        if end != -1:
            s = s[start:end].strip()
    elif "```" in s:
        start = s.find("```") + 3
        end = s.find("```", start)
        if end != -1:
            content = s[start:end].strip()
            if content.startswith("{") or content.startswith("["):
                s = content
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    for opener, closer in [("{", "}"), ("[", "]")]:
        i = s.find(opener)
        j = s.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(s[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None


# ======================== LLM 情感映射 ========================

SYSTEM_PROMPT = """你是一名专业的语音情感分析专家。你需要将对话的情感信息转换为8维情感向量,用于TTS语音合成的情感控制。

8个情感维度及其含义:
- happy: 快乐/开心/喜悦/得意/兴奋/温暖/宠溺/调侃
- angry: 愤怒/暴躁/不满/咬牙切齿/挑衅/威胁
- sad: 悲伤/难过/心痛/哽咽/委屈/心酸
- afraid: 恐惧/害怕/紧张/焦虑/不安/犹豫
- disgusted: 厌恶/反感/嘲讽/鄙视/冷笑/轻蔑
- melancholic: 忧郁/惆怅/感伤/怀念/疲惫/无奈/失落
- surprised: 惊讶/震惊/意外/吃惊/难以置信
- calm: 平静/冷静/淡然/从容/沉稳/故作镇定/严肃

每个维度值范围: 0.0 ~ 2.0
- 0.0 = 完全没有
- 0.5 = 轻微
- 1.0 = 中等
- 1.5 = 强烈  
- 2.0 = 极度强烈

分析要求:
1. 综合考虑: emotion标签、intensity强度值、context语境、emotion_reason心理动机、text台词本身的语气
2. 复合情感要体现多个维度(如"怒中含羞"→angry+happy+afraid; "故作镇定"→calm+afraid)，但注意应该有一个情绪占主导地位，不应该同时存在两个情绪过于接近
3. 通常只需2-3个主要维度有值,其余为0
4. intensity越高,主要维度的值应越接近2.0

只输出JSON数组,不要任何额外文字。"""


def build_chunk_prompt(chunk, dialogues_summary=""):
    """构建分块映射prompt"""
    context_section = ""
    if dialogues_summary:
        context_section = f"\n【全文对话概览(理解上下文用,不需处理)】\n{dialogues_summary}\n"

    chunk_data = []
    for d in chunk:
        chunk_data.append({
            "id": d.get("id"),
            "character": d.get("character", ""),
            "text": d.get("text", ""),
            "emotion": d.get("emotion", ""),
            "intensity": d.get("intensity", 0.5),
            "context": d.get("context", ""),
            "emotion_reason": d.get("emotion_reason", d.get("emotionreason", "")),
        })

    return f"""{context_section}
【待转换对话】({len(chunk_data)}句)
{json.dumps(chunk_data, ensure_ascii=False, indent=2)}

输出格式:
[
  {{"id": 1, "emotion": {{"happy": 0.0, "angry": 0.0, "sad": 0.0, "afraid": 0.0, "disgusted": 0.0, "melancholic": 0.0, "surprised": 0.0, "calm": 0.0}}}}
]"""


def build_dialogues_summary(dialogues, max_lines=15):
    """生成全文对话概览"""
    if len(dialogues) <= max_lines:
        sampled = dialogues
    else:
        step = max(1, len(dialogues) // max_lines)
        sampled = dialogues[::step][:max_lines]
    lines = [f"[{d.get('id')}] {d.get('character','')}: {d.get('text','')[:30]}... ({d.get('emotion','')})"
             for d in sampled]
    return "\n".join(lines)


def map_chunk_emotions(client, chunk, dialogues_summary=""):
    """LLM映射一个chunk的情感,带重试"""
    prompt = build_chunk_prompt(chunk, dialogues_summary)

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = call_llm(client, SYSTEM_PROMPT, prompt)
            result = parse_json_response(response)

            if result is None:
                print(f"      [重试{attempt+1}] JSON解析失败")
                time.sleep(API_CALL_DELAY)
                continue

            mapped = {}
            items = result if isinstance(result, list) else [result]
            for item in items:
                item_id = item.get("id")
                vec = item.get("emotion", {})
                if item_id is not None and isinstance(vec, dict):
                    full_vec = {dim: round(float(vec.get(dim, 0.0)), 2) for dim in EMOTION_DIMS}
                    mapped[item_id] = full_vec

            if mapped:
                return mapped
            print(f"      [重试{attempt+1}] 返回结果为空")

        except Exception as e:
            print(f"      [重试{attempt+1}] 异常: {e}")

        time.sleep(API_CALL_DELAY)

    return {}


def _norm_text(value):
    return str(value or "").strip()


def infer_monologue_target(dialogue_count: int) -> int:
    if dialogue_count >= 56:
        return 4
    if dialogue_count >= 36:
        return 3
    if dialogue_count >= 24:
        return 2
    return 1


def split_turn_into_groups(turn, groups: int):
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
    out = []
    start = 0
    for size in sizes:
        out.append(turn[start : start + size])
        start += size
    if start < n and out:
        out[-1].extend(turn[start:])
    return out


def plan_turn_groups(turns, target_task4_units: int):
    grouped = [[turn] for turn in turns]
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


def join_turn_texts(texts):
    clean = [_norm_text(x) for x in texts if _norm_text(x)]
    if not clean:
        return ""
    if any(re.search(r"[\u4e00-\u9fff]", t) for t in clean):
        return "".join(clean)
    return re.sub(r"\s+", " ", " ".join(clean)).strip()


def count_natural_segments(text):
    parts = [p.strip() for p in re.split(r"[。！？!?；;，,、：:]+", _norm_text(text)) if p.strip()]
    return len(parts)


def is_task4_monologue_group(group, text):
    if len(group) < 2:
        return False
    clean = _norm_text(text)
    if not clean:
        return False
    return len(clean) >= 30 and count_natural_segments(clean) >= 3


def should_split_turn(turn, text):
    clean = _norm_text(text)
    if len(turn) >= 3:
        return True
    if len(clean) >= 40:
        return True
    return count_natural_segments(clean) >= 3


def split_turn_for_synthesis(turn):
    if not turn:
        return []
    text = join_turn_texts([d.get("text", "") for d in turn])
    if not should_split_turn(turn, text):
        return [turn]

    groups = []
    current = []
    current_chars = 0
    current_segments = 0

    for d in turn:
        seg_text = _norm_text(d.get("text", ""))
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


def build_sentence_units(dialogues, tts_data):
    valid_dialogues = [d for d in dialogues if isinstance(d, dict) and _norm_text(d.get("text"))]
    if not valid_dialogues:
        return []
    id_to_row = {}
    for row in tts_data:
        if not isinstance(row, dict):
            continue
        line_id = _norm_text(row.get("id"))
        if line_id:
            id_to_row[line_id] = row

    turns = []
    current_turn = []
    current_role = ""
    for d in valid_dialogues:
        role = _norm_text(d.get("character")) or "Unknown"
        if not current_turn or role == current_role:
            current_turn.append(d)
            current_role = role
            continue
        turns.append(current_turn)
        current_turn = [d]
        current_role = role
    if current_turn:
        turns.append(current_turn)

    sentences = []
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
            first_id = _norm_text(first.get("id"))
            first_row = id_to_row.get(first_id, {})
            role = _norm_text(first.get("character")) or _norm_text(first_row.get("role")) or "Unknown"
            text = join_turn_texts([d.get("text", "") for d in group])
            if not text:
                continue
            sentences.append(
                {
                    "id": str(unit_id),
                    "role": role,
                    "text": text,
                    "task4": enable_task4,
                    "task4_group_id": group_id or None,
                    "task4_group_order": order_idx if enable_task4 else None,
                    "task4_group_size": len(split_groups) if enable_task4 else None,
                    "emotion": first_row.get("emotion", {}),
                    "emotion_raw": _norm_text(first_row.get("emotion_raw", first.get("emotion", ""))),
                    "emotion_instruct": _norm_text(first_row.get("emotion_instruct", first.get("emotion_instruct", ""))),
                    "emotion_alpha": first_row.get("emotion_alpha", round(float(first.get("intensity", 0.5)) * 2.0, 2)),
                    "tension_target": _norm_text(first.get("tension_target", "normal")) or "normal",
                    "context": _norm_text(first.get("context", "")),
                    "emotion_reason": _norm_text(first.get("emotion_reason", first.get("emotionreason", ""))),
                }
            )
            unit_id += 1
    return sentences


# ======================== 核心转换 ========================

def convert_dialogues_to_tts(dialogues, client):
    """分块送LLM转换情感向量"""
    summary = build_dialogues_summary(dialogues)

    all_emotions = {}
    total_chunks = (len(dialogues) + CHUNK_SIZE - 1) // CHUNK_SIZE

    for i in range(0, len(dialogues), CHUNK_SIZE):
        chunk = dialogues[i:i + CHUNK_SIZE]
        chunk_idx = i // CHUNK_SIZE + 1
        id_range = f"{chunk[0].get('id', '?')}~{chunk[-1].get('id', '?')}"
        print(f"    chunk {chunk_idx}/{total_chunks} (id {id_range}, {len(chunk)}句)...")

        mapped = map_chunk_emotions(client, chunk, summary)
        all_emotions.update(mapped)
        print(f"      → 映射 {len(mapped)}/{len(chunk)}")

        time.sleep(API_CALL_DELAY)

    # 组装
    tts_data = []
    mapped_count = 0
    fallback_count = 0

    for d in dialogues:
        did = d.get("id", 0)
        intensity = float(d.get("intensity", 0.5))

        if did in all_emotions:
            emotion_vec = all_emotions[did]
            mapped_count += 1
        else:
            emotion_vec = {dim: 0.0 for dim in EMOTION_DIMS}
            emotion_vec["calm"] = round(intensity * 2.0, 2)
            fallback_count += 1

        tts_data.append({
            "id": str(did),
            "role": d.get("character", ""),
            "target_text": d.get("text", ""),
            "emotion": emotion_vec,
            "emotion_raw": _norm_text(d.get("emotion", "")),
            "emotion_instruct": _norm_text(d.get("emotion_instruct", "")),
            "emotion_alpha": round(intensity * 2.0, 2),
            "tension_target": str(d.get("tension_target", "normal") or "normal").strip() or "normal",
            "context": _norm_text(d.get("context", "")),
            "emotion_reason": _norm_text(d.get("emotion_reason", d.get("emotionreason", ""))),
        })

    print(f"    完成: LLM映射={mapped_count}, fallback={fallback_count}")
    return tts_data


# ======================== 文件处理 ========================

def process_one_file(input_path, output_path, client):
    filename = os.path.basename(input_path)
    print(f"\n{'─'*50}")
    print(f"处理: {filename}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    characters = data.get("characters", [])
    dialogues = data.get("dialogues", [])
    print(f"  角色: {len(characters)}个, 对话: {len(dialogues)}句")

    if not dialogues:
        print(f"  [SKIP] 无对话")
        return False

    tts_data = convert_dialogues_to_tts(dialogues, client)
    sentence_units = build_sentence_units(dialogues, tts_data)

    output = {
        "characters": characters,
        "data": tts_data,
        "sentences": sentence_units,
        "total": len(tts_data),
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 已保存 → {output_path}")
    return True


def collect_json_files(input_dir):
    """递归收集JSON文件，兼容扁平和按剧本分目录两种结构。"""
    json_files = sorted(glob.glob(os.path.join(input_dir, "**", "*.json"), recursive=True))
    return [p for p in json_files if os.path.isfile(p)]


def run(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR, skip_existing=False):
    json_files = collect_json_files(input_dir)
    if not json_files:
        print(f"未找到JSON文件: {input_dir}")
        return

    client = create_client()
    success = 0
    skipped_existing = 0

    print(f"{'='*50}")
    print(f"Stage 3: 对话 → TTS格式 (纯LLM)")
    print(f"输入: {input_dir} ({len(json_files)}个文件)")
    print(f"输出: {output_dir}")
    print(f"每chunk: {CHUNK_SIZE}句")
    print(f"跳过已有输出: {skip_existing}")
    print(f"{'='*50}")

    for fpath in json_files:
        rel_path = os.path.relpath(fpath, input_dir)
        out_path = os.path.join(output_dir, rel_path)
        if skip_existing and os.path.isfile(out_path):
            skipped_existing += 1
            print(f"\n{'─'*50}")
            print(f"跳过(已存在): {os.path.basename(fpath)}")
            print(f"  已有输出: {out_path}")
            continue
        try:
            ok = process_one_file(fpath, out_path, client)
            if ok:
                success += 1
        except Exception as e:
            print(f"  [ERROR] {e}")
            traceback.print_exc()

    print(f"\n{'='*50}")
    print(f"完成! 成功 {success}/{len(json_files)}, 跳过(已存在) {skipped_existing}")
    print(f"{'='*50}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default=INPUT_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--chunk_size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--skip_existing", action="store_true", help="如果输出文件已存在则跳过该剧本")
    args = parser.parse_args()
    CHUNK_SIZE = args.chunk_size
    run(input_dir=args.input_dir, output_dir=args.output_dir, skip_existing=args.skip_existing)
