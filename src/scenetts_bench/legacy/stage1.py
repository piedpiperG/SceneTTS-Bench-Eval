"""
Timbre-Jump Benchmark - Stage 1
Step 1: LLM 生成纯剧本（raw text）
Step 2: LLM 解析对话并标注情感信息
"""

import os
import sys
import io
import json
import time
import random
import re
import traceback

try:
    from openai import AzureOpenAI
except Exception:
    AzureOpenAI = None

from scenetts_bench.paths import BENCHMARK_OUTPUT_ROOT, PROJECT_ROOT as REPO_ROOT


def _configure_stdio_utf8() -> None:
    """Prefer reconfigure over replacing stdio wrappers in-process."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8")
            continue
        except Exception:
            pass
        buffer = getattr(stream, "buffer", None)
        if buffer is None:
            continue
        try:
            setattr(sys, stream_name, io.TextIOWrapper(buffer, encoding="utf-8", line_buffering=True))
        except Exception:
            continue


_configure_stdio_utf8()

# ======================== API 配置 ========================
API_KEY = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_API_KEY", os.getenv("AZURE_OPENAI_API_KEY", ""))
ENDPOINT = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_ENDPOINT", os.getenv("AZURE_OPENAI_ENDPOINT", ""))
API_VERSION = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
DEPLOYMENT_NAME = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_DEPLOYMENT", "gpt-5.2")
API_CALL_DELAY = 1.0

PROJECT_ROOT = str(REPO_ROOT)
OUTPUT_DIR = str(BENCHMARK_OUTPUT_ROOT)

# ======================== 剧本类型 ========================
GENRES_ZH = [
    "悬疑犯罪", "家庭伦理", "古装仙侠", "都市爱情",
    "喜剧搞笑", "恐怖惊悚", "职场商战", "科幻冒险",
    "战争历史", "校园青春",
]

GENRES_EN = [
    "SuspenseCrime", "FamilyDrama", "WuxiaFantasy", "UrbanRomance",
    "Comedy", "HorrorThriller", "WorkplacePowerplay", "SciFiAdventure",
    "WarHistory", "CampusYouth",
]


def normalize_language(language):
    s = str(language or "").strip().lower()
    if s in {"en", "english"}:
        return "en"
    return "zh"


def get_genres(language="zh"):
    return GENRES_EN if normalize_language(language) == "en" else GENRES_ZH


DIALOGUE_HEAD_RE = re.compile(r'^\s*(?:【[^】]+】|\[[^\[\]]+\]|[A-Za-z][A-Za-z .\'’\-]{0,80}\s*(?:<[^>]+>)?(?:\([^)]*\))?\s*[:：])')
DIALOGUE_LINE_RE = re.compile(
    r'^\s*(?:【([^】]+)】|\[([^\[\]]+)\]|([A-Za-z][A-Za-z .\'’\-]{0,80}?))\s*(?:<([^>]+)>)?(?:\(([^)]*)\))?\s*[:：]\s*[\"“”‘’](.+?)[\"“”‘’]\s*$'
)
VALID_TENSION_TARGETS = {"high_arousal", "high_dominance", "normal"}
INSTRUCT_EMOTION_CHOICES = [
    "自然",
    "冷静",
    "愤怒",
    "紧张",
    "低落",
    "惊讶",
    "坚定",
    "温柔",
    "嘲讽",
    "压抑",
    "激动",
]
TENSION_MAX_RATIOS = {
    "high_arousal": 0.10,
    "high_dominance": 0.20,
}
HIGH_AROUSAL_EMOTIONS = {"崩溃", "激动", "震惊", "恐惧"}
HIGH_DOMINANCE_EMOTIONS = {"愤怒", "嘲讽", "揶揄", "压抑"}
HIGH_AROUSAL_HINTS = ("崩", "吼", "喊", "尖叫", "失控", "爆发", "震惊", "惊恐", "恐惧")
HIGH_DOMINANCE_HINTS = ("压迫", "质问", "命令", "逼问", "威胁", "审问", "冷硬", "控制", "施压")


def normalize_text(v):
    return re.sub(r"\s+", " ", str(v or "")).strip()


def match_dialogue_line(line):
    return DIALOGUE_LINE_RE.match(str(line or "").strip())


def is_dialogue_line(line):
    return match_dialogue_line(line) is not None


def parse_intensity_value(v, default=0.5):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def normalize_tension_target(value):
    s = normalize_text(value).lower()
    if s in VALID_TENSION_TARGETS:
        return s
    alias_map = {
        "arousal": "high_arousal",
        "high-arousal": "high_arousal",
        "dominance": "high_dominance",
        "high-dominance": "high_dominance",
        "normal": "normal",
        "none": "normal",
    }
    return alias_map.get(s, "normal")


def infer_instruct_emotion(value):
    text = normalize_text(value)
    if text in INSTRUCT_EMOTION_CHOICES:
        return text
    explicit_map = {
        "平静": "冷静",
        "焦虑": "紧张",
        "恐惧": "紧张",
        "无奈": "低落",
        "悲伤": "低落",
        "委屈": "低落",
        "震惊": "惊讶",
        "吃惊": "惊讶",
        "错愕": "惊讶",
        "果断": "坚定",
        "揶揄": "嘲讽",
        "反讽": "嘲讽",
        "讥讽": "嘲讽",
        "讽刺": "嘲讽",
        "崩溃": "激动",
        "克制": "压抑",
        "隐忍": "压抑",
        "收着": "压抑",
        "心虚": "紧张",
        "发懵": "惊讶",
        "强装从容": "压抑",
        "紧张吞吐": "紧张",
        "委屈控诉": "低落",
        "恐惧自辩": "紧张",
        "后怕": "紧张",
    }
    if text in explicit_map:
        return explicit_map[text]
    if re.search(r"愤|怒|恼火|暴怒", text):
        return "愤怒"
    if re.search(r"焦虑|恐惧|疑惑|慌|怕|心虚|紧张|吞吐|迟疑|支吾|紧绷|发虚", text):
        return "紧张"
    if re.search(r"无奈|悲|失落|沮丧|难过|委屈|绝望|心酸", text):
        return "低落"
    if re.search(r"震惊|惊讶|吃惊|错愕|发懵", text):
        return "惊讶"
    if re.search(r"坚定|果断|坚决|笃定", text):
        return "坚定"
    if re.search(r"温柔|轻柔|柔和|安抚", text):
        return "温柔"
    if re.search(r"嘲讽|揶揄|反讽|讥讽|讽刺|冷笑|带刺|阴阳", text):
        return "嘲讽"
    if re.search(r"压抑|克制|隐忍|压着|收着|强装从容|低声否认|强撑镇定", text):
        return "压抑"
    if re.search(r"激动|崩溃|失控|暴躁|亢奋", text):
        return "激动"
    if re.search(r"平静|冷静|理性|镇定", text):
        return "冷静"
    if text == "angry":
        return "愤怒"
    if text == "afraid":
        return "紧张"
    if text == "disgusted":
        return "愤怒"
    if text in {"sad", "melancholic"}:
        return "低落"
    if text == "surprised":
        return "惊讶"
    if text == "calm":
        return "冷静"
    if text in {"gentle", "soft"}:
        return "温柔"
    if text in {"sarcastic", "mocking"}:
        return "嘲讽"
    if text in {"suppressed", "restrained"}:
        return "压抑"
    if text in {"excited", "overwhelmed"}:
        return "激动"
    if text == "happy":
        return "自然"
    return "自然"


def normalize_dialogue_entry(dialogue):
    if not isinstance(dialogue, dict):
        return None
    character = normalize_text(dialogue.get("character"))
    text = _safe_strip_quotes(dialogue.get("text"))
    if not character or not text:
        return None
    emotion = normalize_text(dialogue.get("emotion"))
    context = normalize_text(dialogue.get("context"))
    emotion_reason = normalize_text(dialogue.get("emotion_reason") or dialogue.get("emotionreason"))
    emotion_instruct = normalize_text(dialogue.get("emotion_instruct"))
    if emotion_instruct not in INSTRUCT_EMOTION_CHOICES:
        emotion_instruct = infer_instruct_emotion(f"{emotion} {context} {emotion_reason}")
    elif emotion_instruct == "自然":
        inferred = infer_instruct_emotion(f"{emotion} {context} {emotion_reason}")
        if inferred != "自然":
            emotion_instruct = inferred
    return {
        "character": character,
        "text": text,
        "emotion": emotion or "平静",
        "emotion_instruct": emotion_instruct,
        "intensity": round(parse_intensity_value(dialogue.get("intensity"), 0.5), 1),
        "tension_target": normalize_tension_target(dialogue.get("tension_target")),
        "context": context[:18],
        "emotion_reason": emotion_reason[:18],
    }


def normalize_parsed_dialogues(dialogues):
    out = []
    for item in dialogues or []:
        normalized = normalize_dialogue_entry(item)
        if normalized is not None:
            out.append(normalized)
    return out


def infer_fallback_tension_target(dialogue):
    emotion = normalize_text(dialogue.get("emotion"))
    intensity = parse_intensity_value(dialogue.get("intensity"), 0.5)
    context = normalize_text(dialogue.get("context"))
    reason = normalize_text(dialogue.get("emotion_reason") or dialogue.get("emotionreason"))
    merged = f"{context} {reason}"

    if emotion in HIGH_AROUSAL_EMOTIONS and intensity >= 0.8:
        return "high_arousal"
    if emotion in HIGH_DOMINANCE_EMOTIONS and intensity >= 0.7:
        return "high_dominance"
    if any(h in merged for h in HIGH_AROUSAL_HINTS) and intensity >= 0.8:
        return "high_arousal"
    if any(h in merged for h in HIGH_DOMINANCE_HINTS) and intensity >= 0.7:
        return "high_dominance"
    return "normal"


def tension_sort_key(dialogue, target):
    intensity = parse_intensity_value(dialogue.get("intensity"), 0.5)
    emotion = normalize_text(dialogue.get("emotion"))
    context = normalize_text(dialogue.get("context"))
    reason = normalize_text(dialogue.get("emotion_reason") or dialogue.get("emotionreason"))
    merged = f"{emotion} {context} {reason}"
    if target == "high_arousal":
        preferred = 0 if emotion in HIGH_AROUSAL_EMOTIONS else 1
        hint_hit = 0 if any(h in merged for h in HIGH_AROUSAL_HINTS) else 1
    else:
        preferred = 0 if emotion in HIGH_DOMINANCE_EMOTIONS else 1
        hint_hit = 0 if any(h in merged for h in HIGH_DOMINANCE_HINTS) else 1
    line_id = int(dialogue.get("id", 10**9) or 10**9)
    return (intensity, preferred, hint_hit, line_id)


def apply_tension_distribution_constraints(dialogues):
    if not isinstance(dialogues, list):
        return {
            "total_normal": 0,
            "total_high_dominance": 0,
            "total_high_arousal": 0,
            "normal_ratio": 0.0,
            "high_dominance_ratio": 0.0,
            "high_arousal_ratio": 0.0,
            "tension_distribution_adjusted": False,
        }

    for d in dialogues:
        if not isinstance(d, dict):
            continue
        raw = d.get("tension_target")
        if normalize_tension_target(raw) == "normal" and raw not in VALID_TENSION_TARGETS:
            d["tension_target"] = infer_fallback_tension_target(d)
        else:
            d["tension_target"] = normalize_tension_target(raw)

    total = max(1, len([d for d in dialogues if isinstance(d, dict)]))
    adjusted = False
    for target, ratio_limit in TENSION_MAX_RATIOS.items():
        target_rows = [d for d in dialogues if isinstance(d, dict) and d.get("tension_target") == target]
        max_allowed = int(total * ratio_limit)
        if len(target_rows) <= max_allowed:
            continue
        overflow = sorted(target_rows, key=lambda row: tension_sort_key(row, target))[: len(target_rows) - max_allowed]
        for row in overflow:
            row["tension_target"] = "normal"
        adjusted = True

    counts = {"normal": 0, "high_dominance": 0, "high_arousal": 0}
    for d in dialogues:
        if not isinstance(d, dict):
            continue
        counts[normalize_tension_target(d.get("tension_target"))] += 1

    return {
        "total_normal": counts["normal"],
        "total_high_dominance": counts["high_dominance"],
        "total_high_arousal": counts["high_arousal"],
        "normal_ratio": round(counts["normal"] / total, 4),
        "high_dominance_ratio": round(counts["high_dominance"] / total, 4),
        "high_arousal_ratio": round(counts["high_arousal"] / total, 4),
        "tension_distribution_adjusted": adjusted,
    }


# ======================== LLM 调用 ========================
def create_client():
    if AzureOpenAI is None:
        raise RuntimeError("openai package is required for Stage 1 LLM generation")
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


def call_llm(client, system_prompt, user_prompt, temperature=0.8, max_tokens=4096, timeout=180):
    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_completion_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
    )
    return response.choices[0].message.content


def parse_json_response(text):
    """从LLM返回中提取JSON"""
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


# ======================== Step 1: 纯剧本生成 ========================

SCRIPT_SYSTEM_PROMPT_TEMPLATE_ZH = """你是一名专业的影视编剧。你要写出完整的配音剧本,以角色对话为主体。

剧本格式要求:

1. 开头必须包含角色表,格式如下:
---角色表---
角色名1: 性别/年龄段/身份/性格特点/声音特征
角色名2: 性别/年龄段/身份/性格特点/声音特征
...
---角色表结束---

2. 角色表后必须给出剧情背景与走向,格式如下:
---故事背景---
用2-4句话说明: 事件起点、人物关系、当前处境
---故事背景结束---
---故事走向---
用3条说明: 铺垫与冲突触发 -> 对抗升级 -> 转折与收束
---故事走向结束---
3. 正文只允许一个场景,建议格式:
场景1: 时间/地点/氛围(一句话)
4. 角色对话格式: 【角色名】<张力标签>(语气/情绪): "台词内容"
5. 不需要旁白和画外音,以纯对话推进剧情
6. 场景动作提示尽量简短,可穿插在对话之间用括号标注,如: (她猛地站起来,摔了杯子)
7. 对话必须紧扣“故事背景”和“故事走向”,人物言行前后要有因果与推进

关键:
- 角色数量{role_range}
- 场景数量固定为1个(禁止出现场景2/场景二/Scene 2等切换)
- 总对话量{dialogue_range}句（硬性下限{min_dialogues}句，建议接近{target_dialogues}句）
- 三阶段句数分配建议: {phase_distribution}
- 戏份分布建议: {role_line_constraints}
- 长独白生成目标: {monologue_target}
- 张力标签只能使用三种: <normal> / <high_dominance> / <high_arousal>
- 情绪张力分布遵循 7-2-1:
  - 绝大多数句子必须使用 <normal>（铺垫、交代、平稳对话）
  - 少量关键施压/质问句使用 <high_dominance>
  - 极少数彻底爆发句才使用 <high_arousal>
- 【真实剧本分布要求】极其鼓励打破平均分配
- 允许并鼓励核心主角出现连续多轮的大段长篇独白
- 至少要明确产出 {monologue_target}，这些长独白应由同一角色连续说出多句，便于后续作为 Task4 的长程节奏评测单元
- 如果出现大段长篇独白，必须按自然停顿拆分成多个连续的单句对话行，严禁输出几百字的单行超长段落
- 如果存在第三或第四角色,允许他们作为功能性边缘角色（如保安、服务员、手下）,全剧仅有1到2句台词即可
- 主角色可以明显包揽更多台词,不要追求所有角色平均分句
- 不要旁白,不要画外音,不要大段叙述
- 情绪跨度要大(同一角色要经历多种情感状态)
- 正文中的角色名必须严格使用角色表里的原名,禁止任何变体/修饰形式
  (例如禁止: 门内的“林晓”、黑暗里的声音=周野、像林夏的声音)
- 直接输出剧本文本,不要输出JSON,不要加任何解释说明"""


SCRIPT_SYSTEM_PROMPT_TEMPLATE_EN = """You are a professional screenwriter. Write a complete voice-acting script driven by character dialogue.

Script format requirements:

1. Start with a character list:
---Character List---
Name1: gender/age range/identity/personality/voice traits
Name2: gender/age range/identity/personality/voice traits
...
---End Character List---

2. Then provide story context and arc:
---Story Background---
2-4 sentences: inciting event, relationships, current situation
---End Story Background---
---Story Arc---
3 bullet lines: setup and trigger -> escalation -> turn and resolution
---End Story Arc---

3. Body must have exactly one scene:
Scene 1: time/location/atmosphere (one line)
4. Dialogue format: [Character]<tension_tag>(tone/emotion): "dialogue line"
5. No narration/voice-over. Advance the plot via dialogue only.
6. Keep action notes short, use parentheses between lines if needed.
7. Dialogue must strictly follow the background and arc with clear causal progression.

Key constraints:
- {role_range} characters
- Exactly 1 scene (no Scene 2 or scene switching)
- Total dialogue lines: {dialogue_range} (hard minimum {min_dialogues}, target around {target_dialogues})
- Suggested phase split: {phase_distribution}
- Cast distribution guidance: {role_line_constraints}
- Monologue generation target: {monologue_target}
- Tension tags may only be: <normal> / <high_dominance> / <high_arousal>
- Emotional tension should roughly follow a 7-2-1 pattern:
  - the overwhelming majority of lines must use <normal>
  - a small number of key pressure/interrogation lines may use <high_dominance>
  - only very rare full-breakdown moments may use <high_arousal>
- [Real script distribution requirement] Strongly encourage breaking average allocation
- Allow and encourage the core lead to deliver long uninterrupted monologues across multiple turns
- You must explicitly create {monologue_target}; each should be a consecutive multi-line speech block by the same role so it can serve as a Task4 long-range rhythm evaluation unit
- If a monologue becomes long, split it into multiple consecutive single-sentence dialogue lines by natural pauses; never output a huge one-line paragraph
- If a third or fourth role appears, they may act as functional edge roles (guard, waiter, subordinate, messenger) and only speak 1-2 lines in the whole script
- The lead may carry the overwhelming majority of lines; do not force balanced turn-taking
- Large emotional range per character
- Character labels in dialogue must exactly match the character list (no aliases/variants)
- Output plain script text only; no JSON, no explanations."""


LENGTH_LEVEL_CONFIG = {
    "short": {
        "dialogue_range": "24~30",
        "min_dialogues": 24,
        "max_dialogues": 30,
        "target_dialogues": "26",
        "script_max_tokens": 9000,
        "role_min": 2,
        "role_max": 2,
        "role_range_zh": "固定2人",
        "role_range_en": "exactly 2",
        "phase_distribution_zh": "阶段1约25%, 阶段2约45%, 阶段3约30%",
        "phase_distribution_en": "phase1 about 25%, phase2 about 45%, phase3 about 30%",
        "role_line_constraints_zh": "只约束总台词量, 不强制均分; 允许核心主角连续独白, 另一角色只承担必要对手戏",
        "role_line_constraints_en": "only constrain total line count; do not force balance; allow the lead to dominate with long monologues while the other role only supports key exchanges",
        "monologue_target_zh": "至少 2 段可用于 Task4 的长独白（每段至少连续 2 句）",
        "monologue_target_en": "at least 2 Task4-eligible monologue blocks (each with at least 2 consecutive lines)",
        "max_generation_attempts": 3,
    },
    "medium": {
        "dialogue_range": "36~48",
        "min_dialogues": 36,
        "max_dialogues": 48,
        "target_dialogues": "42",
        "script_max_tokens": 12000,
        "role_min": 2,
        "role_max": 3,
        "role_range_zh": "2-3人",
        "role_range_en": "2-3",
        "phase_distribution_zh": "阶段1约25%, 阶段2约45%, 阶段3约30%",
        "phase_distribution_en": "phase1 about 25%, phase2 about 45%, phase3 about 30%",
        "role_line_constraints_zh": "只约束总台词量, 不强制主配角均分; 允许第三角色仅有1-2句功能性台词",
        "role_line_constraints_en": "only constrain total line count; do not balance the cast; if a third role exists it may appear as a functional edge role with only 1-2 lines",
        "monologue_target_zh": "至少 3 段可用于 Task4 的长独白（优先由主角承担，每段至少连续 2 句）",
        "monologue_target_en": "at least 3 Task4-eligible monologue blocks (preferably by the lead, each with at least 2 consecutive lines)",
        "max_generation_attempts": 3,
    },
    "long": {
        "dialogue_range": "56~72",
        "min_dialogues": 56,
        "max_dialogues": 72,
        "target_dialogues": "64",
        "script_max_tokens": 16000,
        "role_min": 3,
        "role_max": 4,
        "role_range_zh": "固定3人, 特殊题材最多4人",
        "role_range_en": "3 roles by default, with at most 4 for special genres",
        "phase_distribution_zh": "阶段1约25%, 阶段2约45%, 阶段3约30%",
        "phase_distribution_en": "phase1 about 25%, phase2 about 45%, phase3 about 30%",
        "role_line_constraints_zh": "只约束总台词量, 不强制前三角色均分; 第四角色允许只承担1-2句边缘触发台词",
        "role_line_constraints_en": "only constrain total line count; do not force the top three roles to balance evenly; a fourth role may remain an edge trigger role with only 1-2 lines",
        "monologue_target_zh": "至少 4 段可用于 Task4 的长独白（主角至少承担其中 2 段，每段至少连续 2 句）",
        "monologue_target_en": "at least 4 Task4-eligible monologue blocks (the lead should carry at least 2 of them, each with at least 2 consecutive lines)",
        "max_generation_attempts": 4,
    },
}


def normalize_length_level(length_level):
    s = str(length_level or "").strip().lower()
    aliases = {
        "ultralong": "long",
        "ultra-long": "long",
        "xlong": "long",
        "xl": "long",
    }
    s = aliases.get(s, s)
    if s in ("short", "medium", "long"):
        return s
    return "medium"


def get_length_profile(length_level="medium"):
    level = normalize_length_level(length_level)
    return level, LENGTH_LEVEL_CONFIG[level]


def build_script_system_prompt(length_level="medium", language="zh"):
    _, profile = get_length_profile(length_level)
    dialogue_range = profile["dialogue_range"]
    min_dialogues = int(profile.get("min_dialogues", 1))
    target_dialogues = str(profile.get("target_dialogues", dialogue_range))
    role_range = profile["role_range_en"] if normalize_language(language) == "en" else profile["role_range_zh"]
    phase_distribution = profile["phase_distribution_en"] if normalize_language(language) == "en" else profile["phase_distribution_zh"]
    role_line_constraints = (
        profile["role_line_constraints_en"] if normalize_language(language) == "en" else profile["role_line_constraints_zh"]
    )
    monologue_target = (
        profile["monologue_target_en"] if normalize_language(language) == "en" else profile["monologue_target_zh"]
    )
    template = SCRIPT_SYSTEM_PROMPT_TEMPLATE_EN if normalize_language(language) == "en" else SCRIPT_SYSTEM_PROMPT_TEMPLATE_ZH
    return template.format(
        dialogue_range=dialogue_range,
        min_dialogues=min_dialogues,
        target_dialogues=target_dialogues,
        role_range=role_range,
        phase_distribution=phase_distribution,
        role_line_constraints=role_line_constraints,
        monologue_target=monologue_target,
    )


def build_script_prompt(genre, length_level="medium", language="zh"):
    _, profile = get_length_profile(length_level)
    dialogue_range = profile["dialogue_range"]
    min_dialogues = int(profile.get("min_dialogues", 1))
    target_dialogues = str(profile.get("target_dialogues", dialogue_range))
    role_range = profile["role_range_en"] if normalize_language(language) == "en" else profile["role_range_zh"]
    phase_distribution = profile["phase_distribution_en"] if normalize_language(language) == "en" else profile["phase_distribution_zh"]
    role_line_constraints = (
        profile["role_line_constraints_en"] if normalize_language(language) == "en" else profile["role_line_constraints_zh"]
    )
    monologue_target = (
        profile["monologue_target_en"] if normalize_language(language) == "en" else profile["monologue_target_zh"]
    )
    if normalize_language(language) == "en":
        return f"""Write a voice-acting script in the "{genre}" genre.

Requirements:
1. The beginning must include:
   - Character List (fixed format)
   - Story Background (2-4 sentences)
   - Story Arc (3 bullet points for a 3-stage progression)
2. Body must contain only one scene labeled exactly "Scene 1"
3. Plot must be complete and advanced only through character dialogue
4. Each dialogue turn must serve the background and arc; no context-free small talk
5. Rich emotional changes with at least 2-3 sharp emotional turns
6. Dialogue should be natural and performable by voice actors
7. Total dialogue lines should be {dialogue_range}, with a hard minimum of {min_dialogues} lines, target around {target_dialogues} lines
8. Character count should stay within {role_range}
9. Keep the 3-stage progression balanced with {phase_distribution}
10. Cast distribution should follow this guidance: {role_line_constraints}
11. Monologue generation target: {monologue_target}
12. [Real script distribution requirement] Strongly encourage breaking average allocation: allow the core lead to deliver long consecutive monologues and let edge roles speak only 1-2 lines when appropriate
13. You must explicitly create {monologue_target}; each monologue block must be split into consecutive single-sentence lines rather than one giant paragraph
14. Dialogue speaker labels must exactly match the Character List labels
15. Emotional tension should roughly follow 7-2-1: mostly normal dialogue, a small number of pressure/interrogation lines, and only very rare full-breakdown lines
16. Keep all content in English

Output script text only, no extra notes."""

    return f"""请写一个【{genre}】类型的配音剧本。

要求:
1. 开头必须依次包含:
   - 角色表(按固定格式)
   - 故事背景(2-4句,交代前因)
   - 故事走向(3条,分别对应三阶段推进)
2. 正文必须是单场景,只能出现“场景1”,不允许切换到场景2
3. 故事要完整(有起承转合),但完全通过角色对话推进,不要旁白
4. 人物对话要严格服务于前面给出的背景与走向,每轮对话都应推动冲突发展,避免“无上下文闲聊”
5. 角色对话中情感变化要丰富且自然,包含至少2-3处情绪急转
6. 对话要口语化、自然,适合配音演员朗读
7. 总对话量控制在{dialogue_range}句，硬性下限{min_dialogues}句，建议接近{target_dialogues}句
8. 角色数必须控制在{profile["role_range_zh"]}
9. 三阶段句数占比建议为: {profile["phase_distribution_zh"]}
10. 戏份分布遵循以下建议: {profile["role_line_constraints_zh"]}
11. 长独白生成目标: {monologue_target}
12. 【真实剧本分布要求】极其鼓励打破平均分配！允许并鼓励核心主角出现连续多轮的大段长篇独白；如果存在第三或第四角色，允许他们作为“功能性边缘角色”（如保安、服务员、手下），全剧仅有1到2句台词即可
13. 你必须明确产出 {monologue_target}；每段都必须由同一角色连续说出多句，并且拆成多个连续的单句对话行，不能写成一整段超长单行
14. 情绪张力分布尽量遵循 7-2-1：大多数对白保持 normal，少量关键施压/质问句可偏 high_dominance，极少数彻底爆发句才偏 high_arousal
15. 正文中角色发言时的角色名必须与角色表完全一致,不允许加任何前缀、后缀、引号修饰或“某某的声音”这类写法

直接输出剧本文本,不需要任何前言后语。"""


def _dialogue_counts_by_character(parsed):
    counts = {}
    for d in parsed.get("dialogues", []) or []:
        if not isinstance(d, dict):
            continue
        name = str(d.get("character", "")).strip()
        text = str(d.get("text", "")).strip()
        if not name or not text:
            continue
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def validate_parsed_script(parsed, length_level="medium"):
    level, profile = get_length_profile(length_level)
    counts = _dialogue_counts_by_character(parsed)
    total_dialogues = int(parsed.get("total_dialogues", 0) or 0)
    role_count = len(counts)
    errors = []
    warnings = []

    if total_dialogues < int(profile["min_dialogues"]):
        errors.append(f"对话数不足: {total_dialogues} < {profile['min_dialogues']}")
    if total_dialogues > int(profile["max_dialogues"]):
        warnings.append(f"对话数超过建议上限: {total_dialogues} > {profile['max_dialogues']}")

    if role_count < int(profile["role_min"]) or role_count > int(profile["role_max"]):
        errors.append(f"角色数不符合要求: {role_count} not in [{profile['role_min']}, {profile['role_max']}]")

    role_lines = list(counts.values())
    if role_lines:
        lead_share = role_lines[0] / max(total_dialogues, 1)
        if lead_share > 0.90:
            errors.append(f"主角色占比过高: {lead_share:.2%} > 90%")

    return {
        "ok": not errors,
        "level": level,
        "total_dialogues": total_dialogues,
        "role_count": role_count,
        "counts": counts,
        "errors": errors,
        "warnings": warnings,
    }


def generate_script(client, genre, length_level="medium", language="zh"):
    _, profile = get_length_profile(length_level)
    prompt = build_script_prompt(genre, length_level=length_level, language=language)
    system_prompt = build_script_system_prompt(length_level=length_level, language=language)
    max_tokens = max(512, int(profile["script_max_tokens"]))
    return call_llm(client, system_prompt, prompt, temperature=0.9, max_tokens=max_tokens)


# ======================== Step 2: 分块解析 ========================

def split_script_into_scenes(script_text):
    """
    单场景协议下的解析分块:
    - 短文本: 整段解析
    - 长文本: 按“对话句数”切块，降低JSON截断风险
    """
    text = str(script_text or "").strip()
    if not text:
        return []

    lines = text.splitlines()
    first_dialogue_idx = None
    total_dialogues = 0
    for i, line in enumerate(lines):
        if is_dialogue_line(line):
            total_dialogues += 1
            if first_dialogue_idx is None:
                first_dialogue_idx = i

    # 短脚本直接整段解析
    if first_dialogue_idx is None or total_dialogues <= 20 or len(text) <= 2200:
        return [text]

    header = "\n".join(lines[:first_dialogue_idx]).strip()
    body_lines = lines[first_dialogue_idx:]

    # 每块最多约14句对话，显著降低JSON输出长度
    max_dialogues_per_chunk = 14
    chunks = []
    cur_lines = []
    cur_dialogues = 0

    for line in body_lines:
        is_dialogue = is_dialogue_line(line)

        # 在“新对话行”到来时判断是否切块，避免中间截断动作说明
        if is_dialogue and cur_dialogues >= max_dialogues_per_chunk and cur_lines:
            chunk_body = "\n".join(cur_lines).strip()
            chunk = f"{header}\n\n{chunk_body}".strip() if header else chunk_body
            if chunk:
                chunks.append(chunk)
            cur_lines = []
            cur_dialogues = 0

        cur_lines.append(line)
        if is_dialogue:
            cur_dialogues += 1

    if cur_lines:
        chunk_body = "\n".join(cur_lines).strip()
        chunk = f"{header}\n\n{chunk_body}".strip() if header else chunk_body
        if chunk:
            chunks.append(chunk)

    return chunks if chunks else [text]



def _split_by_length(text, max_len):
    """按字数硬切,尽量在换行处断开"""
    chunks = []
    while len(text) > max_len:
        cut = text[:max_len].rfind('\n')
        if cut < max_len // 2:
            cut = max_len
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return chunks


def extract_characters_from_script(script_text):
    """
    从剧本中提取角色信息。
    优先解析开头的角色表(---角色表---...---角色表结束---),
    fallback到正则提取【角色名】。
    """
    characters = {}

    # 方法1: 解析结构化角色表（中英双格式）
    table_patterns = [
        r'---\s*角色表\s*---\s*\n(.*?)\n\s*---\s*角色表结束\s*---',
        r'---\s*Character\s*List\s*---\s*\n(.*?)\n\s*---\s*End\s*Character\s*List\s*---',
        r'---\s*Characters\s*---\s*\n(.*?)\n\s*---\s*End\s*Characters\s*---',
    ]
    table_text = ""
    for p in table_patterns:
        m = re.search(p, script_text, re.DOTALL | re.IGNORECASE)
        if m:
            table_text = m.group(1)
            break
    if table_text:
        for line in table_text.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            # 匹配 "角色名: 描述" 或 "角色名：描述" 或 "- 角色名: 描述"
            m = re.match(r'^[-\d.、]*\s*(.+?)[：:]\s*(.+)$', line)
            if m:
                name = m.group(1).strip().strip('【】[]')
                desc = m.group(2).strip()
                characters[name] = desc
    
    # 方法2: fallback — 仅在未解析到角色表时，从对话中提取角色名
    if not characters:
        dialogue_names = re.findall(r'【(.+?)】|\[([^\[\]]+)\]', script_text)
        for name_zh, name_en in dialogue_names:
            name = (name_zh or name_en or "").strip()
            if not name:
                continue
            if name not in characters:
                characters[name] = ""

    # 转为列表,保持出场顺序
    seen = set()
    char_list = []
    # 先加角色表中的(有描述的优先)
    for name, desc in characters.items():
        if name not in seen:
            seen.add(name)
            char_list.append({"name": name, "description": desc})
    
    return char_list


PARSE_SYSTEM_PROMPT = """你是一名语音情感标注专家。你需要从剧本片段中提取每一句角色对话,并标注情感信息。
只输出JSON数组,不要有任何额外文字。"""


def build_parse_chunk_prompt(chunk_text, chunk_index, full_script_summary="", allowed_characters=None):
    """为单个场景/片段构建解析prompt"""
    context_hint = ""
    if full_script_summary:
        context_hint = f"\n【全剧梗概(供理解上下文)】\n{full_script_summary}\n"
    role_hint = ""
    if allowed_characters:
        role_hint = (
            "\n【可用角色名白名单】\n"
            + ", ".join(allowed_characters)
            + "\n"
            + "要求: 输出的character字段必须严格使用白名单中的角色名，不允许变体名称。\n"
        )

    return f"""请解析以下剧本片段(第{chunk_index + 1}段),提取所有角色对话。
{context_hint}
{role_hint}
【剧本片段】
{chunk_text}

【输出要求】
输出一个JSON数组,每个元素是一句对话:
[
  {{
    "character": "角色名",
    "text": "台词原文(纯文字,去掉引号)",
    "emotion": "原始情感标签(开放表达,如阴阳怪气/无奈/发懵/心虚等都可以)",
    "emotion_instruct": "闭集情感标签(只能从: 自然/冷静/愤怒/紧张/低落/惊讶/坚定/温柔/嘲讽/压抑/激动 中选择)",
    "intensity": 0.7,
    "tension_target": "normal",
    "context": "语境(简短短语,不超过18字)",
    "emotion_reason": "情感理由(简短短语,不超过18字)"
  }}
]

注意:
- 只提取角色说的对话,旁白/描写不算
- 如果片段中没有对话,输出空数组 []
- intensity范围0.0-1.0,保留1位小数
- tension_target 只能是: high_arousal / high_dominance / normal
- emotion 可以自由表达
- emotion_instruct 必须严格从这11类里选: 自然/冷静/愤怒/紧张/低落/惊讶/坚定/温柔/嘲讽/压抑/激动
- 不要把明显带有方向性的情绪都回收到“自然”
- 如果 emotion 出现以下表述，emotion_instruct 应优先这样选:
  - 心虚 / 后怕 / 吞吐 / 迟疑 / 发慌 / 被逼问时解释 -> 紧张
  - 委屈 / 难受 / 失落 / 绝望 / 被威胁后的低沉自辩 -> 低落
  - 克制 / 隐忍 / 强装从容 / 低声否认 / 压着说 -> 压抑
  - 阴阳怪气 / 带刺 / 冷笑 / 反讽 -> 嘲讽
  - 崩溃 / 失控 / 急怒反驳 / 明显上冲 -> 激动
- 只有在没有明显情绪方向、确实只是普通陈述时，才选择“自然”
- 标签分布要尽量符合 7-2-1:
  - normal 约占 70%~80%
  - high_dominance 约占 10%~20%
  - high_arousal 约占 0%~10%
- 绝大多数句子应为 normal
- 只有关键施压、质问、控制场景才使用 high_dominance
- 只有极少数彻底爆发场景才使用 high_arousal
- 必须输出合法JSON,不要附加解释文本"""


def _count_dialogue_lines(text):
    if not text:
        return 0
    return sum(1 for line in str(text).splitlines() if is_dialogue_line(line))


def _safe_strip_quotes(text):
    s = str(text or "").strip()
    s = re.sub(r'^[\"“”‘’]+', '', s)
    s = re.sub(r'[\"“”‘’]+$', '', s)
    return s.strip()


def _guess_emotion_from_tone(tone_text):
    tone = str(tone_text or "")
    tone_lower = tone.lower()
    mapping = [
        ("furious", "愤怒", 0.9), ("angry", "愤怒", 0.8), ("rage", "愤怒", 0.9),
        ("sad", "悲伤", 0.8), ("cry", "悲伤", 0.8), ("choked", "悲伤", 0.7),
        ("happy", "喜悦", 0.7), ("joy", "喜悦", 0.7), ("relaxed", "喜悦", 0.6),
        ("anxious", "焦虑", 0.8), ("nervous", "焦虑", 0.8), ("tense", "焦虑", 0.7), ("urgent", "焦虑", 0.7),
        ("afraid", "恐惧", 0.8), ("fear", "恐惧", 0.8),
        ("shocked", "震惊", 0.8), ("surprised", "震惊", 0.8),
        ("calm", "平静", 0.4), ("cold", "平静", 0.5), ("restrained", "压抑", 0.6), ("suppressed", "压抑", 0.6),
        ("愤", "愤怒", 0.8), ("怒", "愤怒", 0.8), ("吼", "愤怒", 0.9),
        ("哭", "悲伤", 0.8), ("哽", "悲伤", 0.7), ("颤", "悲伤", 0.7),
        ("笑", "喜悦", 0.7), ("轻松", "喜悦", 0.6),
        ("慌", "焦虑", 0.8), ("急", "焦虑", 0.7), ("紧张", "焦虑", 0.7),
        ("怕", "恐惧", 0.8), ("惊", "震惊", 0.8),
        ("冷", "平静", 0.5), ("平静", "平静", 0.4), ("低沉", "压抑", 0.6),
    ]
    for k, emotion, intensity in mapping:
        if k in tone_lower or k in tone:
            return emotion, intensity
    return "平静", 0.5


def fallback_extract_dialogues_from_chunk(chunk_text, allowed_characters=None):
    """
    当LLM返回被截断/非JSON时的兜底提取:
    - 只做结构提取，保证不会出现“0句”
    """
    dialogues = []
    allowed_set = set(allowed_characters or [])

    for line in str(chunk_text or "").splitlines():
        m = match_dialogue_line(line)
        if not m:
            continue
        character = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        explicit_tension = normalize_tension_target(m.group(4) or "")
        tone = (m.group(5) or "").strip()
        text = _safe_strip_quotes(m.group(6))
        if not character or not text:
            continue
        if allowed_set and character not in allowed_set:
            continue
        emotion, intensity = _guess_emotion_from_tone(tone)
        inferred_tension = infer_fallback_tension_target(
            {
                "emotion": emotion,
                "intensity": round(float(intensity), 1),
                "context": "当前场景对话",
                "emotion_reason": f"语气:{tone}"[:18] if tone else "语义与语气一致",
            }
        )
        dialogues.append({
            "character": character,
            "text": text,
            "emotion": emotion,
            "emotion_instruct": infer_instruct_emotion(emotion),
            "intensity": round(float(intensity), 1),
            "tension_target": explicit_tension if explicit_tension in VALID_TENSION_TARGETS else inferred_tension,
            "context": "当前场景对话",
            "emotion_reason": f"语气:{tone}"[:18] if tone else "语义与语气一致",
        })

    return normalize_parsed_dialogues(dialogues)


def parse_chunk(client, chunk_text, chunk_index, full_script_summary="", allowed_characters=None, max_retries=2):
    """
    解析单个片段,带重试。
    返回对话列表(list of dict),失败返回空列表。
    """
    prompt = build_parse_chunk_prompt(
        chunk_text,
        chunk_index,
        full_script_summary,
        allowed_characters=allowed_characters,
    )
    dialogue_count = max(1, _count_dialogue_lines(chunk_text))
    # 按片段对话数动态放大输出预算，降低被截断概率
    parse_max_tokens = min(8000, max(2200, 180 * dialogue_count + 1200))

    for attempt in range(max_retries + 1):
        try:
            response = call_llm(
                client,
                PARSE_SYSTEM_PROMPT,
                prompt,
                temperature=0.2,
                max_tokens=parse_max_tokens,
            )
            result = parse_json_response(response)

            if result is None:
                print(f"    [重试{attempt+1}] JSON解析失败")
                time.sleep(API_CALL_DELAY)
                continue

            # result可能是数组或包含dialogues字段的对象
            if isinstance(result, list):
                return normalize_parsed_dialogues(result)
            elif isinstance(result, dict):
                if "dialogues" in result:
                    return normalize_parsed_dialogues(result["dialogues"])
                # 可能整个就是单条对话
                if "character" in result and "text" in result:
                    return normalize_parsed_dialogues([result])

            print(f"    [重试{attempt+1}] 返回格式不符预期: {type(result)}")

        except Exception as e:
            print(f"    [重试{attempt+1}] 异常: {e}")

        time.sleep(API_CALL_DELAY)

    fallback_dialogues = fallback_extract_dialogues_from_chunk(chunk_text, allowed_characters=allowed_characters)
    if fallback_dialogues:
        print(f"    [兜底] 正则提取 {len(fallback_dialogues)} 句对话")
    return fallback_dialogues


def generate_script_summary(client, script_text):
    """用LLM生成剧本梗概(供分块解析时提供全局上下文)"""
    prompt = f"请用2-3句话概括以下剧本的故事梗概和主要角色关系,不超过150字:\n\n{script_text[:3000]}"
    return call_llm(client, "你是一个剧本分析助手,只输出梗概,不加额外说明。", prompt, temperature=0.3, max_tokens=300)


def map_alias_names_with_llm(client, unknown_names, allowed_names, full_script_summary=""):
    """
    用LLM把别名角色映射到白名单角色。
    返回: {unknown_name: allowed_name}
    """
    if not unknown_names or not allowed_names:
        return {}

    context_hint = ""
    if full_script_summary:
        context_hint = f"\n【剧情摘要】\n{full_script_summary}\n"

    system_prompt = "你是角色名规范化助手。你只能把输入角色名映射到给定白名单中的角色名。只输出JSON对象。"
    user_prompt = f"""请将“待映射角色名”逐一映射到“白名单角色名”中的一个最匹配项。
{context_hint}
【白名单角色名】
{json.dumps(allowed_names, ensure_ascii=False)}

【待映射角色名】
{json.dumps(unknown_names, ensure_ascii=False)}

输出格式(只输出JSON对象):
{{
  "别名A": "白名单角色1",
  "别名B": "白名单角色2"
}}
"""
    try:
        resp = call_llm(client, system_prompt, user_prompt, temperature=0.0, max_tokens=1200)
        parsed = parse_json_response(resp)
        if not isinstance(parsed, dict):
            return {}
        valid = {}
        for k, v in parsed.items():
            kk = str(k).strip()
            vv = str(v).strip()
            if kk and vv in allowed_names:
                valid[kk] = vv
        return valid
    except Exception:
        return {}


def normalize_dialogue_characters(client, dialogues, allowed_names, full_script_summary=""):
    """
    将对话角色名统一到白名单，防止产生“门内的XX”等变体名称。
    """
    if not dialogues or not allowed_names:
        return dialogues

    allowed_set = set(allowed_names)
    unknown_names = []
    seen = set()
    for d in dialogues:
        if not isinstance(d, dict):
            continue
        c = str(d.get("character", "")).strip()
        if c and c not in allowed_set and c not in seen:
            seen.add(c)
            unknown_names.append(c)

    if not unknown_names:
        return dialogues

    mapping = map_alias_names_with_llm(client, unknown_names, allowed_names, full_script_summary)
    fallback = allowed_names[0]
    replaced = 0

    for d in dialogues:
        if not isinstance(d, dict):
            continue
        c = str(d.get("character", "")).strip()
        if not c:
            continue
        if c in allowed_set:
            continue
        new_name = mapping.get(c, fallback)
        if new_name in allowed_set:
            d["character"] = new_name
            replaced += 1

    print(f"    角色名规范化: unknown={len(unknown_names)}, replaced={replaced}")
    return dialogues


def parse_dialogues_chunked(client, script_text):
    """
    分块解析剧本对话。
    返回完整的解析结果dict: {characters, dialogues}
    """
    # 1. 当前协议强制单场景: 保持整段解析
    chunks = split_script_into_scenes(script_text)
    print(f"    拆分为 {len(chunks)} 个片段 (字数: {[len(c) for c in chunks]})")

    # 1.5 先提取角色表，作为后续解析白名单
    char_list = extract_characters_from_script(script_text)
    allowed_characters = [c["name"] for c in char_list if isinstance(c, dict) and c.get("name")]
    if allowed_characters:
        print(f"    角色白名单: {allowed_characters}")

    # 2. 生成全剧梗概(给每个分块提供上下文)
    summary = ""
    if len(chunks) > 1:
        # 多分块时仅提供轻量摘要，避免额外LLM调用带来的耗时与不稳定性
        summary = script_text[:300].replace("\n", " ").strip()

    # 3. 逐块解析
    all_dialogues = []
    for i, chunk in enumerate(chunks):
        print(f"    解析片段 {i+1}/{len(chunks)} ({len(chunk)}字)...")
        dialogues = parse_chunk(client, chunk, i, summary, allowed_characters=allowed_characters)
        print(f"      → 提取 {len(dialogues)} 句对话")
        all_dialogues.extend(dialogues)
        time.sleep(API_CALL_DELAY)

    # 4. 给所有对话加上全局id
    for idx, d in enumerate(all_dialogues):
        d["id"] = idx + 1

    # 5. 角色名归一化，强制落到白名单
    all_dialogues = normalize_dialogue_characters(client, all_dialogues, allowed_characters, summary)
    tension_stats = apply_tension_distribution_constraints(all_dialogues)

    return {
        "characters": char_list,
        "dialogues": all_dialogues,
        "total_dialogues": len(all_dialogues),
        "chunks_count": len(chunks),
        "tension_stats": tension_stats,
    }


def collect_script_txt_files(scripts_dir):
    files = []
    for cur_root, _, filenames in os.walk(scripts_dir):
        for fname in filenames:
            if fname.lower().endswith(".txt"):
                files.append(os.path.join(cur_root, fname))
    return sorted(files)


def parse_existing_scripts(client, scripts_dir, output_dir, skip_existing=False):
    if not os.path.isdir(scripts_dir):
        raise FileNotFoundError(f"scripts目录不存在: {scripts_dir}")

    script_files = collect_script_txt_files(scripts_dir)
    print(f"{'='*50}")
    print("Stage 1 Parse-Only: 仅执行Step2解析")
    print(f"scripts目录: {scripts_dir}")
    print(f"脚本数量: {len(script_files)}")
    print(f"输出目录: {output_dir}")
    print(f"skip_existing: {skip_existing}")
    print(f"{'='*50}")

    ok_cnt = 0
    skip_cnt = 0
    fail_cnt = 0

    for idx, script_path in enumerate(script_files, 1):
        script_id = os.path.splitext(os.path.basename(script_path))[0]
        parsed_path = os.path.join(output_dir, "parsed", script_id, f"{script_id}.json")
        os.makedirs(os.path.dirname(parsed_path), exist_ok=True)

        print(f"\n[{idx}/{len(script_files)}] {script_id}")
        if skip_existing and os.path.exists(parsed_path) and os.path.getsize(parsed_path) > 0:
            print(f"  - 跳过: 已存在 {parsed_path}")
            skip_cnt += 1
            continue

        try:
            with open(script_path, "r", encoding="utf-8") as f:
                script_text = f.read().strip()
            if len(script_text) < 50:
                print("  [FAIL] 脚本过短")
                fail_cnt += 1
                continue

            parsed = parse_dialogues_chunked(client, script_text)
            if not parsed.get("dialogues"):
                print("  [FAIL] 未提取到任何对话")
                fail_cnt += 1
                continue

            with open(parsed_path, "w", encoding="utf-8") as f:
                json.dump(parsed, f, ensure_ascii=False, indent=2)
            tension_stats = parsed.get("tension_stats", {})
            print(
                f"  ✓ 完成: 角色{len(parsed.get('characters', []))}, "
                f"对话{parsed.get('total_dialogues', 0)} -> {parsed_path}"
            )
            if tension_stats:
                print(
                    "    张力分布: "
                    f"normal={tension_stats.get('total_normal', 0)} "
                    f"dominance={tension_stats.get('total_high_dominance', 0)} "
                    f"arousal={tension_stats.get('total_high_arousal', 0)} "
                    f"adjusted={tension_stats.get('tension_distribution_adjusted', False)}"
                )
            ok_cnt += 1
        except Exception as e:
            print(f"  [FAIL] {e}")
            traceback.print_exc()
            fail_cnt += 1

        time.sleep(API_CALL_DELAY)

    print(f"\n{'='*50}")
    print(f"Parse-Only完成: 成功 {ok_cnt}, 跳过 {skip_cnt}, 失败 {fail_cnt}")
    print(f"{'='*50}")


# ======================== Pipeline ========================

def process_one_script(
    client,
    script_id,
    genre,
    output_dir,
    length_level="medium",
    language="zh",
):
    """生成 → 保存 → 分块解析 → 保存"""
    print(f"\n{'─'*50}")
    print(f"[{script_id}] 题材={genre}")
    _, profile = get_length_profile(length_level)
    max_attempts = int(profile.get("max_generation_attempts", 3))
    script_path = os.path.join(output_dir, "scripts", script_id, f"{script_id}.txt")
    parsed_path = os.path.join(output_dir, "parsed", script_id, f"{script_id}.json")
    os.makedirs(os.path.dirname(script_path), exist_ok=True)
    os.makedirs(os.path.dirname(parsed_path), exist_ok=True)

    for attempt in range(1, max_attempts + 1):
        print(f"  Step1: 生成剧本... (attempt {attempt}/{max_attempts})")
        script_text = generate_script(
            client,
            genre,
            length_level=length_level,
            language=language,
        )
        if not script_text or len(script_text) < 100:
            print(f"  [FAIL] 剧本生成失败或过短")
            continue

        print(f"  ✓ 剧本已生成 ({len(script_text)}字)")
        time.sleep(API_CALL_DELAY)

        print(f"  Step2: 分块解析对话...")
        parsed = parse_dialogues_chunked(client, script_text)
        if not parsed["dialogues"]:
            print(f"  [FAIL] 未提取到任何对话")
            continue

        validation = validate_parsed_script(parsed, length_level=length_level)
        if not validation["ok"]:
            print("  [RETRY] 数据约束未通过:")
            for err in validation["errors"]:
                print(f"    - {err}")
            print(f"    角色句数分布: {validation['counts']}")
            time.sleep(API_CALL_DELAY)
            continue

        for warning in validation.get("warnings", []):
            print(f"  [WARN] {warning}")

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_text)
        with open(parsed_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, ensure_ascii=False, indent=2)

        char_count = len(parsed["characters"])
        dial_count = parsed["total_dialogues"]
        tension_stats = parsed.get("tension_stats", {})
        print(f"  ✓ 解析完成: {char_count}个角色, {dial_count}句对话 → {parsed_path}")
        print(f"    角色句数分布: {validation['counts']}")
        if tension_stats:
            print(
                "    张力分布: "
                f"normal={tension_stats.get('total_normal', 0)} "
                f"dominance={tension_stats.get('total_high_dominance', 0)} "
                f"arousal={tension_stats.get('total_high_arousal', 0)} "
                f"adjusted={tension_stats.get('tension_distribution_adjusted', False)}"
            )
        return True

    print(f"  [FAIL] 达到最大重试次数 {max_attempts}，仍未满足数据约束")
    return False


def process_one_script_generate_only(
    client,
    script_id,
    genre,
    output_dir,
    length_level="medium",
    language="zh",
):
    """仅生成剧本并落盘，不执行对话解析。"""
    print(f"\n{'─'*50}")
    print(f"[{script_id}] 题材={genre}")
    _, profile = get_length_profile(length_level)
    max_attempts = int(profile.get("max_generation_attempts", 3))
    script_path = os.path.join(output_dir, "scripts", script_id, f"{script_id}.txt")
    os.makedirs(os.path.dirname(script_path), exist_ok=True)

    for attempt in range(1, max_attempts + 1):
        print(f"  Step1: 生成剧本... (attempt {attempt}/{max_attempts})")
        script_text = generate_script(
            client,
            genre,
            length_level=length_level,
            language=language,
        )
        if not script_text or len(script_text) < 100:
            print("  [FAIL] 剧本生成失败或过短")
            continue

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_text)

        print(f"  ✓ 剧本已生成并保存 ({len(script_text)}字) → {script_path}")
        return True

    print(f"  [FAIL] 达到最大重试次数 {max_attempts}，仍未生成可用剧本")
    return False


def get_existing_max_counter(output_dir):
    """
    扫描输出目录中已有的 script_id，返回最大序号。
    兼容历史扁平文件与当前按剧本分目录两种结构。
    """
    max_counter = 0
    id_pattern = re.compile(r"^S(\d+)_")

    scan_paths = [
        os.path.join(output_dir, "scripts"),
        os.path.join(output_dir, "parsed"),
    ]

    for root in scan_paths:
        if not os.path.exists(root):
            continue

        for cur_root, dirnames, filenames in os.walk(root):
            # 目录名可能就是 script_id（当前结构）
            for d in dirnames:
                m = id_pattern.match(d)
                if m:
                    max_counter = max(max_counter, int(m.group(1)))

            # 文件名也可能是 script_id.*（历史结构）
            for f in filenames:
                stem, _ = os.path.splitext(f)
                m = id_pattern.match(stem)
                if m:
                    max_counter = max(max_counter, int(m.group(1)))

    return max_counter


def run(
    genres=None,
    scripts_per_genre=1,
    output_dir=OUTPUT_DIR,
    length_level="medium",
    language="zh",
):
    language = normalize_language(language)
    if genres is None:
        genres = get_genres(language)
    client = create_client()

    total = len(genres) * scripts_per_genre
    success = 0
    counter = get_existing_max_counter(output_dir)

    print(f"{'='*50}")
    print(f"Stage 1: 剧本生成 + 对话解析")
    print(f"语言: {language}")
    print(f"题材: {len(genres)}种, 每种{scripts_per_genre}个, 共{total}个")
    level, profile = get_length_profile(length_level)
    print(
        "长度控制: "
        f"level={level}, scenes=1(固定), roles={profile['role_range_zh']}, "
        f"dialogues={profile['dialogue_range']}, max_tokens={profile['script_max_tokens']}"
    )
    print(f"角色句数约束: {profile['role_line_constraints_zh']}")
    print(f"三阶段占比: {profile['phase_distribution_zh']}")
    print(f"编号起点: S{counter + 1:03d} (已存在最大编号: S{counter:03d})")
    print(f"输出: {output_dir}")
    print(f"{'='*50}")

    for genre in genres:
        for i in range(scripts_per_genre):
            counter += 1
            script_id = f"S{counter:03d}_{genre}"
            try:
                ok = process_one_script(
                    client,
                    script_id,
                    genre,
                    output_dir,
                    length_level=length_level,
                    language=language,
                )
                if ok:
                    success += 1
            except Exception as e:
                print(f"  [ERROR] {e}")
                traceback.print_exc()
            time.sleep(API_CALL_DELAY)

    print(f"\n{'='*50}")
    print(f"完成! 成功 {success}/{total}")
    print(f"{'='*50}")


def generate_only(
    genres=None,
    scripts_per_genre=1,
    output_dir=OUTPUT_DIR,
    length_level="medium",
    language="zh",
):
    language = normalize_language(language)
    if genres is None:
        genres = get_genres(language)
    client = create_client()

    total = len(genres) * scripts_per_genre
    success = 0
    counter = get_existing_max_counter(output_dir)

    print(f"{'='*50}")
    print("Stage 1: 仅生成剧本（不解析对话）")
    print(f"语言: {language}")
    print(f"题材: {len(genres)}种, 每种{scripts_per_genre}个, 共{total}个")
    level, profile = get_length_profile(length_level)
    print(
        "长度控制: "
        f"level={level}, scenes=1(固定), roles={profile['role_range_zh']}, "
        f"dialogues={profile['dialogue_range']}, max_tokens={profile['script_max_tokens']}"
    )
    print(f"编号起点: S{counter + 1:03d} (已存在最大编号: S{counter:03d})")
    print(f"输出: {output_dir}")
    print(f"{'='*50}")

    for genre in genres:
        for _ in range(scripts_per_genre):
            counter += 1
            script_id = f"S{counter:03d}_{genre}"
            try:
                ok = process_one_script_generate_only(
                    client,
                    script_id,
                    genre,
                    output_dir,
                    length_level=length_level,
                    language=language,
                )
                if ok:
                    success += 1
            except Exception as e:
                print(f"  [ERROR] {e}")
                traceback.print_exc()
            time.sleep(API_CALL_DELAY)

    print(f"\n{'='*50}")
    print(f"完成! 成功 {success}/{total}")
    print(f"{'='*50}")


def test(length_level="medium", test_count=1, language="zh"):
    language = normalize_language(language)
    genre = random.choice(get_genres(language))
    count = max(1, int(test_count))
    print(f"测试模式: 随机题材 = {genre}")
    run(
        genres=[genre],
        scripts_per_genre=count,
        output_dir=os.path.join(OUTPUT_DIR, "test"),
        length_level=length_level,
        language=language,
    )


def parse_genres_arg(genres_text, language="zh"):
    """解析命令行的题材列表: 逗号分隔。空字符串表示使用默认 GENRES。"""
    raw = str(genres_text or "").strip()
    if not raw:
        return None

    parts = [x.strip() for x in re.split(r"[,\n，]+", raw) if x.strip()]
    if not parts:
        return None

    deduped = []
    seen = set()
    for g in parts:
        if g not in seen:
            seen.add(g)
            deduped.append(g)

    available = get_genres(language)
    unknown = [g for g in deduped if g not in available]
    if unknown:
        raise ValueError(
            f"未知题材: {unknown}。可选题材: {available}"
        )
    return deduped


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "test", "parse_only", "generate_only"], default="test")
    parser.add_argument("--scripts_per_genre", type=int, default=3)
    parser.add_argument(
        "--length_level",
        choices=["short", "medium", "long"],
        default="medium",
        help="Script length level",
    )
    parser.add_argument("--test_count", type=int, default=1, help="Only used in test mode: generate N scripts")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_DIR,
        help="输出目录根路径（full/parse_only 直接写此目录；test 写到此目录下的 test 子目录）",
    )
    parser.add_argument(
        "--scripts_dir",
        type=str,
        default="",
        help="parse_only模式使用: 指向已有scripts目录。为空则默认 output_dir/scripts",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="parse_only模式: 已存在 parsed json 时跳过",
    )
    parser.add_argument(
        "--genres",
        type=str,
        default="",
        help="指定题材子集，逗号分隔；留空表示使用默认全部题材",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="zh",
        choices=["zh", "en", "chinese", "english"],
        help="剧本语言：zh(中文) 或 en(英文)",
    )
    args = parser.parse_args()

    language = normalize_language(args.language)

    try:
        selected_genres = parse_genres_arg(args.genres, language=language)
    except ValueError as e:
        print(f"[参数错误] {e}")
        raise SystemExit(2)

    if args.mode == "test":
        genre = random.choice(selected_genres if selected_genres else get_genres(language))
        count = max(1, int(args.test_count))
        print(f"测试模式: 随机题材 = {genre}")
        run(
            genres=[genre],
            scripts_per_genre=count,
            output_dir=os.path.join(args.output_dir, "test"),
            length_level=args.length_level,
            language=language,
        )
    elif args.mode == "parse_only":
        scripts_dir = args.scripts_dir.strip() or os.path.join(args.output_dir, "scripts")
        client = create_client()
        parse_existing_scripts(
            client,
            scripts_dir=scripts_dir,
            output_dir=args.output_dir,
            skip_existing=args.skip_existing,
        )
    elif args.mode == "generate_only":
        generate_only(
            genres=selected_genres if selected_genres else get_genres(language),
            scripts_per_genre=args.scripts_per_genre,
            output_dir=args.output_dir,
            length_level=args.length_level,
            language=language,
        )
    else:
        run(
            genres=selected_genres if selected_genres else get_genres(language),
            scripts_per_genre=args.scripts_per_genre,
            output_dir=args.output_dir,
            length_level=args.length_level,
            language=language,
        )
