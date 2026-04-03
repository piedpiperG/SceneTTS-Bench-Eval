"""
Timbre-Jump Benchmark - Stage 4
角色 ref_wav 回填（纯文本匹配，支持单文件/批量目录）

改进点：
1) 匹配不再只看固定关键词，改为多特征加权：
   - 角色描述词命中（强字段/普通字段差异权重）
   - 文本 token 重合
   - 年龄段匹配
   - 性别一致性（可回退）
   - 音色可用状态、评分、音频文件存在性
2) 支持批量处理，和 stage1/3 一样可按目录递归处理并保持相对路径。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from openai import AzureOpenAI
except Exception:
    AzureOpenAI = None

from scenetts_bench.paths import BENCHMARK_OUTPUT_ROOT, DATA_ROOT, PROJECT_ROOT as REPO_ROOT


STRONG_FIELDS: Sequence[str] = [
    "音色昵称",
    "音色名称（原名）",
    "声音风格",
    "描述标签",
]

PROFILE_FIELDS: Sequence[str] = [
    "标题",
    "音色昵称",
    "音色名称（原名）",
    "描述标签",
    "音色年龄",
    "声音风格",
    "配音题材",
    "情绪",
    "音色描述增强",
    "Demo文案",
]

TOKEN_FIELDS: Sequence[str] = [
    "音色昵称",
    "音色名称（原名）",
    "描述标签",
    "声音风格",
    "配音题材",
    "标题",
    "情绪",
]

MATCH_TERMS: Sequence[str] = [
    "元气", "可爱", "活泼", "激情", "温柔", "沉稳", "松弛", "幽默", "专业", "霸总",
    "磁性", "低沉", "清亮", "治愈", "冷峻", "成熟", "强势", "理性", "敏感", "锋利",
    "权威", "清冷", "干练", "压迫感", "书卷气", "御姐", "少女", "少年", "大叔", "奶奶",
    "总监", "总裁", "经理", "法务", "警官", "侦探", "主持", "主播", "配音", "旁白",
    "解说", "广告", "古风", "悬疑", "科幻", "职场", "情感", "纪录片", "有声书", "广播剧",
]

GENDER_HINTS: Dict[str, Sequence[str]] = {
    "男": (
        "男", "男性", "男生", "少年", "青年", "大叔", "叔", "哥", "爷",
        "霸总", "王爷", "总裁", "先生", "爸爸", "父亲",
    ),
    "女": (
        "女", "女性", "女生", "少女", "御姐", "阿姨", "姐姐", "奶奶",
        "女王", "小姐", "妈妈", "母亲", "学妹", "闺蜜",
    ),
}

AGE_BUCKET_ORDER: Sequence[str] = ("儿童", "青少年", "青年", "中年", "老年")

STOP_TOKENS = {
    "声音", "音色", "语速", "语气", "类型", "角色", "设定", "以及", "但是", "并且",
    "有点", "一个", "这个", "那个", "默认", "nan", "none",
}

PROJECT_ROOT = str(REPO_ROOT)
DEFAULT_TTS_READY = os.path.join(
    str(BENCHMARK_OUTPUT_ROOT),
    "test",
    "tts_ready",
    "S001_职场商战",
    "S001_职场商战.json",
)

# LLM 语义匹配配置（不改CLI，默认开启；失败自动回退规则匹配）
AZURE_API_KEY = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_API_KEY", os.getenv("AZURE_OPENAI_API_KEY", ""))
AZURE_ENDPOINT = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_ENDPOINT", os.getenv("AZURE_OPENAI_ENDPOINT", ""))
AZURE_API_VERSION = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_DEPLOYMENT_NAME = os.getenv("SCENETTS_BENCH_AZURE_OPENAI_DEPLOYMENT", "gpt-5.2")
LLM_MATCH_ENABLED = os.getenv("STAGE4_LLM_MATCH", "1").strip().lower() not in {"0", "false", "off", "no"}
LLM_MATCH_POOL_MIN = 8
LLM_MATCH_POOL_MULTIPLIER = 2
LLM_MATCH_POOL_MAX = 12
LLM_MATCH_MAX_RETRIES = 1


def _s(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _norm(value: Any) -> str:
    return re.sub(r"\s+", "", _s(value)).lower()


def _norm_compact(value: Any) -> str:
    """仅保留字母数字中文，适合做 substring 命中。"""
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", _s(value).lower())


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(_s(value).strip())
    except (ValueError, TypeError):
        return default


def _get(record: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        if key in record and _s(record.get(key)).strip():
            return _s(record.get(key)).strip()
    return ""


def parse_json_response(text: str) -> Optional[Any]:
    s = _s(text).strip()
    if not s:
        return None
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
    except Exception:
        pass
    for opener, closer in [("{", "}"), ("[", "]")]:
        i = s.find(opener)
        j = s.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except Exception:
                continue
    return None


def create_llm_client() -> Optional[Any]:
    if not LLM_MATCH_ENABLED:
        return None
    if AzureOpenAI is None:
        return None
    if not AZURE_API_KEY or not AZURE_ENDPOINT:
        return None
    try:
        return AzureOpenAI(
            azure_endpoint=AZURE_ENDPOINT,
            api_key=AZURE_API_KEY,
            api_version=AZURE_API_VERSION,
        )
    except Exception:
        return None


def call_llm(client: Any, system_prompt: str, user_prompt: str, max_tokens: int = 1200) -> str:
    resp = client.chat.completions.create(
        model=AZURE_DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_completion_tokens=max_tokens,
        timeout=40.0,
    )
    return _s(resp.choices[0].message.content)


def infer_source_name_from_alias(alias_name: str, known_names: Sequence[str]) -> Optional[str]:
    raw = _s(alias_name).strip()
    if not raw:
        return None
    if raw in known_names:
        return raw

    candidates: List[str] = []

    for m in re.findall(r"[“\"'《](.+?)[”\"'》]", raw):
        c = m.strip()
        if c:
            candidates.append(c)

    for sep in ["=", "＝", "像", ":", "：", "·", "-", "—"]:
        if sep in raw:
            c = raw.split(sep)[-1].strip()
            if c:
                candidates.append(c)

    for token in re.split(r"[·•:：=＝\\-—（）()「」“”\"'《》\\s]+", raw):
        t = token.strip()
        if t:
            candidates.append(t)

    uniq: List[str] = []
    seen = set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            uniq.append(c)

    for c in uniq:
        if c in known_names:
            return c

    for name in known_names:
        if name and name in raw:
            return name

    return None


def infer_gender(text: str) -> Optional[str]:
    src = _norm_compact(text)
    if not src:
        return None

    male_hit = any(_norm_compact(t) in src for t in GENDER_HINTS["男"])
    female_hit = any(_norm_compact(t) in src for t in GENDER_HINTS["女"])
    if male_hit and not female_hit:
        return "男"
    if female_hit and not male_hit:
        return "女"
    return None


def build_voice_uid(record: Dict[str, Any], index: int) -> str:
    sheet_name = _get(record, "sheet_name") or "unknown_sheet"
    nickname = _get(record, "音色昵称")
    original_name = _get(record, "音色名称（原名）", "原名")
    name_part = nickname or original_name or f"voice_{index}"
    audio_file = os.path.basename(_get(record, "音色文件")) or "no_audio"

    raw = f"{sheet_name}__{name_part}__{audio_file}"
    raw = re.sub(r"\s+", "", raw)
    cleaned = re.sub(r"[^\w\-]+", "_", raw, flags=re.UNICODE)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or f"voice_{index}"


def parse_age_range(text: str) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """解析年龄区间和年龄桶。"""
    src = _s(text).strip()
    if not src:
        return None, None, None
    norm = _norm(src)

    if any(k in norm for k in ("儿童", "幼儿", "童声")):
        return 0, 12, "儿童"
    if any(k in norm for k in ("青少年", "少年")):
        return 13, 19, "青少年"
    if any(k in norm for k in ("中年",)):
        return 40, 59, "中年"
    if any(k in norm for k in ("老年",)):
        return 60, 90, "老年"
    if any(k in norm for k in ("青年",)):
        return 20, 39, "青年"

    m = re.search(r"(\d{1,2})\s*[-~到至]\s*(\d{1,2})", src)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        lo, hi = min(lo, hi), max(lo, hi)
        return lo, hi, age_bucket_from_range(lo, hi)

    m = re.search(r"(\d{1,2})\s*\+", src)
    if m:
        lo = int(m.group(1))
        hi = min(90, lo + 20)
        return lo, hi, age_bucket_from_range(lo, hi)

    m = re.search(r"(\d{1,2})\s*岁", src)
    if m:
        age = int(m.group(1))
        return age, age, age_bucket_from_range(age, age)

    nums = [int(x) for x in re.findall(r"\d{1,2}", src)]
    if len(nums) >= 2:
        lo, hi = min(nums[0], nums[1]), max(nums[0], nums[1])
        return lo, hi, age_bucket_from_range(lo, hi)
    if len(nums) == 1:
        age = nums[0]
        return age, age, age_bucket_from_range(age, age)

    return None, None, None


def age_bucket_from_range(lo: int, hi: int) -> str:
    mid = (lo + hi) / 2.0
    if mid <= 12:
        return "儿童"
    if mid <= 19:
        return "青少年"
    if mid <= 39:
        return "青年"
    if mid <= 59:
        return "中年"
    return "老年"


def age_compatibility(
    q_lo: Optional[int],
    q_hi: Optional[int],
    q_bucket: Optional[str],
    v_lo: Optional[int],
    v_hi: Optional[int],
    v_bucket: Optional[str],
) -> Tuple[float, str]:
    if q_bucket is None and q_lo is None:
        return 0.0, "角色未提供明确年龄"
    if v_bucket is None and v_lo is None:
        return -0.4, "音色年龄缺失"

    if q_lo is not None and q_hi is not None and v_lo is not None and v_hi is not None:
        if max(q_lo, v_lo) <= min(q_hi, v_hi):
            return 2.0, f"年龄区间重叠({q_lo}-{q_hi} vs {v_lo}-{v_hi}) +2.0"

    if q_bucket and v_bucket:
        if q_bucket == v_bucket:
            return 1.4, f"年龄段一致({q_bucket}) +1.4"
        try:
            q_idx = AGE_BUCKET_ORDER.index(q_bucket)
            v_idx = AGE_BUCKET_ORDER.index(v_bucket)
        except ValueError:
            return -0.5, f"年龄段差异({q_bucket} vs {v_bucket}) -0.5"
        if abs(q_idx - v_idx) == 1:
            return 0.4, f"年龄段相邻({q_bucket} vs {v_bucket}) +0.4"
        return -1.0, f"年龄段差异较大({q_bucket} vs {v_bucket}) -1.0"

    return 0.0, "年龄信息不足"


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        s = _s(item).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def extract_tokens(text: str, max_tokens: int = 80) -> List[str]:
    """轻量 token 提取（不依赖第三方分词）。"""
    src = _s(text).strip()
    if not src:
        return []

    pieces: List[str] = []
    for part in re.split(r"[，,、/|；;。！？!?：:\n\r\t（）()\[\]【】]+", src):
        p = part.strip().lower()
        if not p:
            continue
        pieces.append(p)
        for w in re.findall(r"[a-zA-Z]{2,}|[\u4e00-\u9fff]{2,12}|\d{2,}", p):
            pieces.append(w.lower())

    cleaned: List[str] = []
    for token in dedupe_keep_order(pieces):
        token = token.strip("-_. ")
        if not token:
            continue
        if token in STOP_TOKENS:
            continue
        if len(token) < 2 or len(token) > 16:
            continue
        cleaned.append(token)
        if len(cleaned) >= max_tokens:
            break
    return cleaned


def build_character_profile(name: str, description: str) -> Dict[str, Any]:
    merged = f"{_s(name)} {_s(description)}"
    compact = _norm_compact(merged)
    gender = infer_gender(merged)
    age_lo, age_hi, age_bucket = parse_age_range(merged)

    tokens = extract_tokens(merged)
    term_hits: List[str] = []
    for term in MATCH_TERMS:
        t = _norm_compact(term)
        if t and t in compact:
            term_hits.append(term)
    term_hits = dedupe_keep_order(term_hits)

    return {
        "name": _s(name).strip(),
        "description": _s(description).strip(),
        "compact": compact,
        "tokens": tokens,
        "terms": term_hits,
        "gender": gender,
        "age_lo": age_lo,
        "age_hi": age_hi,
        "age_bucket": age_bucket,
    }


def prepare_voice_bank(voice_bank: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    prepared: List[Dict[str, Any]] = []
    for idx, raw in enumerate(voice_bank, start=1):
        if not isinstance(raw, dict):
            continue
        rec = dict(raw)

        field_text_compact: Dict[str, str] = {}
        for field in PROFILE_FIELDS:
            field_text_compact[field] = _norm_compact(_get(rec, field))

        strong_text = "".join(field_text_compact.get(f, "") for f in STRONG_FIELDS)
        profile_text = "".join(field_text_compact.values())

        token_source = " ".join(_get(rec, f) for f in TOKEN_FIELDS)
        token_list = extract_tokens(token_source)
        token_set = set(token_list)

        age_lo, age_hi, age_bucket = parse_age_range(_get(rec, "音色年龄"))
        audio_path = _get(rec, "音色文件")
        audio_exists = bool(audio_path) and os.path.exists(audio_path)

        rec["_uid"] = build_voice_uid(rec, idx)
        rec["_field_text_compact"] = field_text_compact
        rec["_strong_text"] = strong_text
        rec["_profile_text"] = profile_text
        rec["_token_set"] = token_set
        rec["_age_lo"] = age_lo
        rec["_age_hi"] = age_hi
        rec["_age_bucket"] = age_bucket
        rec["_audio_exists"] = audio_exists
        rec["_rating"] = _safe_float(_get(rec, "音色评分"), default=0.0)
        prepared.append(rec)
    return prepared


def _pass_filters(
    record: Dict[str, Any],
    inferred_gender: Optional[str],
    only_usable: bool,
    min_rating: float,
    language: str,
    require_audio_exists: bool,
    strict_gender: bool,
) -> bool:
    lang_value = _get(record, "配音语言")
    if lang_value and language and _norm(language) not in _norm(lang_value):
        return False

    status = _get(record, "音色状态")
    if only_usable and "可用" not in status:
        return False

    rating = float(record.get("_rating", _safe_float(_get(record, "音色评分"), default=0.0)))
    if rating < min_rating:
        return False

    if require_audio_exists and not bool(record.get("_audio_exists")):
        return False

    if strict_gender and inferred_gender:
        voice_gender = _get(record, "声音性别")
        if not voice_gender:
            return False
        if inferred_gender not in voice_gender:
            return False

    return True


def score_one_voice(profile: Dict[str, Any], record: Dict[str, Any]) -> Tuple[float, List[str], List[str]]:
    score = 0.0
    reasons: List[str] = []
    hit_keywords: List[str] = []

    field_texts: Dict[str, str] = record.get("_field_text_compact", {})
    strong_text = _s(record.get("_strong_text", ""))
    profile_text = _s(record.get("_profile_text", ""))

    term_contribs: List[Tuple[float, str, str]] = []
    for term in profile.get("terms", []):
        term_norm = _norm_compact(term)
        if not term_norm:
            continue
        strong_hit_fields = [f for f in STRONG_FIELDS if term_norm in field_texts.get(f, "")]
        if strong_hit_fields:
            val = 2.2 + 0.2 * max(0, len(strong_hit_fields) - 1)
            term_contribs.append((val, term, f"关键词[{term}]命中强字段[{','.join(strong_hit_fields)}] +{val:.1f}"))
            continue
        if term_norm in profile_text:
            term_contribs.append((1.2, term, f"关键词[{term}]命中描述字段 +1.2"))

    for val, term, reason in sorted(term_contribs, key=lambda x: x[0], reverse=True)[:8]:
        score += val
        reasons.append(reason)
        hit_keywords.append(term)

    q_tokens = profile.get("tokens", [])
    voice_tokens: set[str] = record.get("_token_set", set())
    overlap = [t for t in q_tokens if t in voice_tokens]
    if overlap:
        overlap_bonus = min(3.2, 0.45 * len(overlap))
        score += overlap_bonus
        reasons.append(f"分词重合{len(overlap)}项 +{overlap_bonus:.2f}")
        hit_keywords.extend(overlap[:6])

    fuzzy_hits = 0
    for token in q_tokens:
        tok = _norm_compact(token)
        if len(tok) < 2:
            continue
        if tok in strong_text:
            fuzzy_hits += 2
        elif tok in profile_text:
            fuzzy_hits += 1
    if fuzzy_hits > 0:
        fuzzy_bonus = min(2.6, 0.18 * fuzzy_hits)
        score += fuzzy_bonus
        reasons.append(f"文本模糊命中 +{fuzzy_bonus:.2f}")

    age_bonus, age_reason = age_compatibility(
        profile.get("age_lo"),
        profile.get("age_hi"),
        profile.get("age_bucket"),
        record.get("_age_lo"),
        record.get("_age_hi"),
        record.get("_age_bucket"),
    )
    score += age_bonus
    reasons.append(age_reason)

    inferred_gender = profile.get("gender")
    if inferred_gender:
        voice_gender = _get(record, "声音性别")
        if inferred_gender in voice_gender:
            score += 0.7
            reasons.append(f"性别匹配({inferred_gender}) +0.7")
        else:
            score -= 1.2
            reasons.append(f"性别不匹配({inferred_gender} vs {voice_gender}) -1.2")

    if "可用" in _get(record, "音色状态"):
        score += 0.8
        reasons.append("音色状态=可用 +0.8")
    else:
        score -= 0.8
        reasons.append("音色状态!=可用 -0.8")

    rating = float(record.get("_rating", 0.0))
    rating_bonus = min(max(rating, 0.0), 100.0) / 100.0 * 1.5
    score += rating_bonus
    reasons.append(f"音色评分加权 +{rating_bonus:.2f} (评分={rating:.1f})")

    if bool(record.get("_audio_exists")):
        score += 0.8
        reasons.append("音色文件存在 +0.8")
    else:
        score -= 1.8
        reasons.append("音色文件不存在 -1.8")

    hit_keywords = dedupe_keep_order(hit_keywords)
    reasons = reasons[:12]
    return round(score, 4), hit_keywords[:12], reasons


def _collect_scored_candidates(
    character_profile: Dict[str, Any],
    voice_bank: Sequence[Dict[str, Any]],
    only_usable: bool,
    min_rating: float,
    language: str,
    require_audio_exists: bool,
    strict_gender: bool,
) -> List[Dict[str, Any]]:
    inferred_gender = character_profile.get("gender")
    candidates: List[Dict[str, Any]] = []

    for rec in voice_bank:
        if not _pass_filters(
            record=rec,
            inferred_gender=inferred_gender,
            only_usable=only_usable,
            min_rating=min_rating,
            language=language,
            require_audio_exists=require_audio_exists,
            strict_gender=strict_gender,
        ):
            continue

        score, hit_keywords, reasons = score_one_voice(character_profile, rec)
        candidates.append(
            {
                "voice_uid": _s(rec.get("_uid", "")),
                "音色昵称": _get(rec, "音色昵称"),
                "原名": _get(rec, "音色名称（原名）", "原名"),
                "音色文件": _get(rec, "音色文件"),
                "声音性别": _get(rec, "声音性别"),
                "音色年龄": _get(rec, "音色年龄"),
                "声音风格": _get(rec, "声音风格"),
                "描述标签": _get(rec, "描述标签"),
                "配音题材": _get(rec, "配音题材"),
                "情绪": _get(rec, "情绪"),
                "音色描述增强": _get(rec, "音色描述增强"),
                "音色评分": float(rec.get("_rating", 0.0)),
                "score": float(score),
                "rule_score": float(score),
                "hit_keywords": hit_keywords,
                "命中原因": reasons,
            }
        )

    candidates.sort(
        key=lambda x: (
            float(x.get("score", 0.0)),
            float(x.get("音色评分", 0.0)),
        ),
        reverse=True,
    )
    return candidates


def _clip_text(text: Any, max_len: int = 120) -> str:
    s = _s(text).strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def _build_llm_rerank_prompt(
    character_name: str,
    character_desc: str,
    candidates: Sequence[Dict[str, Any]],
) -> str:
    payload: List[Dict[str, Any]] = []
    for c in candidates:
        payload.append(
            {
                "voice_uid": _s(c.get("voice_uid", "")),
                "音色昵称": _clip_text(c.get("音色昵称", ""), 36),
                "声音性别": _clip_text(c.get("声音性别", ""), 12),
                "音色年龄": _clip_text(c.get("音色年龄", ""), 16),
                "声音风格": _clip_text(c.get("声音风格", ""), 80),
                "描述标签": _clip_text(c.get("描述标签", ""), 80),
                "配音题材": _clip_text(c.get("配音题材", ""), 48),
                "情绪": _clip_text(c.get("情绪", ""), 48),
                "音色描述增强": _clip_text(c.get("音色描述增强", ""), 120),
                "规则分数": float(c.get("rule_score", c.get("score", 0.0))),
            }
        )

    return f"""请为一个角色做中文配音音色匹配重排。

【角色名】
{_s(character_name)}

【角色描述】
{_s(character_desc)}

【候选音色列表（已过基础过滤）】
{json.dumps(payload, ensure_ascii=False, indent=2)}

请你基于“角色设定与音色语义一致性”重排候选。重点看：
1) 性别、年龄段、身份气质是否一致
2) 声音风格/描述标签/情绪与角色描述是否贴合
3) 是否能稳定支撑该角色在剧情中的常见表达

输出要求：只输出JSON对象，不要额外文字。
格式如下：
{{
  "ordered_voice_uids": ["uid1", "uid2", "uid3"],
  "reason_by_uid": {{
    "uid1": "一句话理由",
    "uid2": "一句话理由"
  }}
}}
"""


def rerank_candidates_with_llm(
    llm_client: Optional[Any],
    character_name: str,
    character_desc: str,
    candidates: Sequence[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    if llm_client is None or len(candidates) <= 1:
        return list(candidates)

    pool_size = min(
        len(candidates),
        LLM_MATCH_POOL_MAX,
        max(LLM_MATCH_POOL_MIN, int(top_k) * LLM_MATCH_POOL_MULTIPLIER),
    )
    if pool_size <= 1:
        return list(candidates)

    pool = [dict(c) for c in candidates[:pool_size]]
    tail = [dict(c) for c in candidates[pool_size:]]

    for c in pool:
        c["rule_score"] = float(c.get("score", 0.0))

    system_prompt = (
        "你是语音选角专家。你需要在给定候选中做语义匹配重排。"
        "禁止输出候选列表外的voice_uid；必须只返回JSON对象。"
    )
    user_prompt = _build_llm_rerank_prompt(character_name, character_desc, pool)

    parsed: Optional[Any] = None
    for attempt in range(LLM_MATCH_MAX_RETRIES + 1):
        try:
            raw = call_llm(llm_client, system_prompt, user_prompt, max_tokens=1200)
            parsed = parse_json_response(raw)
            if isinstance(parsed, dict):
                break
        except Exception:
            parsed = None
        if attempt < LLM_MATCH_MAX_RETRIES:
            time.sleep(0.4)

    if not isinstance(parsed, dict):
        return list(candidates)

    ordered = parsed.get("ordered_voice_uids")
    reason_by_uid = parsed.get("reason_by_uid", {})
    if not isinstance(ordered, list):
        return list(candidates)

    rank_map: Dict[str, int] = {}
    for idx, uid in enumerate(ordered):
        u = _s(uid).strip()
        if u and u not in rank_map:
            rank_map[u] = idx

    if not rank_map:
        return list(candidates)

    valid_uids = {_s(c.get("voice_uid", "")).strip() for c in pool}
    rank_map = {uid: rk for uid, rk in rank_map.items() if uid in valid_uids}
    if not rank_map:
        return list(candidates)

    for c in pool:
        uid = _s(c.get("voice_uid", "")).strip()
        if uid in rank_map:
            rk = rank_map[uid]
            # LLM 作为主判，规则分作为稳定先验；rank越靠前加分越高
            llm_bonus = max(0.0, 2.8 - 0.28 * float(rk))
            c["score"] = round(float(c.get("rule_score", 0.0)) + llm_bonus, 4)
            reason = _s(reason_by_uid.get(uid, "")).strip() if isinstance(reason_by_uid, dict) else ""
            msg = f"LLM重排优先级={rk + 1}, 加分+{llm_bonus:.2f}"
            if reason:
                msg += f", 理由: {reason}"
            c.setdefault("命中原因", []).append(msg)
        else:
            c["score"] = round(float(c.get("rule_score", 0.0)) - 0.05, 4)
            c.setdefault("命中原因", []).append("LLM未列入优先序，保留规则分")

    pool.sort(
        key=lambda x: (
            float(x.get("score", 0.0)),
            float(x.get("音色评分", 0.0)),
        ),
        reverse=True,
    )
    return pool + tail


def match_voices(
    character_desc: str,
    voice_bank: Sequence[Dict[str, Any]],
    top_k: int = 5,
    only_usable: bool = True,
    min_rating: float = 0.0,
    language: str = "中文",
    require_audio_exists: bool = True,
    character_name: str = "",
    llm_client: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """核心匹配函数：过滤 + 规则打分 + LLM语义重排 + Top-K。"""
    character_profile = build_character_profile(character_name, character_desc)
    candidates = _collect_scored_candidates(
        character_profile=character_profile,
        voice_bank=voice_bank,
        only_usable=only_usable,
        min_rating=min_rating,
        language=language,
        require_audio_exists=require_audio_exists,
        strict_gender=True,
    )

    # 若严格性别过滤后为空，则自动降级到不强制性别，避免空结果。
    if not candidates and character_profile.get("gender"):
        candidates = _collect_scored_candidates(
            character_profile=character_profile,
            voice_bank=voice_bank,
            only_usable=only_usable,
            min_rating=min_rating,
            language=language,
            require_audio_exists=require_audio_exists,
            strict_gender=False,
        )
        for row in candidates[: max(0, top_k)]:
            row.setdefault("命中原因", []).append("性别严格过滤无候选，已降级为软匹配")

    if candidates:
        candidates = rerank_candidates_with_llm(
            llm_client=llm_client,
            character_name=character_name,
            character_desc=character_desc,
            candidates=candidates,
            top_k=top_k,
        )

    return candidates[: max(0, int(top_k))]


def load_voice_bank(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"voice_bank文件不存在: {path}")

    if p.is_dir():
        return load_voice_bank_from_selected_dir(str(p))

    if p.suffix.lower() == ".csv":
        return load_voice_bank_from_csv_file(str(p))

    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return [x for x in data["data"] if isinstance(x, dict)]
    raise ValueError("voice_bank格式不合法，应为目录、CSV、JSON数组或含data数组的JSON对象")


def normalize_voice_record_from_selected(
    row: Dict[str, Any],
    base_voice_dir: str,
    default_rating: float = 80.0,
) -> Dict[str, Any]:
    rec = dict(row)
    raw_file = _s(rec.get("音色文件", "")).strip()
    file_name = os.path.basename(raw_file) if raw_file else ""
    if file_name:
        rec["音色文件"] = os.path.join(base_voice_dir, file_name)

    # selected-voice-info 缺失这些字段，补默认值避免被过滤掉
    rec.setdefault("音色状态", "可用")
    if not _s(rec.get("音色评分", "")).strip():
        rec["音色评分"] = default_rating

    # 兼容字段命名
    if not _s(rec.get("音色名称（原名）", "")).strip():
        rec["音色名称（原名）"] = _s(rec.get("标题", "")).strip() or _s(rec.get("音色昵称", "")).strip()

    # 确保有语言字段
    if not _s(rec.get("配音语言", "")).strip():
        rec["配音语言"] = "中文"
    return rec


def load_voice_bank_from_csv_file(csv_path: str) -> List[Dict[str, Any]]:
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV不存在: {csv_path}")

    # 当直接传 selected-voice-info.csv 时，默认音频目录为同级 voice-files
    voice_dir = str(csv_file.parent / "voice-files")
    rows: List[Dict[str, Any]] = []
    with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if isinstance(row, dict):
                rows.append(normalize_voice_record_from_selected(row, base_voice_dir=voice_dir))
    return rows


def load_voice_bank_from_selected_dir(folder: str) -> List[Dict[str, Any]]:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"音色库目录不存在: {folder}")

    csv_candidates = [
        root / "selected-voice-info.csv",
        root / "voice-info.csv",
    ]
    csv_path = None
    for p in csv_candidates:
        if p.exists():
            csv_path = p
            break
    if csv_path is None:
        # 最后回退：目录下任意 csv
        all_csv = sorted(root.glob("*.csv"))
        if all_csv:
            csv_path = all_csv[0]
    if csv_path is None:
        # 支持仅有 JSON 的重建音色库目录
        json_candidates = [
            root / "selected-voice-info.json",
            root / "voice-info.json",
        ]
        json_path = None
        for p in json_candidates:
            if p.exists():
                json_path = p
                break
        if json_path is None:
            all_json = sorted(root.glob("*.json"))
            if all_json:
                json_path = all_json[0]
        if json_path is not None:
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                rows = [x for x in data if isinstance(x, dict)]
                return [normalize_voice_record_from_selected(row, base_voice_dir=str(root / "voice-files")) for row in rows]
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                rows = [x for x in data["data"] if isinstance(x, dict)]
                return [normalize_voice_record_from_selected(row, base_voice_dir=str(root / "voice-files")) for row in rows]
            raise ValueError(f"JSON格式不合法: {json_path}")
        raise ValueError(f"目录 {folder} 下未找到可用CSV/JSON（至少需要 selected-voice-info.csv 或 selected-voice-info.json）")

    voice_dir = root / "voice-files"
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if isinstance(row, dict):
                rows.append(normalize_voice_record_from_selected(row, base_voice_dir=str(voice_dir)))
    return rows


def extract_character_desc(tts_ready_json: str, character_name: str) -> str:
    p = Path(tts_ready_json)
    if not p.exists():
        raise FileNotFoundError(f"tts_ready文件不存在: {tts_ready_json}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    characters = data.get("characters", [])
    for item in characters:
        if not isinstance(item, dict):
            continue
        if _get(item, "name") == character_name:
            return _get(item, "description")
    raise ValueError(f"未在 {tts_ready_json} 中找到角色: {character_name}")


def choose_candidate_with_diversity(
    candidates: Sequence[Dict[str, Any]],
    used_refs: set[str],
) -> Tuple[Optional[Dict[str, Any]], str]:
    for cand in candidates:
        ref = _s(cand.get("音色文件", "")).strip()
        if ref and ref not in used_refs:
            return cand, "desc_match_unique"
    if candidates:
        return candidates[0], "desc_match_reuse"
    return None, "desc_no_match"


def fill_ref_wav_for_tts_ready(
    tts_ready_path: str,
    voice_bank: Sequence[Dict[str, Any]],
    output_path: str = "",
    top_k: int = 6,
    only_usable: bool = True,
    min_rating: float = 0.0,
    language: str = "中文",
    require_audio_exists: bool = True,
    overwrite_existing_ref: bool = False,
    llm_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    回填逻辑:
      - 读取 tts_ready JSON
      - 对每个角色做 Top-K 匹配
      - 优先选择尚未被其它角色占用的候选，降低角色撞音
      - 最终写入 characters[].ref_wav
    """
    src_path = Path(tts_ready_path)
    if not src_path.exists():
        raise FileNotFoundError(f"tts_ready文件不存在: {tts_ready_path}")

    dst_path = Path(output_path) if output_path else src_path

    with src_path.open("r", encoding="utf-8") as f:
        tts_data = json.load(f)

    characters = tts_data.get("characters", [])
    if not isinstance(characters, list):
        raise ValueError("tts_ready JSON格式错误: characters 不是数组")

    updates: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []

    used_refs: set[str] = set()
    if not overwrite_existing_ref:
        for i, char in enumerate(characters, start=1):
            if not isinstance(char, dict):
                continue
            name = _get(char, "name") or f"character_{i}"
            existing_ref = _get(char, "ref_wav")
            if existing_ref:
                used_refs.add(existing_ref)
                updates.append(
                    {"name": name, "ref_wav": existing_ref, "score": 0.0, "source": "existing"}
                )

    for i, char in enumerate(characters, start=1):
        if not isinstance(char, dict):
            continue
        name = _get(char, "name") or f"character_{i}"
        existing_ref = _get(char, "ref_wav")

        if existing_ref and not overwrite_existing_ref:
            continue

        desc = _get(char, "description")
        query_text = desc if desc else name
        if not query_text:
            char["ref_wav"] = ""
            updates.append({"name": name, "ref_wav": "", "score": 0.0, "source": "no_description"})
            continue

        candidates = match_voices(
            character_desc=query_text,
            character_name=name,
            voice_bank=voice_bank,
            top_k=max(1, int(top_k)),
            only_usable=only_usable,
            min_rating=min_rating,
            language=language,
            require_audio_exists=require_audio_exists,
            llm_client=llm_client,
        )
        pending.append(
            {
                "index": i - 1,
                "name": name,
                "desc": desc,
                "candidates": candidates,
                "top_score": float(candidates[0]["score"]) if candidates else -9999.0,
            }
        )

    pending.sort(key=lambda x: x["top_score"], reverse=True)
    for item in pending:
        idx = int(item["index"])
        char = characters[idx]
        name = item["name"]
        candidates = item["candidates"]

        picked, source = choose_candidate_with_diversity(candidates, used_refs)
        if picked:
            ref_wav = _s(picked.get("音色文件", "")).strip()
            char["ref_wav"] = ref_wav
            if ref_wav:
                used_refs.add(ref_wav)
            updates.append(
                {
                    "name": name,
                    "ref_wav": ref_wav,
                    "score": float(picked.get("score", 0.0)),
                    "voice_uid": _s(picked.get("voice_uid", "")),
                    "source": source,
                    "top_candidates": [
                        {
                            "音色昵称": _s(c.get("音色昵称", "")),
                            "音色文件": _s(c.get("音色文件", "")),
                            "score": float(c.get("score", 0.0)),
                        }
                        for c in candidates[:3]
                    ],
                }
            )
        else:
            char["ref_wav"] = ""
            updates.append({"name": name, "ref_wav": "", "score": 0.0, "source": "desc_no_match"})

    name_to_ref: Dict[str, str] = {
        _get(c, "name"): _get(c, "ref_wav")
        for c in characters
        if isinstance(c, dict) and _get(c, "name") and _get(c, "ref_wav")
    }
    known_names = list(name_to_ref.keys())
    inherited_count = 0
    for i, char in enumerate(characters, start=1):
        if not isinstance(char, dict):
            continue
        if _get(char, "ref_wav"):
            continue
        name = _get(char, "name") or f"character_{i}"
        src_name = infer_source_name_from_alias(name, known_names)
        if src_name and name_to_ref.get(src_name):
            char["ref_wav"] = name_to_ref[src_name]
            inherited_count += 1
            updates.append(
                {
                    "name": name,
                    "ref_wav": char["ref_wav"],
                    "score": 0.0,
                    "source": f"alias_inherit:{src_name}",
                }
            )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as f:
        json.dump(tts_data, f, ensure_ascii=False, indent=2)

    assigned = len([u for u in updates if _s(u.get("ref_wav", "")).strip()])
    rematched = len([u for u in updates if _s(u.get("source", "")).startswith("desc_match")])
    kept_existing = len([u for u in updates if u.get("source") == "existing"])
    no_match = len([u for u in updates if u.get("source") == "desc_no_match"])

    return {
        "tts_ready_path": str(src_path),
        "output_path": str(dst_path),
        "total_characters": len(characters),
        "assigned_characters": assigned,
        "rematched_characters": rematched,
        "kept_existing_characters": kept_existing,
        "inherited_characters": inherited_count,
        "no_match_characters": no_match,
        "details": updates,
    }


def collect_json_files(input_dir: str, recursive: bool = True, pattern: str = "*.json") -> List[str]:
    if not input_dir:
        return []
    root = os.path.abspath(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    if recursive:
        search = os.path.join(root, "**", pattern)
        files = glob.glob(search, recursive=True)
    else:
        search = os.path.join(root, pattern)
        files = glob.glob(search, recursive=False)

    return sorted([p for p in files if os.path.isfile(p)])


def run_batch(
    tts_files: Sequence[str],
    voice_bank: Sequence[Dict[str, Any]],
    input_dir: str = "",
    output_dir: str = "",
    top_k: int = 6,
    only_usable: bool = True,
    min_rating: float = 0.0,
    language: str = "中文",
    require_audio_exists: bool = True,
    overwrite_existing_ref: bool = False,
    llm_client: Optional[Any] = None,
) -> Dict[str, Any]:
    if not tts_files:
        return {"ok": False, "error": "未找到待处理的tts_ready文件", "results": []}

    if llm_client is None:
        llm_client = create_llm_client()

    print(f"{'='*50}")
    print("Stage 4: 角色 ref_wav 回填")
    print(f"文件数: {len(tts_files)}")
    print(f"仅可用: {only_usable}, 最低评分: {min_rating}, 语言: {language}")
    print(f"要求音频存在: {require_audio_exists}, 重算已有ref: {overwrite_existing_ref}")
    print(f"匹配策略: {'LLM语义重排 + 规则兜底' if llm_client is not None else '规则匹配（LLM不可用，自动回退）'}")
    if input_dir:
        print(f"输入目录: {os.path.abspath(input_dir)}")
    if output_dir:
        print(f"输出目录: {os.path.abspath(output_dir)}")
    else:
        print("输出模式: 原地覆盖")
    print(f"{'='*50}")

    success = 0
    results: List[Dict[str, Any]] = []
    abs_input_dir = os.path.abspath(input_dir) if input_dir else ""

    for i, src in enumerate(tts_files, start=1):
        try:
            src_abs = os.path.abspath(src)
            if output_dir:
                if abs_input_dir and src_abs.startswith(abs_input_dir + os.sep):
                    rel = os.path.relpath(src_abs, abs_input_dir)
                else:
                    rel = os.path.basename(src_abs)
                dst = os.path.join(output_dir, rel)
            else:
                dst = src_abs

            print(f"[{i}/{len(tts_files)}] {src_abs}")
            res = fill_ref_wav_for_tts_ready(
                tts_ready_path=src_abs,
                output_path=dst,
                voice_bank=voice_bank,
                top_k=top_k,
                only_usable=only_usable,
                min_rating=min_rating,
                language=language,
                require_audio_exists=require_audio_exists,
                overwrite_existing_ref=overwrite_existing_ref,
                llm_client=llm_client,
            )
            success += 1
            results.append(res)
            print(
                f"  ✓ 角色: {res['assigned_characters']}/{res['total_characters']} "
                f"(重匹配 {res['rematched_characters']}, 继承 {res['inherited_characters']}, 未匹配 {res['no_match_characters']})"
            )
        except Exception as e:
            results.append({"ok": False, "tts_ready_path": src, "error": str(e)})
            print(f"  [ERROR] {e}")

    summary = {
        "ok": success == len(tts_files),
        "total_files": len(tts_files),
        "success_files": success,
        "failed_files": len(tts_files) - success,
        "results": results,
    }
    print(f"{'='*50}")
    print(f"Stage 4 完成: 成功 {success}/{len(tts_files)}")
    print(f"{'='*50}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage4: 角色 ref_wav 回填（支持批量目录）")
    parser.add_argument(
        "--voice_bank",
        type=str,
        default=os.getenv("SCENETTS_BENCH_VOICE_BANK", os.path.join(str(DATA_ROOT), "voicebank")),
        help="音色库路径（支持目录/CSV/JSON）",
    )
    parser.add_argument(
        "--tts_ready_json",
        action="append",
        default=[],
        help="单个 tts_ready JSON 路径（可重复传入多个）",
    )
    parser.add_argument("--input_dir", type=str, default="", help="批量模式输入目录（递归找JSON）")
    parser.add_argument("--output_dir", type=str, default="", help="批量模式输出目录；默认原地覆盖")
    parser.add_argument("--glob", type=str, default="*.json", help="批量扫描文件模式（默认 *.json）")
    parser.add_argument("--no_recursive", action="store_true", help="关闭递归扫描")

    parser.add_argument("--top_k", type=int, default=6, help="每个角色候选池大小（用于去重分配）")
    parser.add_argument("--min_rating", type=float, default=0.0, help="最低音色评分")
    parser.add_argument("--language", type=str, default="中文", help="配音语言过滤")

    parser.add_argument("--only_usable", action="store_true", default=True, help="仅保留可用音色")
    parser.add_argument("--no_only_usable", action="store_true", help="关闭仅可用过滤")
    parser.add_argument("--allow_missing_audio", action="store_true", help="允许匹配不存在的音色文件路径")
    parser.add_argument("--overwrite_existing_ref", action="store_true", help="重算已存在的ref_wav")
    parser.add_argument("--report_json", type=str, default="", help="将批处理报告保存为JSON")
    return parser


def resolve_tts_files(args: argparse.Namespace) -> List[str]:
    files = dedupe_keep_order(args.tts_ready_json)
    if files:
        return files

    if args.input_dir:
        return collect_json_files(
            input_dir=args.input_dir,
            recursive=not bool(args.no_recursive),
            pattern=args.glob,
        )

    if os.path.exists(DEFAULT_TTS_READY):
        return [DEFAULT_TTS_READY]
    return []


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    only_usable = args.only_usable and not args.no_only_usable
    require_audio_exists = not bool(args.allow_missing_audio)

    try:
        raw_voice_bank = load_voice_bank(args.voice_bank)
        voice_bank = prepare_voice_bank(raw_voice_bank)
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"加载音色库失败: {e}"}, ensure_ascii=False, indent=2))
        return

    tts_files = resolve_tts_files(args)
    if not tts_files:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "未找到待处理的tts_ready文件。请传 --tts_ready_json 或 --input_dir。",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    summary = run_batch(
        tts_files=tts_files,
        voice_bank=voice_bank,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        top_k=max(1, int(args.top_k)),
        only_usable=only_usable,
        min_rating=float(args.min_rating),
        language=args.language,
        require_audio_exists=require_audio_exists,
        overwrite_existing_ref=bool(args.overwrite_existing_ref),
    )

    if args.report_json:
        report_path = os.path.abspath(args.report_json)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    output = {
        "mode": "ref_wav_fill_batch" if len(tts_files) > 1 or args.input_dir else "ref_wav_fill_single",
        "only_usable": only_usable,
        "min_rating": float(args.min_rating),
        "language": args.language,
        "require_audio_exists": require_audio_exists,
        "overwrite_existing_ref": bool(args.overwrite_existing_ref),
        **summary,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
