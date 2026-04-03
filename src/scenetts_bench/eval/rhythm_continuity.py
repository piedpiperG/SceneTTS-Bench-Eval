from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from .base import BaseEvaluator, EvaluationRequest, EvaluationResult
from .common import iter_eval_samples, write_json
from scenetts_bench.eval.task4_pairing import iter_pair_indices, judge_pair_jump


SPECIAL_SPEED_TAG_RE = re.compile(r"\[(慢速|快速|放慢|放缓|急促|slow|fast)\]", re.IGNORECASE)
PUNCT_CHARS = """，。！？；：、“”‘’（）()[]【】《》,.!?;:'\"`~-_/\\|@#$%^&*+=<>"""
SEGMENT_PUNCT_CLEAN_RE = re.compile("[" + re.escape(PUNCT_CHARS) + "]")
DEFAULT_TASK4_ASR_URL = os.environ.get("SCENETTS_BENCH_TASK4_ASR_URL", "http://127.0.0.1:8226/asr/upload")
DEFAULT_TASK4_SPLIT_GAP_MS = 2000
DEFAULT_TASK4_LONG_UTTERANCE_MS = 3000

_SILERO_VAD_RUNTIME: Optional[Tuple[Any, Any]] = None
_SILERO_VAD_LOAD_ERROR: Optional[str] = None


def _load_audio_16k(path: str) -> np.ndarray:
    import librosa  # type: ignore

    wav, _ = librosa.load(path, sr=16000, mono=True)
    if wav is None or len(wav) == 0:
        return np.zeros((1,), dtype=np.float32)
    return wav.astype(np.float32)


def _load_audio_torchaudio_16k(path: str) -> np.ndarray:
    import torch
    import torchaudio

    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(sr, 16000)(wav)
    wav = wav.squeeze(0)
    if wav.numel() == 0:
        return np.zeros((1,), dtype=np.float32)
    return wav.detach().cpu().numpy().astype(np.float32)


def _clean_char_count(text: str) -> int:
    t = str(text or "")
    t = re.sub(r"[\s\u3000]+", "", t)
    t = SEGMENT_PUNCT_CLEAN_RE.sub("", t)
    return len(t)


def _clean_word_count(text: str) -> int:
    t = str(text or "")
    t = SEGMENT_PUNCT_CLEAN_RE.sub(" ", t)
    parts = [part for part in re.split(r"\s+", t.strip()) if part]
    return len(parts)


def _resolve_rate_language(script_json: str, audio_dir: str, requested: str = "") -> str:
    raw = str(requested or "").strip().lower()
    if raw in {"zh", "en"}:
        return raw
    joined = f"{script_json} {audio_dir}".lower()
    if "/zh/" in joined or "\\zh\\" in joined:
        return "zh"
    if "/en/" in joined or "\\en\\" in joined:
        return "en"
    return "zh"


def _count_rate_units(text: str, data_language: str) -> int:
    if str(data_language or "").strip().lower() == "en":
        return _clean_word_count(text)
    return _clean_char_count(text)


def _has_special_speed_tag(text: str) -> bool:
    return SPECIAL_SPEED_TAG_RE.search(str(text or "")) is not None


def _compute_energy_vad_duration(
    wav: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
) -> float:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0

    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))
    if arr.size < frame_len:
        rms = float(np.sqrt(np.mean(np.square(arr))) + 1e-8)
        return float(arr.size) / float(sr) if rms >= 0.003 else 0.0

    n_frames = 1 + (arr.size - frame_len) // hop_len
    if n_frames <= 0:
        return 0.0
    frames = np.lib.stride_tricks.as_strided(
        arr,
        shape=(n_frames, frame_len),
        strides=(arr.strides[0] * hop_len, arr.strides[0]),
        writeable=False,
    )
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-8)
    global_rms = float(np.sqrt(np.mean(np.square(arr))) + 1e-8)
    p20 = float(np.percentile(rms, 20))
    threshold = max(0.003, p20 * 2.5, global_rms * 0.12)
    voiced = rms >= threshold
    if not np.any(voiced):
        return 0.0
    return float(np.sum(voiced)) * (float(hop_len) / float(sr))


def _analyze_energy_vad(
    wav: np.ndarray,
    sr: int = 16000,
    frame_ms: float = 30.0,
    hop_ms: float = 10.0,
    pause_min_ms: float = 120.0,
) -> Dict[str, float]:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    total_duration = float(arr.size) / float(sr) if arr.size > 0 else 0.0
    if arr.size == 0:
        return {
            "active_duration": 0.0,
            "silence_duration": 0.0,
            "silence_ratio": 0.0,
            "pause_count": 0.0,
            "max_pause_sec": 0.0,
            "mean_pause_sec": 0.0,
        }

    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))
    if arr.size < frame_len:
        rms = float(np.sqrt(np.mean(np.square(arr))) + 1e-8)
        active_duration = total_duration if rms >= 0.003 else 0.0
        silence_duration = max(total_duration - active_duration, 0.0)
        silence_ratio = silence_duration / max(total_duration, 1e-6)
        return {
            "active_duration": active_duration,
            "silence_duration": silence_duration,
            "silence_ratio": silence_ratio,
            "pause_count": 1.0 if silence_duration >= (pause_min_ms / 1000.0) else 0.0,
            "max_pause_sec": silence_duration,
            "mean_pause_sec": silence_duration,
        }

    n_frames = 1 + (arr.size - frame_len) // hop_len
    if n_frames <= 0:
        return {
            "active_duration": 0.0,
            "silence_duration": total_duration,
            "silence_ratio": 1.0 if total_duration > 0 else 0.0,
            "pause_count": 0.0,
            "max_pause_sec": total_duration,
            "mean_pause_sec": total_duration,
        }
    frames = np.lib.stride_tricks.as_strided(
        arr,
        shape=(n_frames, frame_len),
        strides=(arr.strides[0] * hop_len, arr.strides[0]),
        writeable=False,
    )
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-8)
    global_rms = float(np.sqrt(np.mean(np.square(arr))) + 1e-8)
    p20 = float(np.percentile(rms, 20))
    threshold = max(0.003, p20 * 2.5, global_rms * 0.12)
    voiced = rms >= threshold
    active_duration = float(np.sum(voiced)) * (float(hop_len) / float(sr))
    silence_duration = max(total_duration - active_duration, 0.0)
    silence_ratio = silence_duration / max(total_duration, 1e-6)

    pause_lengths: List[float] = []
    run = 0
    for flag in voiced.tolist():
        if flag:
            if run > 0:
                pause_sec = float(run * hop_len) / float(sr)
                if pause_sec >= (pause_min_ms / 1000.0):
                    pause_lengths.append(pause_sec)
                run = 0
            continue
        run += 1
    if run > 0:
        pause_sec = float(run * hop_len) / float(sr)
        if pause_sec >= (pause_min_ms / 1000.0):
            pause_lengths.append(pause_sec)

    return {
        "active_duration": active_duration,
        "silence_duration": silence_duration,
        "silence_ratio": silence_ratio,
        "pause_count": float(len(pause_lengths)),
        "max_pause_sec": max(pause_lengths) if pause_lengths else 0.0,
        "mean_pause_sec": (sum(pause_lengths) / len(pause_lengths)) if pause_lengths else 0.0,
    }


def _summarize_vad_segments(
    segments: List[Tuple[float, float]],
    *,
    total_duration: float,
    pause_min_sec: float,
) -> Dict[str, float]:
    total_duration = max(float(total_duration), 0.0)
    cleaned = sorted(
        [(max(0.0, float(start)), min(total_duration, float(end))) for start, end in segments if float(end) > float(start)],
        key=lambda x: x[0],
    )
    if not cleaned:
        silence_duration = total_duration
        return {
            "active_duration": 0.0,
            "silence_duration": silence_duration,
            "silence_ratio": (silence_duration / max(total_duration, 1e-6)) if total_duration > 0 else 0.0,
            "pause_count": 0.0,
            "max_pause_sec": silence_duration,
            "mean_pause_sec": silence_duration,
        }

    active_duration = sum(end - start for start, end in cleaned)
    silence_runs: List[float] = []

    first_gap = cleaned[0][0]
    if first_gap >= pause_min_sec:
        silence_runs.append(first_gap)
    for (_, prev_end), (cur_start, _) in zip(cleaned, cleaned[1:]):
        gap = max(cur_start - prev_end, 0.0)
        if gap >= pause_min_sec:
            silence_runs.append(gap)
    last_gap = max(total_duration - cleaned[-1][1], 0.0)
    if last_gap >= pause_min_sec:
        silence_runs.append(last_gap)

    silence_duration = max(total_duration - active_duration, 0.0)
    return {
        "active_duration": active_duration,
        "silence_duration": silence_duration,
        "silence_ratio": silence_duration / max(total_duration, 1e-6) if total_duration > 0 else 0.0,
        "pause_count": float(len(silence_runs)),
        "max_pause_sec": max(silence_runs) if silence_runs else 0.0,
        "mean_pause_sec": (sum(silence_runs) / len(silence_runs)) if silence_runs else 0.0,
    }


def _candidate_silero_repo_dirs() -> List[Path]:
    candidates: List[Path] = []
    raw = os.environ.get("SILERO_VAD_REPO", "").strip()
    if raw:
        candidates.append(Path(raw))
    candidates.extend(
        [
            Path.home() / ".cache" / "torch" / "hub" / "snakers4_silero-vad_master",
        ]
    )
    deduped: List[Path] = []
    seen = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def _load_silero_vad_runtime() -> Tuple[Any, Any]:
    global _SILERO_VAD_RUNTIME, _SILERO_VAD_LOAD_ERROR
    if _SILERO_VAD_RUNTIME is not None:
        return _SILERO_VAD_RUNTIME
    if _SILERO_VAD_LOAD_ERROR is not None:
        raise RuntimeError(_SILERO_VAD_LOAD_ERROR)

    import torch

    last_error = "silero_vad_repo_not_found"
    for repo in _candidate_silero_repo_dirs():
        if not repo.exists():
            continue
        try:
            runtime = torch.hub.load(
                repo_or_dir=str(repo),
                model="silero_vad",
                source="local",
                force_reload=False,
                trust_repo=True,
            )
            _SILERO_VAD_RUNTIME = runtime
            return runtime
        except Exception as exc:  # pragma: no cover - env dependent
            last_error = f"{repo}: {exc}"
    _SILERO_VAD_LOAD_ERROR = last_error
    raise RuntimeError(last_error)


def _analyze_silero_vad(
    audio_path: str,
    *,
    pause_min_ms: float = 120.0,
    threshold: float = 0.5,
    min_silence_duration_ms: float = 120.0,
) -> Dict[str, float]:
    wav = _load_audio_torchaudio_16k(audio_path)
    total_duration = float(len(wav)) / 16000.0 if len(wav) > 0 else 0.0
    model, utils = _load_silero_vad_runtime()
    get_speech_timestamps = utils[0]
    speech = get_speech_timestamps(
        wav,
        model,
        sampling_rate=16000,
        threshold=float(threshold),
        min_silence_duration_ms=int(min_silence_duration_ms),
    )
    segments = [
        (float(seg.get("start", 0)) / 16000.0, float(seg.get("end", 0)) / 16000.0)
        for seg in speech
        if isinstance(seg, dict)
    ]
    return _summarize_vad_segments(
        segments,
        total_duration=total_duration,
        pause_min_sec=float(pause_min_ms) / 1000.0,
    )


def _normalize_asr_utterances(raw: Any) -> List[str]:
    texts: List[str] = []
    if not isinstance(raw, list):
        return texts
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if text:
            texts.append(text)
    return texts


def _call_task4_asr_text(
    audio_path: str,
    asr_url: str,
    split_gap_ms: int,
    long_utterance_ms: int,
) -> tuple[str, str]:
    try:
        with open(audio_path, "rb") as f:
            files = {"file": (Path(audio_path).name, f, "audio/wav")}
            data = {
                "split_gap_ms": str(int(split_gap_ms)),
                "long_utterance_ms": str(int(long_utterance_ms)),
            }
            with requests.Session() as session:
                session.trust_env = False
                resp = session.post(asr_url, files=files, data=data, timeout=90)
        if resp.status_code != 200:
            return "", f"HTTP {resp.status_code}"
        body = resp.json()
        texts = _normalize_asr_utterances(body.get("utterances") or body.get("sentences"))
        if not texts:
            text = str(body.get("text", "")).strip()
            if text:
                return text, ""
            return "", "empty_utterances"
        merged = "".join(texts) if any("\u4e00" <= ch <= "\u9fff" for ch in "".join(texts)) else " ".join(texts)
        return merged.strip(), ""
    except Exception as exc:  # pragma: no cover - network/env dependent
        return "", str(exc)


def _normalize_cmp_text(text: str) -> str:
    t = str(text or "")
    t = re.sub(r"[\s\u3000]+", "", t)
    t = SEGMENT_PUNCT_CLEAN_RE.sub("", t)
    return t.lower()


def _text_match_ratio(a: str, b: str) -> float:
    aa = _normalize_cmp_text(a)
    bb = _normalize_cmp_text(b)
    if not aa and not bb:
        return 1.0
    if not aa or not bb:
        return 0.0
    return float(SequenceMatcher(None, aa, bb).ratio())


def _resolve_task4_cache_dir(audio_dir: str, options: Dict[str, Any]) -> Path:
    raw = str(options.get("task4_cache_dir", "") or "").strip()
    if raw:
        return Path(raw)
    return Path(audio_dir) / ".task4_cache"


def _task4_cache_key(
    audio_path: str,
    *,
    asr_url: str,
    split_gap_ms: int,
    long_utterance_ms: int,
    vad_backend: str,
) -> str:
    p = Path(audio_path)
    stat = p.stat()
    payload = "|".join(
        [
            str(p.resolve()),
            str(stat.st_mtime_ns),
            str(stat.st_size),
            asr_url,
            str(split_gap_ms),
            str(long_utterance_ms),
            vad_backend,
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _load_task4_cached_features(cache_path: Path) -> Optional[Dict[str, Any]]:
    if not cache_path.is_file():
        return None
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _save_task4_cached_features(cache_path: Path, payload: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def _resolve_vad_backend(requested: str) -> str:
    backend = str(requested or "").strip().lower() or "auto"
    if backend in {"silero"}:
        return "silero"
    return "energy"


class NarrativeNaturalnessEvaluator(BaseEvaluator):
    evaluator_name = "narrative_naturalness"

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        task = str(request.task or "").strip().lower()
        if task != "rhythm_continuity":
            raise ValueError(f"unsupported narrative task: {request.task}")
        return self._run_rhythm_continuity(request)

    def _run_rhythm_continuity(self, request: EvaluationRequest) -> EvaluationResult:
        script_json = str(request.input_paths["script"])
        audio_dir = str(request.input_paths["audio_dir"])
        out_json = str(request.output_paths["out_json"])
        detail_json = str(request.output_paths.get("out_detail_json") or (str(Path(out_json).with_suffix("")) + ".details.json"))
        pair_detail_json = str(request.output_paths.get("out_pair_json") or (str(Path(out_json).with_suffix("")) + ".details.pairs.json"))
        options = request.options or {}

        ratio_threshold = float(options.get("task4_ratio_threshold", 1.5))
        min_segment_duration = float(options.get("task4_min_segment_duration", 0.20))
        min_segment_chars = int(options.get("task4_min_segment_chars", 4))
        compare_scope = str(options.get("task4_compare_scope", "all_pairs")).strip().lower() or "all_pairs"
        detector_profile = str(options.get("task4_detector_profile", "legacy")).strip().lower() or "legacy"
        metric_aggregation = str(options.get("task4_metric_aggregation", "group")).strip().lower() or "group"
        vad_backend = str(options.get("task4_vad_backend", "auto")).strip().lower() or "auto"
        resolved_vad_backend = _resolve_vad_backend(vad_backend)
        rate_language = _resolve_rate_language(
            script_json=script_json,
            audio_dir=audio_dir,
            requested=str(options.get("data_language", "") or ""),
        )
        asr_url = str(options.get("task4_asr_url", DEFAULT_TASK4_ASR_URL)).strip() or DEFAULT_TASK4_ASR_URL
        split_gap_ms = int(options.get("task4_split_gap_ms", DEFAULT_TASK4_SPLIT_GAP_MS))
        long_utterance_ms = int(options.get("task4_long_utterance_ms", DEFAULT_TASK4_LONG_UTTERANCE_MS))
        cache_dir = _resolve_task4_cache_dir(audio_dir, options)

        samples = iter_eval_samples(script_json, audio_dir)
        unit_samples = [s for s in samples if bool(s.item.get("task4"))]

        line_details: List[Dict[str, Any]] = []
        jump_details: List[Dict[str, Any]] = []
        role_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"pairs": 0, "jumps": 0})
        total_pairs = 0
        total_jumps = 0
        total_groups = 0
        jumped_groups = 0
        units_evaluated = 0
        asr_failures = 0
        groups: Dict[str, List[Any]] = defaultdict(list)
        for sample in unit_samples:
            group_id = str(sample.item.get("task4_group_id") or "").strip()
            if not group_id:
                continue
            groups[group_id].append(sample)

        for group_id, group_samples in groups.items():
            group_samples.sort(
                key=lambda s: (
                    int(s.item.get("task4_group_order") or 10**9),
                    int(s.line_id) if str(s.line_id).isdigit() else 10**9,
                )
            )
            if len(group_samples) < 2:
                continue

            group_line_ids: List[str] = []
            valid_group_rows: List[Dict[str, Any]] = []

            for sample in group_samples:
                cache_key = _task4_cache_key(
                    sample.audio_path,
                    asr_url=asr_url,
                    split_gap_ms=split_gap_ms,
                    long_utterance_ms=long_utterance_ms,
                    vad_backend=resolved_vad_backend,
                )
                cache_path = cache_dir / f"{cache_key}.json"
                cached = _load_task4_cached_features(cache_path)
                if cached is None:
                    wav = _load_audio_16k(sample.audio_path)
                    duration_sec = max(float(len(wav)) / 16000.0, 1e-6)
                    recognized_text, asr_error = _call_task4_asr_text(
                        sample.audio_path,
                        asr_url=asr_url,
                        split_gap_ms=split_gap_ms,
                        long_utterance_ms=long_utterance_ms,
                    )
                    if resolved_vad_backend == "silero":
                        vad_stats = _analyze_silero_vad(sample.audio_path)
                    else:
                        vad_stats = _analyze_energy_vad(wav, sr=16000)
                    cached = {
                        "audio_path": sample.audio_path,
                        "duration_sec": duration_sec,
                        "vad_backend": resolved_vad_backend,
                        "recognized_text": recognized_text,
                        "asr_error": asr_error,
                        "active_duration": float(vad_stats["active_duration"]),
                        "silence_duration": float(vad_stats["silence_duration"]),
                        "silence_ratio": float(vad_stats["silence_ratio"]),
                        "pause_count": int(vad_stats["pause_count"]),
                        "max_pause_sec": float(vad_stats["max_pause_sec"]),
                        "mean_pause_sec": float(vad_stats["mean_pause_sec"]),
                    }
                    _save_task4_cached_features(cache_path, cached)

                duration_sec = max(float(cached.get("duration_sec", 0.0)), 1e-6)
                source_text = str(sample.item.get("text") or sample.item.get("target_text") or sample.text or "").strip()
                recognized_text = str(cached.get("recognized_text", "") or "").strip()
                asr_error = str(cached.get("asr_error", "") or "").strip()
                if asr_error:
                    asr_failures += 1
                match_ratio = _text_match_ratio(source_text, recognized_text)
                rate_unit_count_tts = _count_rate_units(source_text, rate_language)
                rate_unit_count_asr = _count_rate_units(recognized_text, rate_language)
                if recognized_text and rate_unit_count_asr > 0:
                    final_text = recognized_text
                    rate_unit_count = rate_unit_count_asr
                    char_count_source = "asr"
                else:
                    final_text = source_text
                    rate_unit_count = rate_unit_count_tts
                    char_count_source = "tts_fallback"
                active_duration = float(cached.get("active_duration", 0.0))
                if active_duration < min_segment_duration or rate_unit_count < min_segment_chars:
                    continue
                speech_rate = float(rate_unit_count) / max(active_duration, 1e-6)
                units_evaluated += 1
                group_line_ids.append(sample.line_id)
                row = {
                    "line_id": sample.line_id,
                    "unit_id": sample.line_id,
                    "task4_group_id": group_id,
                    "task4_group_order": int(sample.item.get("task4_group_order") or 0),
                    "task4_group_size": int(sample.item.get("task4_group_size") or len(group_samples)),
                    "role": sample.role,
                    "text": final_text,
                    "recognized_text": recognized_text or None,
                    "aligned_tts_text": source_text,
                    "source_unit_text": source_text,
                    "audio_path": sample.audio_path,
                    "segment_index": int(sample.item.get("task4_group_order") or 0),
                    "segment_count": int(sample.item.get("task4_group_size") or len(group_samples)),
                    "segment_start_sec": 0.0,
                    "segment_end_sec": round(duration_sec, 6),
                    "active_duration_sec": round(active_duration, 6),
                    "silence_duration_sec": round(float(cached.get("silence_duration", 0.0)), 6),
                    "silence_ratio": round(float(cached.get("silence_ratio", 0.0)), 6),
                    "pause_count": int(cached.get("pause_count", 0)),
                    "max_pause_sec": round(float(cached.get("max_pause_sec", 0.0)), 6),
                    "mean_pause_sec": round(float(cached.get("mean_pause_sec", 0.0)), 6),
                    "char_count": rate_unit_count,
                    "char_count_tts": rate_unit_count_tts,
                    "char_count_asr": rate_unit_count_asr if recognized_text else None,
                    "char_count_source": char_count_source,
                    "rate_unit": "word" if rate_language == "en" else "char",
                    "rate_language": rate_language,
                    "text_match_ratio": round(match_ratio, 6),
                    "speech_rate": round(speech_rate, 6),
                    "has_speed_tag": _has_special_speed_tag(source_text),
                    "alignment_source": (
                        f"vad_{resolved_vad_backend}_asr_text"
                        if char_count_source == "asr"
                        else f"vad_{resolved_vad_backend}_tts_fallback"
                    ),
                    "alignment_score": None,
                    "recognized_chunk_start_sec": None,
                    "recognized_chunk_end_sec": None,
                    "asr_error": asr_error,
                }
                line_details.append(row)
                valid_group_rows.append(row)

            if len(valid_group_rows) < 2:
                continue

            total_groups += 1
            group_has_jump = False

            for i, j in iter_pair_indices(len(valid_group_rows), compare_scope):
                prev = valid_group_rows[i]
                cur = valid_group_rows[j]
                prev_duration = float(prev["active_duration_sec"])
                cur_duration = float(cur["active_duration_sec"])
                prev_chars = int(prev["char_count"])
                cur_chars = int(cur["char_count"])
                prev_sr = float(prev["speech_rate"])
                cur_sr = float(cur["speech_rate"])
                if prev_sr <= 1e-9 or cur_sr <= 1e-9:
                    continue
                ratio = max(prev_sr, cur_sr) / max(min(prev_sr, cur_sr), 1e-9)
                silence_gap = abs(float(prev.get("silence_ratio", 0.0)) - float(cur.get("silence_ratio", 0.0)))
                prev_max_pause = max(float(prev.get("max_pause_sec", 0.0)), 0.05)
                cur_max_pause = max(float(cur.get("max_pause_sec", 0.0)), 0.05)
                max_pause_ratio = max(prev_max_pause, cur_max_pause) / max(min(prev_max_pause, cur_max_pause), 0.05)
                tagged = bool(_has_special_speed_tag(prev["text"]) or _has_special_speed_tag(cur["text"]))
                if detector_profile == "legacy":
                    is_jump = (not tagged) and (ratio > ratio_threshold)
                else:
                    is_jump = (not tagged) and judge_pair_jump(
                        rate_ratio=ratio,
                        silence_gap=silence_gap,
                        max_pause_ratio=max_pause_ratio,
                        detector_profile=detector_profile,
                        rate_threshold=ratio_threshold,
                    )
                total_pairs += 1
                role_counts[cur["role"]]["pairs"] += 1
                if is_jump:
                    total_jumps += 1
                    role_counts[cur["role"]]["jumps"] += 1
                    group_has_jump = True
                jump_details.append(
                    {
                        "role": cur["role"],
                        "unit_id": group_id,
                        "task4_group_id": group_id,
                        "line_id_prev": prev["line_id"],
                        "line_id_cur": cur["line_id"],
                        "group_order_prev": prev["task4_group_order"],
                        "group_order_cur": cur["task4_group_order"],
                        "text_prev": prev["text"],
                        "text_cur": cur["text"],
                        "recognized_text_prev": prev["recognized_text"],
                        "recognized_text_cur": cur["recognized_text"],
                        "char_count_prev": prev_chars,
                        "char_count_cur": cur_chars,
                        "char_count_source_prev": prev.get("char_count_source"),
                        "char_count_source_cur": cur.get("char_count_source"),
                        "text_match_ratio_prev": prev.get("text_match_ratio"),
                        "text_match_ratio_cur": cur.get("text_match_ratio"),
                        "active_duration_prev": round(prev_duration, 6),
                        "active_duration_cur": round(cur_duration, 6),
                        "speech_rate_prev": round(prev_sr, 6),
                        "speech_rate_cur": round(cur_sr, 6),
                        "ratio": round(ratio, 6),
                        "silence_ratio_prev": round(float(prev.get("silence_ratio", 0.0)), 6),
                        "silence_ratio_cur": round(float(cur.get("silence_ratio", 0.0)), 6),
                        "silence_gap": round(silence_gap, 6),
                        "max_pause_prev": round(float(prev.get("max_pause_sec", 0.0)), 6),
                        "max_pause_cur": round(float(cur.get("max_pause_sec", 0.0)), 6),
                        "max_pause_ratio": round(max_pause_ratio, 6),
                        "pause_count_prev": int(prev.get("pause_count", 0)),
                        "pause_count_cur": int(cur.get("pause_count", 0)),
                        "compare_scope": compare_scope,
                        "detector_profile": detector_profile,
                        "has_speed_tag": tagged,
                        "rhythm_jump": is_jump,
                    }
                )

            if group_has_jump:
                jumped_groups += 1

        role_metrics = [
            {
                "role": role,
                "pairs": data["pairs"],
                "rhythm_jump_count": data["jumps"],
                "rhythm_jump_rate": (data["jumps"] / data["pairs"]) if data["pairs"] > 0 else None,
            }
            for role, data in sorted(role_counts.items())
        ]

        adjacent_pair_jump_rate = (total_jumps / total_pairs) if total_pairs > 0 else None
        group_jump_rate = (jumped_groups / total_groups) if total_groups > 0 else None
        if metric_aggregation in {"adjacent", "adjacent_pair", "pair"}:
            final_metric = adjacent_pair_jump_rate
        else:
            final_metric = group_jump_rate

        summary: Dict[str, Any] = {
            "task": "rhythm_continuity",
            "script_json": script_json,
            "audio_dir": audio_dir,
            "rate_language": rate_language,
            "samples": len(unit_samples),
            "units_evaluated": units_evaluated,
            "ratio_threshold": ratio_threshold,
            "min_segment_duration": min_segment_duration,
            "min_segment_chars": min_segment_chars,
            "task4_mode": "monologue_grouped_vad_asr_text",
            "compare_scope": compare_scope,
            "detector_profile": detector_profile,
            "metric_aggregation": metric_aggregation,
            "vad_backend_requested": vad_backend,
            "vad_backend": resolved_vad_backend,
            "asr_url": asr_url,
            "split_gap_ms": split_gap_ms,
            "long_utterance_ms": long_utterance_ms,
            "cache_dir": str(cache_dir),
            "asr_failure_units": asr_failures,
            "total_groups": total_groups,
            "jumped_groups": jumped_groups,
            "group_jump_rate": group_jump_rate,
            "total_pairs": total_pairs,
            "rhythm_jump_count": total_jumps,
            "adjacent_pair_jump_rate": adjacent_pair_jump_rate,
            "rhythm_jump_rate": final_metric,
            "role_metrics": role_metrics,
            "line_detail_json": detail_json,
            "pair_detail_json": pair_detail_json,
        }

        write_json(out_json, summary)
        write_json(detail_json, line_details)
        write_json(pair_detail_json, jump_details)

        return EvaluationResult(
            evaluator=self.evaluator_name,
            task="rhythm_continuity",
            outputs={
                "out_json": out_json,
                "out_detail_json": detail_json,
                "out_pair_json": pair_detail_json,
            },
            metrics={"rhythm_jump_rate": summary["rhythm_jump_rate"]},
            summary=summary,
        )
