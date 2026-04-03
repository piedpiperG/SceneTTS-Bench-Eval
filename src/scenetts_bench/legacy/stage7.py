#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 7 (v2) — Cluster-based Timbre Jump Detection
====================================================
Key changes vs original stage7:
  A) Detect jumps as "departures from the role's dominant timbre cluster"
     instead of "low similarity with adjacent sentence".
  B) Quality gating: exclude short / silent / noisy utterances from
     cluster estimation and jump triggering.
  C) Global sim (sim_to_centroid) is a *gate*, not just a ranking signal.
  D) Positive samples are selected from the dominant cluster, closest
     to centroid, with a exclusion window around the candidate.

Requires: numpy, scikit-learn (for HDBSCAN / KMeans fallback).
Optional: matplotlib (for plots), librosa / soundfile (for quality gating).
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

try:
    from sklearn.cluster import KMeans
    HAS_KMEANS = True
except ImportError:
    HAS_KMEANS = False

from scenetts_bench.paths import BENCHMARK_OUTPUT_ROOT

# ─── Defaults ──────────────────────────────────────────────────────────────────
ISCOT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SIM_ROOT = os.path.join(str(BENCHMARK_OUTPUT_ROOT), "test")
DEFAULT_OUT_ROOT = os.path.join(str(BENCHMARK_OUTPUT_ROOT), "test", "jump_review")

# Quality gating
DEFAULT_MIN_DURATION_SEC = 1.2        # ignore utterances shorter than this
DEFAULT_MIN_ENERGY_RMS = 0.005        # ignore near-silent utterances
DEFAULT_MAX_SILENCE_RATIO = 0.80      # ignore if >80% is silence (by simple energy threshold)
SILENCE_ENERGY_THRESHOLD = 0.01       # frame-level RMS threshold for silence detection
DEFAULT_EXTREME_SHORT_SEC = 0.35      # too short, treated as BAD_AUDIO
DEFAULT_SHORT_RMS_MIN = 0.01          # short utterance minimum RMS
DEFAULT_SHORT_MAX_SILENCE = 0.60      # short utterance maximum silence ratio
DEFAULT_BAD_AUDIO_HIGH_OVERRIDE = True  # BAD_AUDIO can be included only as HIGH when crossing high threshold
MIN_SHORT_EFFECTIVE_FRAMES = 4        # for very short utterances, bypass regular silence hard-gate

# Cluster-based detection
DEFAULT_CENTROID_HIGH = 0.72          # sim_to_centroid below this → HIGH candidate
DEFAULT_CENTROID_MED = 0.78           # sim_to_centroid below this → MED candidate
DEFAULT_THRESHOLD_MODE = "adaptive"   # "adaptive" (mu-sigma) or "fixed"
DEFAULT_SIGMA_HIGH = 3.0              # adaptive: high = mu - sigma_high * sigma
DEFAULT_SIGMA_MED = 2.0               # adaptive: med  = mu - sigma_med  * sigma
DEFAULT_LOCAL_SUPPORT_HIGH = 0.65     # sim_prev or sim_context below this strengthens HIGH
DEFAULT_LOCAL_SUPPORT_MED = 0.72      # sim_prev or sim_context below this strengthens MED
DEFAULT_CLUSTER_MIN_SIZE = 5          # HDBSCAN min_cluster_size
DEFAULT_CLUSTER_METHOD = "hdbscan"    # "hdbscan" or "kmeans"
DEFAULT_KMEANS_K = 2
DEFAULT_STABILITY_HIGH_WEIGHT = 3.0   # weighted penalty for HIGH jumps
DEFAULT_STABILITY_MED_WEIGHT = 1.0    # weighted penalty for MED jumps
DEFAULT_STABILITY_ALPHA = 0.5         # continuous z-score stability decay factor
DEFAULT_BACKEND_REF_MIN_DOMINANT_RATIO = 0.20
DEFAULT_BACKEND_REF_ROBUST_CORE_RATIO = 0.30
DEFAULT_BACKEND_REF_ROBUST_CORE_MIN = 20
DEFAULT_EMBEDDING_CACHE_SUBDIR = ".embedding_cache"

# Positive sample selection
DEFAULT_POSITIVE_EXCLUSION_WINDOW = 3  # ±N same-role turns around candidate are excluded
INDEX_TTS_ROOT = os.getenv("SCENETTS_BENCH_INDEX_TTS_ROOT", os.getenv("INDEX_TTS_ROOT", ""))


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Row:
    sim_path: str
    script_id: str
    backend_name: str
    tts_ready_path: str
    audio_dir: str
    seq_idx: int
    line_id: str
    role: str
    sim_prev: Optional[float]
    sim_global: Optional[float]   # sim vs ref_wav (from stage6)
    sim_ref: Optional[float]      # alias
    sim_context: Optional[float]
    target_text: str
    src_wav: str
    ref_wav: str
    # quality gating
    duration_sec: Optional[float] = None
    rms_energy: Optional[float] = None
    silence_ratio: Optional[float] = None
    n_rms_frames: int = 0
    quality_ok: bool = True
    quality_reason: str = ""
    quality_class: str = "PASS"  # PASS | SHORT_SPEECH | BAD_AUDIO
    gate_reason: str = ""
    # cluster results (filled later)
    embedding: Optional[np.ndarray] = None
    cluster_label: int = -1
    is_dominant_cluster: bool = False
    sim_to_centroid: Optional[float] = None
    margin_to_second: Optional[float] = None  # confidence margin
    # normal comparison samples (filled later)
    normal_line_ids: List[str] = field(default_factory=list)
    normal_wavs: List[str] = field(default_factory=list)
    normal_texts: List[str] = field(default_factory=list)


# ─── Argument parsing ─────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7 v2: Cluster-based timbre jump detection")
    p.add_argument("--sim-root", type=str, default=DEFAULT_SIM_ROOT)
    p.add_argument("--out-root", type=str, default=DEFAULT_OUT_ROOT)
    p.add_argument(
        "--embedding-cache-dir",
        type=str,
        default="",
        help="持久化 speaker embedding 缓存目录；默认写到 sim-root/.embedding_cache",
    )
    p.add_argument(
        "--group-by",
        type=str,
        default="script_role",
        choices=["script_role", "backend_ref"],
        help="script_role=按单剧本角色聚类；backend_ref=按同 backend 下 ref_wav 跨剧本聚类",
    )
    p.add_argument(
        "--aggregate-script-id",
        type=str,
        default="ALL_SCRIPTS_BY_REF",
        help="backend_ref 模式下写入产物时使用的聚合 script_id",
    )

    # Quality gating
    g = p.add_argument_group("Quality gating")
    g.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION_SEC,
                   help="Min utterance duration (sec) to be valid")
    g.add_argument("--min-rms", type=float, default=DEFAULT_MIN_ENERGY_RMS,
                   help="Min RMS energy to be valid")
    g.add_argument("--max-silence-ratio", type=float, default=DEFAULT_MAX_SILENCE_RATIO,
                   help="Max silence ratio to be valid")
    g.add_argument("--extreme-short-sec", type=float, default=DEFAULT_EXTREME_SHORT_SEC,
                   help="Duration below this is always BAD_AUDIO")
    g.add_argument("--short-rms-min", type=float, default=DEFAULT_SHORT_RMS_MIN,
                   help="For short utterances: minimum RMS to be considered SHORT_SPEECH")
    g.add_argument("--short-max-silence", type=float, default=DEFAULT_SHORT_MAX_SILENCE,
                   help="For short utterances: maximum silence ratio to be considered SHORT_SPEECH")
    g.add_argument("--skip-quality-gate", action="store_true",
                   help="Disable quality gating (not recommended)")

    # Clustering
    c = p.add_argument_group("Clustering")
    c.add_argument("--cluster-method", type=str, default=DEFAULT_CLUSTER_METHOD,
                   choices=["hdbscan", "kmeans"],
                   help="Clustering algorithm for dominant timbre detection")
    c.add_argument("--hdbscan-min-size", type=int, default=DEFAULT_CLUSTER_MIN_SIZE)
    c.add_argument("--kmeans-k", type=int, default=DEFAULT_KMEANS_K)

    # Detection thresholds
    d = p.add_argument_group("Detection thresholds")
    d.add_argument("--threshold-mode", type=str, default=DEFAULT_THRESHOLD_MODE,
                   choices=["adaptive", "fixed"],
                   help="adaptive=role-specific mu/sigma thresholds; fixed=global centroid thresholds")
    d.add_argument("--sigma-high", type=float, default=DEFAULT_SIGMA_HIGH,
                   help="adaptive only: high threshold = mu - sigma_high * sigma")
    d.add_argument("--sigma-med", type=float, default=DEFAULT_SIGMA_MED,
                   help="adaptive only: med threshold = mu - sigma_med * sigma")
    d.add_argument("--centroid-high", type=float, default=DEFAULT_CENTROID_HIGH,
                   help="sim_to_centroid < this → HIGH gate")
    d.add_argument("--centroid-med", type=float, default=DEFAULT_CENTROID_MED,
                   help="sim_to_centroid < this → MED gate")
    d.add_argument("--local-high", type=float, default=DEFAULT_LOCAL_SUPPORT_HIGH,
                   help="sim_prev/sim_context < this → local support for HIGH")
    d.add_argument("--local-med", type=float, default=DEFAULT_LOCAL_SUPPORT_MED,
                   help="sim_prev/sim_context < this → local support for MED")
    d.add_argument("--require-local-support", action="store_true", default=True,
                   help="Require at least one local signal for triggering (default: True)")
    d.add_argument("--no-require-local-support", dest="require_local_support", action="store_false")
    d.add_argument("--stability-high-weight", type=float, default=DEFAULT_STABILITY_HIGH_WEIGHT,
                   help="Legacy compatibility arg; no longer used by the final continuous stability score")
    d.add_argument("--stability-med-weight", type=float, default=DEFAULT_STABILITY_MED_WEIGHT,
                   help="Legacy compatibility arg; no longer used by the final continuous stability score")
    d.add_argument("--stability-alpha", type=float, default=DEFAULT_STABILITY_ALPHA,
                   help="Continuous Z-score stability decay factor alpha")
    d.add_argument("--bad-audio-high-override", dest="bad_audio_high_override", action="store_true",
                   default=DEFAULT_BAD_AUDIO_HIGH_OVERRIDE,
                   help="Allow BAD_AUDIO rows to be counted/exported only when sim_to_centroid < HIGH threshold")
    d.add_argument("--no-bad-audio-high-override", dest="bad_audio_high_override", action="store_false")

    # Normal sample selection
    ps = p.add_argument_group("Normal sample selection")
    ps.add_argument("--positive-exclusion-window", type=int,
                    default=DEFAULT_POSITIVE_EXCLUSION_WINDOW,
                    help="±N same-role turns around candidate excluded from normal sample selection")
    ps.add_argument("--positive-top-k", type=int, default=5,
                    help="Pick from top-K closest-to-centroid sentences in dominant cluster")
    ps.add_argument("--normals-per-case", type=int, default=3,
                    help="Number of normal comparison audios to export for each candidate")

    # Export
    e = p.add_argument_group("Export")
    e.add_argument("--export-mode", type=str, default="copy", choices=["copy", "link", "manifest"])
    e.add_argument("--max-per-script", type=int, default=0, help="0 = unlimited")
    e.add_argument("--dry-run", action="store_true")

    return p.parse_args()


# ─── Utilities ─────────────────────────────────────────────────────────────────

def safe_filename_part(text: str) -> str:
    cleaned = re.sub(r"\s+", "_", str(text).strip())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", cleaned)
    return re.sub(r"_+", "_", cleaned).strip("_") or "Unknown"


def safe_path_part(text: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", str(text).strip())
    return re.sub(r"_+", "_", cleaned).strip("_") or "Unknown"


def norm_line_id(value: Any) -> str:
    s = str(value or "").strip()
    if not s:
        return s
    try:
        return str(int(s))
    except ValueError:
        return s.lstrip("0") or "0"


def row_line_sort_value(line_id: str) -> int:
    s = norm_line_id(line_id)
    return int(s) if s.isdigit() else 10**9


def to_float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None


def calculate_continuous_stability_score(
    sim_list: List[float] | np.ndarray,
    mu: float,
    sigma: float,
    alpha: float = DEFAULT_STABILITY_ALPHA,
) -> Tuple[float, float]:
    """
    Continuous Z-Score penalty model for Task1 stability scoring.

    Returns:
        stability_score: score in (0, 1]
        mean_loss: average smooth loss across all evaluable utterances
    """
    sims = np.asarray(sim_list, dtype=np.float32)
    if sims.size == 0:
        return 0.0, 0.0

    # sigma may be extremely small for very compact dominant clusters.
    # Use a tiny floor to avoid division-by-zero while preserving the
    # intended "small variance => more sensitive to true deviations" behavior.
    sigma = max(float(sigma), 1e-8)
    mu = float(mu)
    alpha = float(alpha)

    # We only care about "similarity becomes smaller than the dominant-cluster mean",
    # so deviation is defined as (mu - sim) / sigma.
    z_scores = (mu - sims) / sigma

    # Loss is zero inside the normal 2σ range. Only utterances that fall
    # outside the ~95% confidence interval start to get penalized.
    losses = np.maximum(0.0, z_scores - 2.0)
    mean_loss = float(np.mean(losses))
    stability_score = float(np.exp(-alpha * mean_loss))
    return stability_score, mean_loss
    return v if math.isfinite(v) else None


def scalar_similarity_signal(row: Row) -> Optional[float]:
    """Fallback scalar signal when speaker embeddings are unavailable.
    Priority: sim_global/sim_ref > sim_context > sim_prev.
    """
    for v in (row.sim_global, row.sim_ref, row.sim_context, row.sim_prev):
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        return max(0.0, min(1.0, fv))
    return None


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        return
    headers = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in headers})


def collect_sim_files(sim_root: str) -> List[str]:
    pattern = os.path.join(sim_root, "**", "*_sim_simple.json")
    return sorted(glob.glob(pattern, recursive=True))


def resolve_audio_path(audio_dir: str, line_id: str, role: str) -> str:
    safe_role = safe_filename_part(role)
    try:
        padded = str(int(line_id)).zfill(3)
    except ValueError:
        padded = line_id.zfill(3)
    return os.path.join(audio_dir, f"{padded}_{safe_role}.wav")


def _line_id_candidates(line_id: str) -> List[str]:
    lid_raw = str(line_id or "").strip()
    lid_norm = norm_line_id(lid_raw)
    candidates: List[str] = []
    for lid in [lid_raw, lid_norm]:
        if not lid:
            continue
        candidates.append(lid)
        if lid.isdigit():
            candidates.append(lid.zfill(3))
    out: List[str] = []
    seen: Set[str] = set()
    for lid in candidates:
        if lid in seen:
            continue
        seen.add(lid)
        out.append(lid)
    return out


def _infer_role_from_wav_path(wav_path: str) -> str:
    stem = Path(wav_path).stem
    if "_" not in stem:
        return ""
    return stem.split("_", 1)[1].strip()


def _role_from_ref_wav(ref_wav: str) -> str:
    path = str(ref_wav or "").strip()
    if not path:
        return ""
    return Path(path).stem.strip()


def resolve_row_audio_and_role(audio_dir: str, line_id: str, role: str) -> Tuple[str, str]:
    role_raw = str(role or "").strip()
    exact = resolve_audio_path(audio_dir, line_id, role_raw or "Unknown")
    if role_raw:
        exact_role_path = resolve_audio_path(audio_dir, line_id, role_raw)
        if os.path.isfile(exact_role_path):
            return role_raw, exact_role_path
    if os.path.isfile(exact):
        inferred = _infer_role_from_wav_path(exact)
        return (inferred or role_raw), exact

    for lid in _line_id_candidates(line_id):
        plain = os.path.join(audio_dir, f"{lid}.wav")
        if os.path.isfile(plain):
            return role_raw, plain
        pattern = os.path.join(audio_dir, f"{lid}_*.wav")
        hits = sorted(glob.glob(pattern))
        if hits:
            inferred = _infer_role_from_wav_path(hits[0])
            return (inferred or role_raw), hits[0]

    return role_raw, exact


def copy_or_link(src: str, dst: str, mode: str) -> None:
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "link":
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)


# ─── Quality gating via WAV header / raw audio ────────────────────────────────

def get_wav_info(wav_path: str) -> Dict[str, Optional[float]]:
    """Extract duration, RMS energy, and silence ratio from a WAV file.
    Uses only stdlib (wave + struct) so no extra deps needed.
    Returns dict with 'duration_sec', 'rms_energy', 'silence_ratio'.
    """
    info: Dict[str, Optional[float]] = {
        "duration_sec": None,
        "rms_energy": None,
        "silence_ratio": None,
        "n_rms_frames": 0,
    }
    if not os.path.isfile(wav_path):
        return info
    try:
        with wave.open(wav_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            if framerate <= 0 or n_frames <= 0:
                return info
            info["duration_sec"] = n_frames / framerate
            raw = wf.readframes(n_frames)

        # Decode to float samples (mono, first channel)
        if sampwidth == 2:
            fmt = f"<{n_frames * n_channels}h"
            try:
                samples = struct.unpack(fmt, raw)
            except struct.error:
                return info
            arr = np.array(samples[::n_channels], dtype=np.float32) / 32768.0
        elif sampwidth == 4:
            fmt = f"<{n_frames * n_channels}i"
            try:
                samples = struct.unpack(fmt, raw)
            except struct.error:
                return info
            arr = np.array(samples[::n_channels], dtype=np.float32) / 2147483648.0
        else:
            # Unsupported sample width; just return duration
            return info

        if len(arr) == 0:
            return info

        # RMS energy
        rms = float(np.sqrt(np.mean(arr ** 2)))
        info["rms_energy"] = rms

        # Silence ratio (frame-level, ~25ms frames)
        frame_len = max(1, int(framerate * 0.025))
        n_full_frames = len(arr) // frame_len
        if n_full_frames > 0:
            frames = arr[:n_full_frames * frame_len].reshape(n_full_frames, frame_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
            silent_frames = np.sum(frame_rms < SILENCE_ENERGY_THRESHOLD)
            info["silence_ratio"] = float(silent_frames / n_full_frames)
            info["n_rms_frames"] = int(n_full_frames)
        else:
            info["silence_ratio"] = 0.0
            info["n_rms_frames"] = 0

    except Exception:
        pass
    return info


def apply_quality_gate(row: Row, args: argparse.Namespace) -> None:
    """Classify utterance quality.

    quality_class:
      - PASS: normal quality
      - SHORT_SPEECH: short but speech-like
      - BAD_AUDIO: very short / quiet / too silent
    """
    if args.skip_quality_gate:
        row.quality_ok = True
        row.quality_class = "PASS"
        row.quality_reason = "skip_quality_gate"
        row.gate_reason = row.quality_reason
        return

    wav_info = get_wav_info(row.src_wav)
    row.duration_sec = wav_info["duration_sec"]
    row.rms_energy = wav_info["rms_energy"]
    row.silence_ratio = wav_info["silence_ratio"]
    row.n_rms_frames = int(wav_info.get("n_rms_frames") or 0)

    reasons: List[str] = []
    dur = row.duration_sec
    rms = row.rms_energy
    sil = row.silence_ratio
    n_frames = int(row.n_rms_frames or 0)

    if dur is None:
        row.quality_class = "BAD_AUDIO"
        row.quality_ok = False
        row.quality_reason = "audio_unreadable"
        row.gate_reason = row.quality_reason
        return

    if dur < float(args.extreme_short_sec):
        row.quality_class = "BAD_AUDIO"
        row.quality_ok = False
        row.quality_reason = f"extreme_short({dur:.2f}s<{args.extreme_short_sec}s)"
        row.gate_reason = row.quality_reason
        return

    # Long enough utterances follow regular gates.
    if dur >= float(args.min_duration):
        if rms is not None and rms < float(args.min_rms):
            reasons.append(f"quiet(rms={rms:.4f}<{args.min_rms})")
        if sil is not None and sil > float(args.max_silence_ratio):
            reasons.append(f"silence({sil:.1%}>{args.max_silence_ratio:.0%})")
        if reasons:
            row.quality_class = "BAD_AUDIO"
            row.quality_ok = False
            row.quality_reason = "; ".join(reasons)
            row.gate_reason = row.quality_reason
        else:
            row.quality_class = "PASS"
            row.quality_ok = True
            row.quality_reason = "pass"
            row.gate_reason = row.quality_reason
        return

    # Short utterances: no VAD padding; fixed-window RMS with short-frame guard.
    short_reasons: List[str] = [f"short({dur:.2f}s<{args.min_duration}s)"]
    short_speech = True
    if rms is not None and rms < float(args.short_rms_min):
        short_speech = False
        short_reasons.append(f"short_quiet(rms={rms:.4f}<{args.short_rms_min})")

    if n_frames >= MIN_SHORT_EFFECTIVE_FRAMES:
        if sil is not None and sil > float(args.short_max_silence):
            short_speech = False
            short_reasons.append(f"short_silence({sil:.1%}>{args.short_max_silence:.0%})")
    else:
        short_reasons.append(f"short_frame_guard(n_frames={n_frames}< {MIN_SHORT_EFFECTIVE_FRAMES})")

    if short_speech:
        row.quality_class = "SHORT_SPEECH"
        row.quality_ok = True
    else:
        row.quality_class = "BAD_AUDIO"
        row.quality_ok = False
    row.quality_reason = "; ".join(short_reasons)
    row.gate_reason = row.quality_reason


def is_pass_sample(row: Row) -> bool:
    return row.quality_class == "PASS"


# ─── Embedding loading ─────────────────────────────────────────────────────────

def resolve_embedding_cache_dir(args: argparse.Namespace) -> str:
    cache_dir = str(getattr(args, "embedding_cache_dir", "") or "").strip()
    if cache_dir:
        return cache_dir
    return os.path.join(str(getattr(args, "sim_root", DEFAULT_SIM_ROOT)), DEFAULT_EMBEDDING_CACHE_SUBDIR)


def build_embedding_cache_key(audio_path: str, extractor_name: str) -> Optional[str]:
    try:
        st = os.stat(audio_path)
    except OSError:
        return None
    raw = f"{extractor_name}|{os.path.abspath(audio_path)}|{st.st_mtime_ns}|{st.st_size}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def load_embedding_from_cache(audio_path: str, cache_dir: str, extractor_name: str) -> Optional[np.ndarray]:
    key = build_embedding_cache_key(audio_path, extractor_name)
    if not key:
        return None
    cache_path = os.path.join(cache_dir, f"{key}.npy")
    if not os.path.isfile(cache_path):
        return None
    try:
        emb = np.load(cache_path)
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        if emb.size == 0:
            return None
        return emb
    except Exception:
        return None


def save_embedding_to_cache(audio_path: str, cache_dir: str, extractor_name: str, emb: np.ndarray) -> bool:
    key = build_embedding_cache_key(audio_path, extractor_name)
    if not key:
        return False
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{key}.npy")
    tmp_path = cache_path + ".tmp.npy"
    try:
        np.save(tmp_path, np.asarray(emb, dtype=np.float32).reshape(-1))
        os.replace(tmp_path, cache_path)
        return True
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        return False

def load_embeddings_from_sim(sim_obj: dict, rows_for_script: List[Row]) -> None:
    """Try to load pre-computed embeddings from sim_report JSON if available.
    Stage 6 caches embeddings internally but typically doesn't persist them.
    If not available, we'll re-extract (see below).
    """
    # The sim_report usually doesn't store raw embeddings.
    # We check for an optional 'embeddings' field.
    emb_map = sim_obj.get("embeddings", {})  # {line_id: list_of_floats}
    if not emb_map:
        return
    for row in rows_for_script:
        key = str(row.line_id)
        if key in emb_map:
            row.embedding = np.array(emb_map[key], dtype=np.float32)


def try_extract_embeddings_campplus(rows: List[Row], warnings: List[str]) -> bool:
    """Try to extract speaker embeddings using CAMPPlus (same model as Stage 6).
    Returns True if successful.
    """
    try:
        import torch
        from funasr import AutoModel
    except ImportError:
        # Try modelscope path
        try:
            import torch
            # Attempt loading CAMPPlus via local weights (same as stage6)
            campplus_paths = glob.glob(
                os.path.join(
                    INDEX_TTS_ROOT,
                    "checkpoints/hf_cache/models--funasr--campplus/snapshots/*/campplus_cn_common.bin",
                )
            )
            if not campplus_paths:
                warnings.append("campplus_not_found_cannot_extract_embeddings")
                return False
            from funasr import AutoModel
        except ImportError:
            warnings.append("funasr_not_installed_cannot_extract_embeddings")
            return False

    try:
        model = AutoModel(model="iic/speech_campplus_sv_zh-cn_16k-common", device="cpu")
        for row in rows:
            if row.embedding is not None:
                continue
            if not os.path.isfile(row.src_wav):
                continue
            try:
                result = model.generate(input=row.src_wav)
                if result and len(result) > 0:
                    emb = result[0].get("spk_embedding", None)
                    if emb is not None:
                        row.embedding = np.array(emb, dtype=np.float32)
            except Exception:
                continue
        return True
    except Exception as e:
        warnings.append(f"campplus_init_failed: {e}")
        return False


def try_extract_embeddings_campplus_local(
    rows: List[Row],
    warnings: List[str],
    cache_dir: str = "",
) -> bool:
    """Preferred backend: use local IndexTTS CAMPPlus checkpoint (same as stage6).
    This path is offline-friendly and avoids ModelScope downloads.
    """
    try:
        import torch
        import torchaudio
    except ImportError:
        warnings.append("torch_or_torchaudio_not_installed")
        return False

    if os.path.isdir(INDEX_TTS_ROOT) and INDEX_TTS_ROOT not in sys.path:
        sys.path.insert(0, INDEX_TTS_ROOT)

    try:
        from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
    except Exception as e:
        warnings.append(f"indextts_campplus_import_failed: {e}")
        return False

    ckpt_candidates = glob.glob(
        os.path.join(
            INDEX_TTS_ROOT,
            "checkpoints/hf_cache/models--funasr--campplus/snapshots/*/campplus_cn_common.bin",
        )
    )
    if not ckpt_candidates:
        warnings.append("campplus_local_ckpt_not_found")
        return False

    ckpt_path = sorted(ckpt_candidates)[-1]
    try:
        model = CAMPPlus(feat_dim=80, embedding_size=192)
        state_dict = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict)
        model = model.to("cpu")
        model.eval()
    except Exception as e:
        warnings.append(f"campplus_local_init_failed: {e}")
        return False

    @torch.no_grad()
    def extract_embedding(audio_path: str) -> Optional[np.ndarray]:
        try:
            wav_t, src_sr = torchaudio.load(audio_path)
            if wav_t.numel() == 0:
                return None
            if wav_t.size(0) > 1:
                wav_t = torch.mean(wav_t, dim=0, keepdim=True)
            if src_sr != 16000:
                wav_t = torchaudio.functional.resample(wav_t, src_sr, 16000)

            wav_t = wav_t.to("cpu")
            feat = torchaudio.compliance.kaldi.fbank(
                wav_t,
                num_mel_bins=80,
                dither=0,
                sample_frequency=16000,
            )
            if feat.numel() == 0:
                return None
            feat = feat - feat.mean(dim=0, keepdim=True)
            emb = model(feat.unsqueeze(0))
            emb_np = emb.squeeze().detach().cpu().numpy().astype(np.float32)
            if emb_np.ndim != 1:
                emb_np = emb_np.reshape(-1)
            return emb_np
        except Exception:
            return None

    filled = 0
    cache_hits = 0
    cache_saved = 0
    extractor_name = "campplus_local_v1"
    for row in rows:
        if row.embedding is not None:
            continue
        if not os.path.isfile(row.src_wav):
            continue
        if cache_dir:
            emb = load_embedding_from_cache(row.src_wav, cache_dir, extractor_name)
            if emb is not None:
                row.embedding = emb
                filled += 1
                cache_hits += 1
                continue
        emb = extract_embedding(row.src_wav)
        if emb is not None:
            row.embedding = emb
            filled += 1
            if cache_dir and save_embedding_to_cache(row.src_wav, cache_dir, extractor_name, emb):
                cache_saved += 1

    if filled > 0:
        if cache_dir:
            warnings.append(f"campplus_local_cache_hits_{cache_hits}")
            warnings.append(f"campplus_local_cache_saved_{cache_saved}")
        warnings.append(f"campplus_local_embeddings_filled_{filled}")
        return True
    warnings.append("campplus_local_filled_0")
    return False


def extract_embeddings_resemblyzer(rows: List[Row], warnings: List[str]) -> bool:
    """Fallback: use resemblyzer for speaker embedding extraction."""
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        encoder = VoiceEncoder()
        for row in rows:
            if row.embedding is not None:
                continue
            if not os.path.isfile(row.src_wav):
                continue
            try:
                wav = preprocess_wav(row.src_wav)
                emb = encoder.embed_utterance(wav)
                row.embedding = np.array(emb, dtype=np.float32)
            except Exception:
                continue
        return True
    except ImportError:
        warnings.append("resemblyzer_not_installed")
        return False


def ensure_embeddings(
    rows: List[Row],
    sim_objects: Dict[str, dict],
    warnings: List[str],
    args: argparse.Namespace,
) -> None:
    """Make sure all rows have embeddings. Try multiple extraction backends."""
    # First: try loading from sim_report
    by_script: Dict[str, List[Row]] = defaultdict(list)
    for r in rows:
        by_script[r.sim_path].append(r)
    for sim_path, script_rows in by_script.items():
        if sim_path in sim_objects:
            load_embeddings_from_sim(sim_objects[sim_path], script_rows)

    # Check how many still need embeddings
    need_emb = [r for r in rows if r.embedding is None and os.path.isfile(r.src_wav)]
    if not need_emb:
        return

    warnings.append(f"need_to_extract_{len(need_emb)}_embeddings")
    cache_dir = resolve_embedding_cache_dir(args)
    warnings.append(f"embedding_cache_dir={cache_dir}")

    # Try offline local CAMPPlus first, then funasr CAMPPlus, then resemblyzer.
    if not try_extract_embeddings_campplus_local(rows, warnings, cache_dir=cache_dir):
        if not try_extract_embeddings_campplus(rows, warnings):
            extract_embeddings_resemblyzer(rows, warnings)
    else:
        # Fill any leftovers with other backends.
        still_need = [r for r in rows if r.embedding is None and os.path.isfile(r.src_wav)]
        if still_need and (not try_extract_embeddings_campplus(rows, warnings)):
            extract_embeddings_resemblyzer(rows, warnings)

    still_missing = sum(1 for r in rows if r.embedding is None and os.path.isfile(r.src_wav))
    if still_missing > 0:
        warnings.append(f"embeddings_still_missing_for_{still_missing}_rows")


def ensure_embeddings_legacy(rows: List[Row], sim_objects: Dict[str, dict], warnings: List[str]) -> None:
    """Legacy placeholder (kept for backward compatibility if imported externally)."""
    class _Args:
        sim_root = DEFAULT_SIM_ROOT
        embedding_cache_dir = ""
    ensure_embeddings(rows, sim_objects, warnings, _Args())


# ─── Embedding proxy from sim values ──────────────────────────────────────────

def build_proxy_embeddings(rows: List[Row], warnings: List[str]) -> None:
    """If real embeddings are unavailable, build a proxy 'embedding' from the
    sim_ref_all values in the sim_report. This gives us a vector of cosine
    similarities to all role references, which can be clustered.

    This is a fallback — real speaker embeddings are always preferred.
    """
    # Check if any rows already have embeddings
    has_real = any(r.embedding is not None for r in rows)
    if has_real:
        # Only fill missing ones with proxy
        pass

    # Group by sim_path to load sim_ref_all
    by_sim: Dict[str, List[Row]] = defaultdict(list)
    for r in rows:
        by_sim[r.sim_path].append(r)

    for sim_path, script_rows in by_sim.items():
        try:
            sim_obj = load_json(sim_path)
        except Exception:
            continue
        results = sim_obj.get("results", [])
        # Build a map: (line_id, role) -> sim_ref_all dict
        ref_all_map: Dict[str, Dict[str, float]] = {}
        all_roles_seen: Set[str] = set()
        for r in results:
            if not isinstance(r, dict):
                continue
            lid = str(r.get("id", "")).strip()
            sra = r.get("sim_ref_all", {})
            if lid and isinstance(sra, dict):
                ref_all_map[lid] = {str(k): float(v) for k, v in sra.items() if v is not None}
                all_roles_seen.update(ref_all_map[lid].keys())

        if not all_roles_seen or not ref_all_map:
            continue

        sorted_roles = sorted(all_roles_seen)
        role_to_idx = {r: i for i, r in enumerate(sorted_roles)}
        dim = len(sorted_roles)

        for row in script_rows:
            if row.embedding is not None:
                continue
            sra = ref_all_map.get(row.line_id, ref_all_map.get(norm_line_id(row.line_id), {}))
            if not sra:
                continue
            vec = np.zeros(dim, dtype=np.float32)
            for role_name, sim_val in sra.items():
                idx = role_to_idx.get(role_name)
                if idx is not None:
                    vec[idx] = sim_val
            row.embedding = vec

    n_proxy = sum(1 for r in rows if r.embedding is not None)
    n_total = len(rows)
    if n_proxy > 0 and not has_real:
        warnings.append(f"using_proxy_embeddings_from_sim_ref_all ({n_proxy}/{n_total})")


# ─── Clustering ────────────────────────────────────────────────────────────────

@dataclass
class ClusterResult:
    dominant_label: int
    centroid: np.ndarray
    labels: Dict[str, int]          # line_id -> cluster_label
    n_clusters: int
    method: str
    dominant_size: int = 0
    dominant_sim_mu: Optional[float] = None
    dominant_sim_sigma: Optional[float] = None
    adaptive_high: Optional[float] = None
    adaptive_med: Optional[float] = None


def _safe_clip_threshold(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def compute_adaptive_thresholds(
    role_rows: List[Row],
    cluster_result: ClusterResult,
    sigma_high: float,
    sigma_med: float,
) -> Tuple[float, float, float, float, int]:
    """Compute role-specific thresholds from dominant-cluster sims.

    Returns: (threshold_high, threshold_med, mu, sigma, dominant_count)
    """
    sims = [
        float(r.sim_to_centroid)
        for r in role_rows
        if r.sim_to_centroid is not None
        and is_pass_sample(r)
        and r.cluster_label == cluster_result.dominant_label
    ]
    if not sims:
        return 0.0, 0.0, 0.0, 0.0, 0

    arr = np.asarray(sims, dtype=np.float32)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr))
    th_high = _safe_clip_threshold(mu - float(sigma_high) * sigma)
    th_med = _safe_clip_threshold(mu - float(sigma_med) * sigma)
    if th_high > th_med:
        th_high, th_med = th_med, th_high
    return th_high, th_med, mu, sigma, int(len(sims))


def maybe_apply_backend_ref_robust_core(
    role_rows: List[Row],
    cluster_result: ClusterResult,
    args: argparse.Namespace,
) -> ClusterResult:
    """Stabilize backend_ref dominant cluster when the largest cluster is too small.

    Cross-script backend_ref groups are often multi-modal. If the largest cluster
    only covers a tiny fraction of evaluable utterances, using it as the sole
    dominant reference makes thresholds unrealistically tight and collapses the
    stability score. In that case, rebuild a more robust core from the top-N
    samples closest to a global centroid.
    """
    if str(getattr(args, "group_by", "script_role")) != "backend_ref":
        return cluster_result

    valid = [r for r in role_rows if r.embedding is not None and is_pass_sample(r)]
    n_valid = len(valid)
    if n_valid < 2:
        return cluster_result

    dominant_ratio = float(cluster_result.dominant_size) / float(max(1, n_valid))
    if dominant_ratio >= float(DEFAULT_BACKEND_REF_MIN_DOMINANT_RATIO):
        return cluster_result

    embeddings = np.stack([r.embedding for r in valid if r.embedding is not None], axis=0).astype(np.float32)
    global_centroid = np.mean(embeddings, axis=0).astype(np.float32)

    scored: List[Tuple[float, Row]] = []
    for row in valid:
        sim = cosine_sim(row.embedding, global_centroid)
        scored.append((sim, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    core_size = min(
        n_valid,
        max(
            int(math.ceil(n_valid * float(DEFAULT_BACKEND_REF_ROBUST_CORE_RATIO))),
            int(DEFAULT_BACKEND_REF_ROBUST_CORE_MIN),
        ),
    )
    core_rows = [row for _, row in scored[:core_size]]
    core_ids = {row.line_id for row in core_rows}
    core_centroid = np.mean(
        np.stack([row.embedding for row in core_rows if row.embedding is not None], axis=0).astype(np.float32),
        axis=0,
    ).astype(np.float32)

    label_map: Dict[str, int] = {}
    for row in valid:
        row.sim_to_centroid = cosine_sim(row.embedding, core_centroid)
        row.is_dominant_cluster = row.line_id in core_ids
        row.cluster_label = 0 if row.line_id in core_ids else 1
        label_map[row.line_id] = row.cluster_label

    for row in role_rows:
        if row.embedding is not None and not is_pass_sample(row):
            row.sim_to_centroid = cosine_sim(row.embedding, core_centroid)
            row.cluster_label = -2
            row.is_dominant_cluster = False

    cluster_result.centroid = core_centroid
    cluster_result.labels = label_map
    cluster_result.dominant_label = 0
    cluster_result.dominant_size = len(core_rows)
    cluster_result.n_clusters = max(int(cluster_result.n_clusters), 2)
    cluster_result.method = f"{cluster_result.method}+robust_core"
    return cluster_result


def cluster_role_embeddings(
    role_rows: List[Row],
    method: str = "hdbscan",
    hdbscan_min_size: int = 3,
    kmeans_k: int = 2,
) -> Optional[ClusterResult]:
    """Cluster embeddings for a single role, return dominant cluster info."""
    valid = [(r, r.embedding) for r in role_rows if r.embedding is not None and is_pass_sample(r)]
    if len(valid) < 2:
        # Fallback: if embeddings are missing, use scalar similarity signal as
        # pseudo "sim_to_centroid" so downstream detection can still work.
        scalar_valid: List[Tuple[Row, float]] = []
        for row in role_rows:
            if not is_pass_sample(row):
                continue
            sv = scalar_similarity_signal(row)
            if sv is not None:
                scalar_valid.append((row, sv))

        if len(scalar_valid) >= 2:
            vals = [v for _, v in scalar_valid]
            split = float(median(vals))

            # Dominant part = higher-sim half; lower-sim half as secondary cluster.
            dominant_vals = [v for _, v in scalar_valid if v >= split]
            if not dominant_vals:
                dominant_vals = vals
            dominant_center = float(median(dominant_vals))
            has_secondary = any(v < split for _, v in scalar_valid)

            label_map: Dict[str, int] = {}
            for row, sv in scalar_valid:
                if has_secondary and sv < split:
                    row.cluster_label = 1
                    row.is_dominant_cluster = False
                else:
                    row.cluster_label = 0
                    row.is_dominant_cluster = True
                row.sim_to_centroid = sv
                if has_secondary:
                    row.margin_to_second = abs(sv - split)
                label_map[row.line_id] = row.cluster_label

            # Fill quality-excluded rows with scalar sim for plotting/reference.
            for row in role_rows:
                if is_pass_sample(row):
                    continue
                if row.sim_to_centroid is not None:
                    continue
                sv = scalar_similarity_signal(row)
                if sv is not None:
                    row.sim_to_centroid = sv
                    row.cluster_label = -2
                    row.is_dominant_cluster = False

            return ClusterResult(
                dominant_label=0,
                centroid=np.array([dominant_center], dtype=np.float32),
                labels=label_map,
                n_clusters=2 if has_secondary else 1,
                method="sim_scalar_fallback",
                dominant_size=len(dominant_vals),
            )

        # Not enough data to cluster; treat all as dominant
        if valid:
            centroid = valid[0][1].copy()
            for r, _ in valid:
                r.cluster_label = 0
                r.is_dominant_cluster = True
                r.sim_to_centroid = cosine_sim(r.embedding, centroid)
            return ClusterResult(
                dominant_label=0,
                centroid=centroid,
                labels={r.line_id: 0 for r, _ in valid},
                n_clusters=1,
                method="trivial",
                dominant_size=len(valid),
            )
        return None

    embeddings = np.stack([e for _, e in valid])
    n_samples = len(embeddings)

    labels = np.zeros(n_samples, dtype=int)
    used_method = method

    if method == "hdbscan" and HAS_HDBSCAN and n_samples >= hdbscan_min_size:
        try:
            # HDBSCAN works on distances; convert cosine sim to distance
            # Use L2 on normalized embeddings (equivalent to cosine distance)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-9)
            normed = embeddings / norms

            clusterer = SklearnHDBSCAN(
                min_cluster_size=min(hdbscan_min_size, max(2, n_samples // 3)),
                min_samples=max(1, hdbscan_min_size // 2),
                metric="euclidean",
            )
            labels = clusterer.fit_predict(normed)
            used_method = "hdbscan"
        except Exception:
            used_method = "kmeans"  # fallback

    if used_method == "kmeans" or (method == "kmeans"):
        if HAS_KMEANS and n_samples >= 2:
            actual_k = min(kmeans_k, n_samples)
            try:
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms = np.maximum(norms, 1e-9)
                normed = embeddings / norms
                km = KMeans(n_clusters=actual_k, n_init=10, random_state=42)
                labels = km.fit_predict(normed)
                used_method = "kmeans"
            except Exception:
                labels = np.zeros(n_samples, dtype=int)
                used_method = "single_cluster_fallback"
        else:
            labels = np.zeros(n_samples, dtype=int)
            used_method = "single_cluster_fallback"

    # Find dominant cluster (most samples, ignoring noise label -1)
    label_counts: Counter = Counter()
    for lb in labels:
        if lb >= 0:
            label_counts[lb] += 1
    if not label_counts:
        # All noise → treat as single cluster
        labels = np.zeros(n_samples, dtype=int)
        label_counts[0] = n_samples

    dominant_label = int(label_counts.most_common(1)[0][0])

    # Compute centroid of dominant cluster
    dominant_embs = [embeddings[i] for i in range(n_samples) if labels[i] == dominant_label]
    centroid = np.mean(dominant_embs, axis=0).astype(np.float32)

    # Assign results back to rows
    label_map: Dict[str, int] = {}
    for i, (row, _) in enumerate(valid):
        lb = int(labels[i])
        row.cluster_label = lb
        row.is_dominant_cluster = (lb == dominant_label)
        row.sim_to_centroid = cosine_sim(row.embedding, centroid)
        label_map[row.line_id] = lb

        # Compute margin to second-closest centroid (if multiple clusters)
        if len(label_counts) > 1:
            other_centroids = []
            for lb_other in label_counts:
                if lb_other == dominant_label:
                    continue
                other_embs = [embeddings[j] for j in range(n_samples) if labels[j] == lb_other]
                if other_embs:
                    other_centroids.append(np.mean(other_embs, axis=0))
            if other_centroids:
                sims_to_others = [cosine_sim(row.embedding, oc) for oc in other_centroids]
                row.margin_to_second = (row.sim_to_centroid or 0.0) - max(sims_to_others)

    # Also compute sim_to_centroid for quality-gated-out rows (for reference)
    for row in role_rows:
        if row.embedding is not None and row.sim_to_centroid is None:
            row.sim_to_centroid = cosine_sim(row.embedding, centroid)
            row.cluster_label = -2  # quality-excluded
            row.is_dominant_cluster = False

    n_clusters = int(len([lb for lb in label_counts if lb >= 0]))
    return ClusterResult(
        dominant_label=int(dominant_label),
        centroid=centroid,
        labels=label_map,
        n_clusters=int(n_clusters),
        method=used_method,
        dominant_size=len(dominant_embs),
    )


# ─── Detection ─────────────────────────────────────────────────────────────────

def classify_candidate_cluster(
    row: Row,
    threshold_high: float,
    threshold_med: float,
    bad_audio_high_override: bool = DEFAULT_BAD_AUDIO_HIGH_OVERRIDE,
) -> Optional[Dict[str, Any]]:
    """
    Cluster-based jump detection (Task 1 V2.0):
      - HIGH: sim_to_centroid < threshold_high
      - MED:  threshold_high <= sim_to_centroid < threshold_med
    """
    if row.sim_to_centroid is None:
        return None

    stc = float(row.sim_to_centroid)
    if row.quality_class == "BAD_AUDIO":
        reasons = [
            f"quality_class={row.quality_class}",
            f"gate_reason={row.gate_reason}",
            f"sim_centroid={stc:.4f}",
            f"th_high={threshold_high:.4f}",
            f"th_med={threshold_med:.4f}",
        ]
        score = (1.0 - stc) * 10.0
        return {
            "level": "BAD_WAV",
            "score": round(score, 4),
            "sim_to_centroid": stc,
            "margin_to_second": row.margin_to_second,
            "cluster_label": row.cluster_label,
            "is_dominant": row.is_dominant_cluster,
            "gate_override": False,
            "reason": " | ".join(reasons),
        }

    if stc >= threshold_med:
        return None

    if stc < threshold_high:
        level = "HIGH"
    else:
        level = "MEDIUM"

    reasons = []
    reasons.append(f"sim_centroid={stc:.4f}")
    reasons.append(f"th_high={threshold_high:.4f}")
    reasons.append(f"th_med={threshold_med:.4f}")
    if row.sim_prev is not None:
        reasons.append(f"sim_prev={row.sim_prev:.4f}")
    if row.sim_context is not None:
        reasons.append(f"sim_context={row.sim_context:.4f}")
    if row.sim_global is not None:
        reasons.append(f"sim_global={row.sim_global:.4f}")
    if row.margin_to_second is not None:
        reasons.append(f"margin={row.margin_to_second:.4f}")
    reasons.append(f"cluster={row.cluster_label}")
    reasons.append(f"dominant={row.is_dominant_cluster}")

    # Score: lower sim_to_centroid = higher score, boosted by local evidence
    score = (1.0 - stc) * 10.0  # base score from centroid distance
    if row.sim_prev is not None:
        score += max(0.0, (1.0 - row.sim_prev)) * 2.0
    if row.sim_context is not None:
        score += max(0.0, (1.0 - row.sim_context)) * 1.5

    return {
        "level": level,
        "score": round(score, 4),
        "sim_to_centroid": stc,
        "margin_to_second": row.margin_to_second,
        "cluster_label": row.cluster_label,
        "is_dominant": row.is_dominant_cluster,
        "gate_override": False,
        "reason": " | ".join(reasons),
    }


# ─── Normal sample selection ───────────────────────────────────────────────────

def select_normal_samples(
    rows: List[Row],
    cluster_results: Dict[Tuple[str, str, str], ClusterResult],
    args: argparse.Namespace,
    exclusion_window: int = 3,
    top_k: int = 5,
    normals_per_case: int = 3,
) -> None:
    """Select normal comparison samples from dominant cluster, closest to
    centroid, excluding a window around each candidate.
    """
    grouped: Dict[Tuple[str, str, str], List[Row]] = defaultdict(list)
    for r in rows:
        grouped[build_cluster_group_key(r, args)].append(r)

    for key, arr in grouped.items():
        arr.sort(key=lambda x: (x.seq_idx, row_line_sort_value(x.line_id)))
        cr = cluster_results.get(key)
        if cr is None:
            continue

        # Build pool: dominant cluster members that pass quality gate and have audio
        pool = [
            (i, r) for i, r in enumerate(arr)
            if r.is_dominant_cluster
            and is_pass_sample(r)
            and r.sim_to_centroid is not None
            and os.path.isfile(r.src_wav)
        ]
        # Sort pool by sim_to_centroid descending (closest to centroid first)
        pool.sort(key=lambda x: -(x[1].sim_to_centroid or 0.0))
        # Keep top-K, but guarantee enough room for normals_per_case candidates.
        preferred_top = max(int(normals_per_case), int(top_k))
        top_pool = pool[:max(1, min(preferred_top, len(pool)))]

        for i, row in enumerate(arr):
            # Build exclusion set: indices within ±window
            excluded_indices = set(range(max(0, i - exclusion_window),
                                        min(len(arr), i + exclusion_window + 1)))

            chosen_rows: List[Row] = []
            used_line_ids: Set[str] = {row.line_id}

            def _try_pick(candidates: List[Tuple[int, Row]]) -> None:
                for pool_idx, pool_row in candidates:
                    if len(chosen_rows) >= int(normals_per_case):
                        return
                    if pool_idx in excluded_indices:
                        continue
                    if pool_row.line_id in used_line_ids:
                        continue
                    chosen_rows.append(pool_row)
                    used_line_ids.add(pool_row.line_id)

            _try_pick(top_pool)
            if len(chosen_rows) < int(normals_per_case):
                _try_pick(pool)

            row.normal_line_ids = [r.line_id for r in chosen_rows]
            row.normal_wavs = [r.src_wav for r in chosen_rows]
            row.normal_texts = [r.target_text for r in chosen_rows]


# ─── TTS context loading ──────────────────────────────────────────────────────

def load_tts_context(tts_path: str) -> Tuple[Dict[str, str], Dict[Tuple[str, str], str], Dict[str, str]]:
    data = load_json(tts_path)
    role_ref_map: Dict[str, str] = {}
    for c in data.get("characters", []):
        if not isinstance(c, dict):
            continue
        role = str(c.get("name", "")).strip()
        ref_wav = str(c.get("ref_wav", "")).strip()
        if role:
            role_ref_map[role] = ref_wav

    text_map: Dict[Tuple[str, str], str] = {}
    line_ref_map: Dict[str, str] = {}
    rows = data.get("sentences", [])
    if not isinstance(rows, list) or not rows:
        rows = data.get("data", [])
    for d in rows if isinstance(rows, list) else []:
        if not isinstance(d, dict):
            continue
        lid_raw = str(d.get("id", "")).strip()
        lid_norm = norm_line_id(lid_raw)
        role = str(d.get("role", "")).strip()
        txt = str(d.get("target_text", d.get("text", ""))).strip()
        ref_wav = str(d.get("ref_wav", "")).strip()
        for lid in [lid_raw, lid_norm]:
            if not lid:
                continue
            if txt:
                text_map[(lid, role or "__any__")] = txt
            if ref_wav:
                line_ref_map[lid] = ref_wav
        if role and ref_wav and role not in role_ref_map:
            role_ref_map[role] = ref_wav
    return role_ref_map, text_map, line_ref_map


def resolve_text(text_map: Dict[Tuple[str, str], str], line_id: str, role: str) -> str:
    for cid in [line_id, norm_line_id(line_id), line_id.zfill(3)]:
        if cid and (cid, role) in text_map:
            return text_map[(cid, role)]
        if cid and (cid, "__any__") in text_map:
            return text_map[(cid, "__any__")]
    return ""


def resolve_backend_name(sim_path: str, tts_path: str) -> str:
    tts_stem = Path(tts_path).stem
    if tts_stem in {"indextts2", "cosyvoice3", "qwen3-tts", "fish-s2"}:
        return tts_stem
    parent_name = Path(sim_path).parent.name
    if parent_name in {"indextts2", "cosyvoice3", "qwen3-tts", "fish-s2"}:
        return parent_name
    return "default"


def resolve_script_id(sim_path: str, tts_path: str) -> str:
    tts_stem = Path(tts_path).stem
    if tts_stem in {"indextts2", "cosyvoice3", "qwen3-tts", "fish-s2"}:
        return Path(tts_path).parent.name
    return Path(sim_path).name.replace("_sim_simple.json", "")


def ref_group_label(ref_wav: str, fallback_role: str = "") -> str:
    ref = str(ref_wav or "").strip()
    if ref:
        stem = Path(ref).stem.strip()
        if stem:
            return stem
    fallback = str(fallback_role or "").strip()
    return fallback or "UnknownRef"


def build_cluster_group_key(row: Row, args: argparse.Namespace) -> Tuple[str, str, str]:
    if str(getattr(args, "group_by", "script_role")) == "backend_ref":
        return (
            str(getattr(args, "aggregate_script_id", "ALL_SCRIPTS_BY_REF")),
            row.backend_name,
            ref_group_label(row.ref_wav, row.role),
        )
    return (row.script_id, row.backend_name, row.role)


def build_report_group_key(row: Row, args: argparse.Namespace) -> Tuple[str, str, str]:
    if str(getattr(args, "group_by", "script_role")) == "backend_ref":
        return (
            str(getattr(args, "aggregate_script_id", "ALL_SCRIPTS_BY_REF")),
            row.backend_name,
            ref_group_label(row.ref_wav, row.role),
        )
    return (row.script_id, row.backend_name, "")


# ─── Plotting ──────────────────────────────────────────────────────────────────

def configure_plot_fonts(warnings: List[str]) -> None:
    if plt is None:
        return
    try:
        from matplotlib import font_manager
        for fp in [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/local/share/fonts/truetype/HarmonyOS_Sans/HarmonyOS_Sans_SC_Regular.ttf",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ]:
            if os.path.isfile(fp):
                try:
                    font_manager.fontManager.addfont(fp)
                    name = font_manager.FontProperties(fname=fp).get_name()
                    if name:
                        plt.rcParams["font.family"] = "sans-serif"
                        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
                        plt.rcParams["axes.unicode_minus"] = False
                        return
                except Exception:
                    continue
    except Exception as e:
        warnings.append(f"font_config_failed: {e}")


def make_plots(
    rows: List[Row],
    detected: List[Dict[str, Any]],
    cluster_results: Dict[Tuple[str, str, str], ClusterResult],
    out_dir: str,
    args: argparse.Namespace,
    warnings: List[str],
    centroid_high: float,
    centroid_med: float,
    local_high: float,
    local_med: float,
) -> Dict[str, str]:
    if plt is None:
        warnings.append("matplotlib_not_available")
        return {}

    configure_plot_fonts(warnings)
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    out: Dict[str, str] = {}
    palette = {"orange": "#F58518", "red": "#E45756"}

    def _project_embeddings_2d(embeddings: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not embeddings:
            return (
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
            )
        mat = np.stack(embeddings, axis=0).astype(np.float32)
        if mat.shape[0] == 1:
            mean = np.mean(mat, axis=0, keepdims=False)
            basis = np.zeros((mat.shape[1], 2), dtype=np.float32)
            if mat.shape[1] > 0:
                basis[0, 0] = 1.0
            if mat.shape[1] > 1:
                basis[1, 1] = 1.0
            return np.zeros((1, 2), dtype=np.float32), mean.astype(np.float32), basis
        centered = mat - np.mean(mat, axis=0, keepdims=True)
        try:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            basis = vt[:2].T
            proj = centered @ basis
        except np.linalg.LinAlgError:
            basis = np.zeros((centered.shape[1], 2), dtype=np.float32)
            if centered.shape[1] > 0:
                basis[0, 0] = 1.0
            if centered.shape[1] > 1:
                basis[1, 1] = 1.0
            proj = centered[:, :2] if centered.shape[1] >= 2 else np.pad(centered, ((0, 0), (0, 2 - centered.shape[1])))
        if proj.shape[1] < 2:
            proj = np.pad(proj, ((0, 0), (0, 2 - proj.shape[1])))
        mean = np.mean(mat, axis=0, keepdims=False).astype(np.float32)
        basis = basis.astype(np.float32)
        return proj.astype(np.float32), mean, basis

    try:
        cluster_rows = [r for r in rows if r.embedding is not None]
        if cluster_rows:
            cluster_plot = os.path.join(plots_dir, "cluster_scatter.png")
            proj, proj_mean, proj_basis = _project_embeddings_2d([r.embedding for r in cluster_rows if r.embedding is not None])
            detected_map = {
                (str(d.get("script_id", "")), str(d.get("backend_name", "")), str(d.get("role", "")), str(d.get("line_id", ""))): str(d.get("level", ""))
                for d in detected
            }
            fig, ax = plt.subplots(figsize=(11, 9))
            if str(getattr(args, "group_by", "script_role")) == "backend_ref":
                pass_idxs = [i for i, r in enumerate(cluster_rows) if r.quality_class == "PASS"]
                short_idxs = [i for i, r in enumerate(cluster_rows) if r.quality_class == "SHORT_SPEECH"]
                bad_idxs = [i for i, r in enumerate(cluster_rows) if r.quality_class == "BAD_AUDIO"]

                if pass_idxs:
                    ax.scatter(
                        [float(proj[i, 0]) for i in pass_idxs],
                        [float(proj[i, 1]) for i in pass_idxs],
                        s=42,
                        alpha=0.72,
                        color="#4C78A8",
                        label="PASS",
                        edgecolors="white",
                        linewidths=0.4,
                    )
                if short_idxs:
                    ax.scatter(
                        [float(proj[i, 0]) for i in short_idxs],
                        [float(proj[i, 1]) for i in short_idxs],
                        s=38,
                        alpha=0.65,
                        color="#B8B8B8",
                        label="SHORT_SPEECH",
                        edgecolors="white",
                        linewidths=0.4,
                    )
                if bad_idxs:
                    ax.scatter(
                        [float(proj[i, 0]) for i in bad_idxs],
                        [float(proj[i, 1]) for i in bad_idxs],
                        s=48,
                        alpha=0.85,
                        color="#7F7F7F",
                        marker="x",
                        label="BAD_AUDIO",
                    )

                for point_idx, row in enumerate(cluster_rows):
                    key = (row.script_id, row.backend_name, row.role, row.line_id)
                    level = detected_map.get(key, "")
                    if level not in {"HIGH", "MEDIUM"}:
                        continue
                    px = float(proj[point_idx, 0])
                    py = float(proj[point_idx, 1])
                    edge_color = palette["red"] if level == "HIGH" else palette["orange"]
                    ax.scatter([px], [py], s=180, facecolors="none", edgecolors=edge_color, linewidths=2.2, zorder=6)
                    ax.annotate(
                        row.line_id,
                        xy=(px, py),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=8.5,
                        color="black",
                        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.55, "edgecolor": "none"},
                    )

                cr = next(iter(cluster_results.values())) if len(cluster_results) == 1 else None
                if cr is not None and cr.centroid is not None and cr.centroid.ndim == 1 and cr.centroid.size == proj_basis.shape[0]:
                    centroid_2d = (cr.centroid.astype(np.float32) - proj_mean) @ proj_basis
                    cx = float(centroid_2d[0]) if centroid_2d.shape[0] > 0 else 0.0
                    cy = float(centroid_2d[1]) if centroid_2d.shape[0] > 1 else 0.0
                    ax.scatter([cx], [cy], s=220, marker="X", color="#111111", edgecolors="white", linewidths=0.8, zorder=7, label="centroid")

                    proj_dists: List[Tuple[float, float]] = []
                    for i, row in enumerate(cluster_rows):
                        if row.sim_to_centroid is None:
                            continue
                        dx = float(proj[i, 0] - cx)
                        dy = float(proj[i, 1] - cy)
                        proj_dists.append((float(row.sim_to_centroid), float(np.sqrt(dx * dx + dy * dy))))

                    def _radius_for_threshold(threshold: Optional[float]) -> Optional[float]:
                        if threshold is None or not proj_dists:
                            return None
                        kept = [dist for sim, dist in proj_dists if sim >= float(threshold)]
                        if kept:
                            return float(np.quantile(np.asarray(kept, dtype=np.float32), 0.9))
                        return None

                    med_radius = _radius_for_threshold(cr.adaptive_med)
                    high_radius = _radius_for_threshold(cr.adaptive_high)
                    if med_radius is not None and med_radius > 0:
                        med_circle = plt.Circle((cx, cy), med_radius, fill=False, linestyle="--", linewidth=1.6, edgecolor="#52C41A", alpha=0.9)
                        ax.add_patch(med_circle)
                        ax.annotate("NORMAL/MED", xy=(cx + med_radius, cy), xytext=(6, -4), textcoords="offset points", fontsize=8, color="#389E0D")
                    if high_radius is not None and high_radius > 0:
                        high_circle = plt.Circle((cx, cy), high_radius, fill=False, linestyle="-.", linewidth=1.8, edgecolor="#FA8C16", alpha=0.95)
                        ax.add_patch(high_circle)
                        ax.annotate("MED/HIGH", xy=(cx + high_radius, cy), xytext=(6, 8), textcoords="offset points", fontsize=8, color="#D46B08")
                ax.set_title("Cluster Scatter by Ref Group (Part4 / PCA 2D)")
            else:
                role_to_indices: Dict[str, List[int]] = defaultdict(list)
                for idx, r in enumerate(cluster_rows):
                    role_to_indices[r.role or "Unknown"].append(idx)
                cluster_palette = plt.get_cmap("tab20", max(1, len(role_to_indices)))
                for ridx, role in enumerate(sorted(role_to_indices.keys())):
                    idxs = role_to_indices[role]
                    xs = [float(proj[i, 0]) for i in idxs]
                    ys = [float(proj[i, 1]) for i in idxs]
                    ax.scatter(
                        xs,
                        ys,
                        s=56,
                        alpha=0.84,
                        color=cluster_palette(ridx),
                        label=role,
                        edgecolors="white",
                        linewidths=0.6,
                    )
                    for point_idx in idxs:
                        row = cluster_rows[point_idx]
                        key = (row.script_id, row.backend_name, row.role, row.line_id)
                        level = detected_map.get(key, "")
                        px = float(proj[point_idx, 0])
                        py = float(proj[point_idx, 1])
                        if level in {"HIGH", "MEDIUM"}:
                            edge_color = palette["red"] if level == "HIGH" else palette["orange"]
                            ax.scatter([px], [py], s=180, facecolors="none", edgecolors=edge_color, linewidths=2.2, zorder=6)
                        ax.annotate(
                            row.line_id,
                            xy=(px, py),
                            xytext=(4, 4),
                            textcoords="offset points",
                            fontsize=8.5,
                            color="black",
                            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.55, "edgecolor": "none"},
                        )
                    cr = cluster_results.get((cluster_rows[idxs[0]].script_id, cluster_rows[idxs[0]].backend_name, role))
                    if cr is None and len(cluster_results) == 1:
                        cr = next(iter(cluster_results.values()))
                    if cr is not None and cr.centroid is not None and cr.centroid.ndim == 1 and cr.centroid.size == proj_basis.shape[0]:
                        centroid_2d = (cr.centroid.astype(np.float32) - proj_mean) @ proj_basis
                        cx = float(centroid_2d[0]) if centroid_2d.shape[0] > 0 else 0.0
                        cy = float(centroid_2d[1]) if centroid_2d.shape[0] > 1 else 0.0
                        ax.scatter([cx], [cy], s=180, marker="X", color=cluster_palette(ridx), edgecolors="black", linewidths=1.0, zorder=7)

                        proj_dists: List[Tuple[float, float]] = []
                        for i in idxs:
                            row = cluster_rows[i]
                            if row.sim_to_centroid is None:
                                continue
                            dx = float(proj[i, 0] - cx)
                            dy = float(proj[i, 1] - cy)
                            proj_dists.append((float(row.sim_to_centroid), float(np.sqrt(dx * dx + dy * dy))))

                        def _radius_for_threshold(threshold: Optional[float]) -> Optional[float]:
                            if threshold is None or not proj_dists:
                                return None
                            kept = [dist for sim, dist in proj_dists if sim >= float(threshold)]
                            if kept:
                                return float(np.quantile(np.asarray(kept, dtype=np.float32), 0.9))
                            return None

                        med_radius = _radius_for_threshold(cr.adaptive_med)
                        high_radius = _radius_for_threshold(cr.adaptive_high)
                        if med_radius is not None and med_radius > 0:
                            med_circle = plt.Circle((cx, cy), med_radius, fill=False, linestyle="--", linewidth=1.6, edgecolor="#52C41A", alpha=0.9)
                            ax.add_patch(med_circle)
                            ax.annotate("NORMAL/MED", xy=(cx + med_radius, cy), xytext=(6, -4), textcoords="offset points", fontsize=8, color="#389E0D")
                        if high_radius is not None and high_radius > 0:
                            high_circle = plt.Circle((cx, cy), high_radius, fill=False, linestyle="-.", linewidth=1.8, edgecolor="#FA8C16", alpha=0.95)
                            ax.add_patch(high_circle)
                            ax.annotate("MED/HIGH", xy=(cx + high_radius, cy), xytext=(6, 8), textcoords="offset points", fontsize=8, color="#D46B08")
                ax.set_title("Cluster Scatter by Role (Part4 / PCA 2D)")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(alpha=0.28, linestyle="--", linewidth=0.8)
            ax.legend(loc="best", framealpha=0.9)
            fig.tight_layout()
            fig.savefig(cluster_plot, dpi=160)
            plt.close(fig)
            out["cluster_scatter"] = cluster_plot

        # Per group timeline: sim_to_centroid over seq_idx / aggregate order.
        grouped: Dict[Tuple[str, str, str], List[Row]] = defaultdict(list)
        for r in rows:
            if r.sim_to_centroid is not None:
                grouped[build_cluster_group_key(r, args)].append(r)
        timeline_dir = os.path.join(plots_dir, "timelines")
        os.makedirs(timeline_dir, exist_ok=True)
        detected_set = {(d["script_id"], d["backend_name"], d["role"], d["line_id"]) for d in detected}

        for (script_id, backend_name, group_label), arr in grouped.items():
            if len(arr) < 2:
                continue
            if str(args.group_by) == "backend_ref":
                arr.sort(key=lambda x: (x.script_id, x.seq_idx, row_line_sort_value(x.line_id)))
                xs = list(range(1, len(arr) + 1))
            else:
                arr.sort(key=lambda x: x.seq_idx)
                xs = [r.seq_idx for r in arr]
            centroid_vals = [r.sim_to_centroid for r in arr]
            prev_vals = [r.sim_prev if r.sim_prev is not None else np.nan for r in arr]
            cr = cluster_results.get((script_id, backend_name, group_label))
            if (
                cr is not None
                and cr.adaptive_high is not None
                and cr.adaptive_med is not None
                and int(cr.dominant_size or 0) >= 2
            ):
                th_high = float(cr.adaptive_high)
                th_med = float(cr.adaptive_med)
                th_source = "adaptive"
            else:
                th_high = float(centroid_high)
                th_med = float(centroid_med)
                th_source = "fixed"
            if th_high > th_med:
                th_high, th_med = th_med, th_high

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

            # Top: sim_to_centroid
            ax1.plot(xs, centroid_vals, marker="o", markersize=4, linewidth=1.5,
                     color="#2F54EB", label="sim_to_centroid")
            ax1.axhline(th_high, color=palette["red"], linestyle="-.", linewidth=1.6, alpha=0.95, label=f"HIGH ({th_source})")
            ax1.axhline(th_med, color=palette["orange"], linestyle="--", linewidth=1.6, alpha=0.95, label=f"MED ({th_source})")
            # Mark quality classes
            has_short_label = False
            has_bad_label = False
            for r in arr:
                if r.quality_class == "SHORT_SPEECH":
                    ax1.scatter(
                        [r.seq_idx],
                        [r.sim_to_centroid or 0],
                        s=42,
                        facecolors="none",
                        edgecolors=palette["orange"],
                        marker="o",
                        linewidths=1.2,
                        zorder=6,
                        label="SHORT_SPEECH" if not has_short_label else None,
                    )
                    has_short_label = True
                elif r.quality_class == "BAD_AUDIO":
                    ax1.scatter(
                        [r.seq_idx],
                        [r.sim_to_centroid or 0],
                        s=46,
                        c="gray",
                        marker="x",
                        zorder=6,
                        alpha=0.85,
                        label="BAD_AUDIO" if not has_bad_label else None,
                    )
                    has_bad_label = True
            # Mark detected
            for r in arr:
                key = (r.script_id, r.backend_name, r.role, r.line_id)
                if key in detected_set:
                    det_info = next((d for d in detected if d["script_id"] == r.script_id
                                    and d["backend_name"] == backend_name
                                    and d["role"] == r.role and d["line_id"] == r.line_id), None)
                    if det_info:
                        if det_info["level"] == "HIGH":
                            color = "#F5222D"
                        elif det_info["level"] == "MEDIUM":
                            color = "#FA8C16"
                        else:
                            color = "#1677FF"
                        ax1.scatter([r.seq_idx], [r.sim_to_centroid or 0], s=60, c=color,
                                    edgecolors="white", linewidths=0.8, zorder=8)
                        tag = f"{r.line_id}/{det_info['level']}"
                        if det_info.get("gate_override"):
                            tag += "*"
                        ax1.annotate(tag,
                                     xy=(r.seq_idx, r.sim_to_centroid or 0),
                                     xytext=(0, 10), textcoords="offset points",
                                     fontsize=8, ha="center", color=color)

            ax1.set_title(
                f"{script_id} | {backend_name} | {group_label} — sim_to_centroid timeline "
                f"(th_high={th_high:.3f}, th_med={th_med:.3f}, {th_source})"
            )
            ax1.set_ylabel("sim_to_centroid")
            ax1.set_ylim(0, 1.05)
            ax1.grid(alpha=0.25)
            ax1.legend(loc="lower right")

            # Bottom: sim_prev for context
            ax2.plot(xs, prev_vals, marker="s", markersize=3, linewidth=1.2,
                     color="#13C2C2", label="sim_prev", alpha=0.8)
            ax2.set_ylabel("sim_prev")
            ax2.set_xlabel("seq_idx")
            ax2.set_ylim(0, 1.05)
            ax2.grid(alpha=0.25)
            ax2.legend(loc="lower right")

            fig.tight_layout()
            p = os.path.join(timeline_dir, f"{safe_path_part(script_id)}__{safe_path_part(backend_name)}__{safe_path_part(group_label)}.png")
            fig.savefig(p, dpi=160)
            plt.close(fig)

        out["timelines_dir"] = timeline_dir

    except Exception as e:
        warnings.append(f"plot_error: {e}")

    return out


# ─── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    if not os.path.isdir(args.sim_root):
        raise SystemExit(f"sim_root not found: {args.sim_root}")

    sim_files = collect_sim_files(args.sim_root)
    if not sim_files:
        raise SystemExit(f"No sim JSON found under: {args.sim_root}")

    warnings: List[str] = []
    rows: List[Row] = []
    sim_objects: Dict[str, dict] = {}
    tts_cache: Dict[str, Tuple[Dict[str, str], Dict[Tuple[str, str], str], Dict[str, str]]] = {}

    # ── Phase 1: Load all rows from sim reports ────────────────────────────────
    print("[Phase 1] Loading sim reports...")
    for sim_path in sim_files:
        try:
            sim_obj = load_json(sim_path)
            sim_objects[sim_path] = sim_obj
        except Exception as e:
            warnings.append(f"load_failed: {sim_path} ({e})")
            continue

        tts_path = str(sim_obj.get("script", "")).strip()
        audio_dir = str(sim_obj.get("audio_dir", "")).strip()
        if not tts_path or not os.path.isfile(tts_path) or not audio_dir:
            warnings.append(f"skip_incomplete: {sim_path}")
            continue
        backend_name = resolve_backend_name(sim_path, tts_path)

        if tts_path not in tts_cache:
            try:
                tts_cache[tts_path] = load_tts_context(tts_path)
            except Exception as e:
                warnings.append(f"tts_load_failed: {tts_path} ({e})")
                continue
        role_ref_map, text_map, line_ref_map = tts_cache[tts_path]

        script_id = resolve_script_id(sim_path, tts_path)

        for idx, r in enumerate(sim_obj.get("results", []), start=1):
            if not isinstance(r, dict):
                continue
            line_id = str(r.get("id", idx)).strip() or str(idx)
            role_raw = str(r.get("role", "")).strip()
            role, src_wav = resolve_row_audio_and_role(audio_dir, line_id, role_raw)
            if not role:
                role = (
                    _role_from_ref_wav(line_ref_map.get(norm_line_id(line_id), ""))
                    or _role_from_ref_wav(line_ref_map.get(line_id, ""))
                )
            if not role:
                role = role_raw or "Unknown"

            seq_idx = int(r["seq_idx"]) if str(r.get("seq_idx", "")).isdigit() else idx
            line_norm = norm_line_id(line_id)
            ref_wav = (
                role_ref_map.get(role, "")
                or line_ref_map.get(line_norm, "")
                or line_ref_map.get(line_id, "")
            )

            rows.append(Row(
                sim_path=sim_path,
                script_id=script_id,
                backend_name=backend_name,
                tts_ready_path=tts_path,
                audio_dir=audio_dir,
                seq_idx=seq_idx,
                line_id=line_id,
                role=role,
                sim_prev=to_float_or_none(r.get("sim_prev")),
                sim_global=to_float_or_none(r.get("sim_global", r.get("sim_ref"))),
                sim_ref=to_float_or_none(r.get("sim_global", r.get("sim_ref"))),
                sim_context=to_float_or_none(r.get("sim_context")),
                target_text=resolve_text(text_map, line_id, role),
                src_wav=src_wav,
                ref_wav=ref_wav,
            ))

    print(f"  Loaded {len(rows)} rows from {len(sim_files)} sim files.")

    # ── Phase 2: Quality gating ────────────────────────────────────────────────
    print("[Phase 2] Quality gating...")
    for row in rows:
        apply_quality_gate(row, args)

    n_gated = sum(1 for r in rows if r.quality_class == "BAD_AUDIO")
    class_counts = Counter(r.quality_class for r in rows)
    print(
        "  Quality classes:"
        f" PASS={class_counts.get('PASS', 0)},"
        f" SHORT_SPEECH={class_counts.get('SHORT_SPEECH', 0)},"
        f" BAD_AUDIO={class_counts.get('BAD_AUDIO', 0)}"
    )
    if n_gated > 0:
        reason_counts: Counter = Counter()
        for r in rows:
            if r.quality_class != "BAD_AUDIO":
                continue
            for part in r.quality_reason.split("; "):
                tag = part.split("(")[0] if "(" in part else part
                reason_counts[tag] += 1
        for reason, cnt in reason_counts.most_common():
            print(f"    {reason}: {cnt}")

    # ── Phase 3: Obtain embeddings ─────────────────────────────────────────────
    print("[Phase 3] Obtaining embeddings...")
    ensure_embeddings(rows, sim_objects, warnings, args)

    n_with_emb = sum(1 for r in rows if r.embedding is not None)
    if n_with_emb == 0:
        print("  No real embeddings available, building proxy from sim_ref_all...")
        build_proxy_embeddings(rows, warnings)
        n_with_emb = sum(1 for r in rows if r.embedding is not None)

    print(f"  Embeddings available: {n_with_emb}/{len(rows)}")

    # ── Phase 4: Cluster per role ──────────────────────────────────────────────
    print("[Phase 4] Clustering per role...")
    grouped: Dict[Tuple[str, str, str], List[Row]] = defaultdict(list)
    for r in rows:
        grouped[build_cluster_group_key(r, args)].append(r)

    cluster_results: Dict[Tuple[str, str, str], ClusterResult] = {}
    for key, arr in grouped.items():
        cr = cluster_role_embeddings(
            arr,
            method=args.cluster_method,
            hdbscan_min_size=args.hdbscan_min_size,
            kmeans_k=args.kmeans_k,
        )
        if cr is not None:
            cr = maybe_apply_backend_ref_robust_core(arr, cr, args)
            th_high, th_med, mu, sigma, dom_n = compute_adaptive_thresholds(
                arr,
                cr,
                sigma_high=args.sigma_high,
                sigma_med=args.sigma_med,
            )
            cr.dominant_sim_mu = mu
            cr.dominant_sim_sigma = sigma
            cr.adaptive_high = th_high
            cr.adaptive_med = th_med
            cr.dominant_size = max(cr.dominant_size, dom_n)
            cluster_results[key] = cr

    print(f"  Clustered {len(cluster_results)} role groups.")
    for key, cr in cluster_results.items():
        n_dom = sum(1 for r in grouped[key] if r.is_dominant_cluster)
        n_total = len(grouped[key])
        print(f"    {key[0]}|{key[1]}|{key[2]}: {cr.n_clusters} clusters ({cr.method}), "
              f"dominant={n_dom}/{n_total}, "
              f"mu={cr.dominant_sim_mu if cr.dominant_sim_mu is not None else 0:.4f}, "
              f"sigma={cr.dominant_sim_sigma if cr.dominant_sim_sigma is not None else 0:.4f}, "
              f"th_high={cr.adaptive_high if cr.adaptive_high is not None else 0:.4f}, "
              f"th_med={cr.adaptive_med if cr.adaptive_med is not None else 0:.4f}")

    # Fill per-row normal comparison references before candidate export.
    select_normal_samples(
        rows,
        cluster_results,
        args=args,
        exclusion_window=int(args.positive_exclusion_window),
        top_k=int(args.positive_top_k),
        normals_per_case=int(args.normals_per_case),
    )

    # ── Phase 5: Detect jump candidates ────────────────────────────────────────
    print("[Phase 5] Detecting jump candidates...")
    detected: List[Dict[str, Any]] = []

    for row in rows:
        group_key = build_cluster_group_key(row, args)
        cr = cluster_results.get(group_key)
        if (
            args.threshold_mode == "adaptive"
            and cr is not None
            and cr.adaptive_high is not None
            and cr.adaptive_med is not None
            and int(cr.dominant_size or 0) >= 2
        ):
            threshold_high = float(cr.adaptive_high)
            threshold_med = float(cr.adaptive_med)
            threshold_source = "adaptive"
        else:
            threshold_high = float(args.centroid_high)
            threshold_med = float(args.centroid_med)
            threshold_source = "fixed"

        if threshold_high > threshold_med:
            threshold_high, threshold_med = threshold_med, threshold_high

        result = classify_candidate_cluster(
            row,
            threshold_high=threshold_high,
            threshold_med=threshold_med,
            bad_audio_high_override=bool(args.bad_audio_high_override),
        )
        if result is None:
            continue

        detected.append({
            "script_id": row.script_id,
            "backend_name": row.backend_name,
            "report_script_id": group_key[0],
            "group_label": group_key[2],
            "line_id": row.line_id,
            "seq_idx": row.seq_idx,
            "role": row.role,
            "level": result["level"],
            "score": result["score"],
            "sim_to_centroid": result["sim_to_centroid"],
            "margin_to_second": result.get("margin_to_second"),
            "cluster_label": result["cluster_label"],
            "is_dominant": result["is_dominant"],
            "threshold_mode": args.threshold_mode,
            "threshold_source": threshold_source,
            "threshold_high": threshold_high,
            "threshold_med": threshold_med,
            "dominant_mu": (float(cr.dominant_sim_mu) if cr and cr.dominant_sim_mu is not None else None),
            "dominant_sigma": (float(cr.dominant_sim_sigma) if cr and cr.dominant_sim_sigma is not None else None),
            "sim_prev": row.sim_prev,
            "sim_global": row.sim_global,
            "sim_ref": row.sim_global,
            "sim_context": row.sim_context,
            "target_text": row.target_text,
            "src_wav": row.src_wav,
            "ref_wav": row.ref_wav,
            "quality_ok": row.quality_ok,
            "quality_class": row.quality_class,
            "gate_reason": row.gate_reason,
            "gate_override": bool(result.get("gate_override", False)),
            "duration_sec": row.duration_sec,
            "rms_energy": row.rms_energy,
            "silence_ratio": row.silence_ratio,
            "n_rms_frames": row.n_rms_frames,
            "reason": result["reason"],
            "sim_path": row.sim_path,
            "tts_ready_path": row.tts_ready_path,
            "normal_line_ids": list(row.normal_line_ids),
            "normal_wavs": list(row.normal_wavs),
            "normal_texts": list(row.normal_texts),
        })

    # Sort by score descending
    detected.sort(key=lambda x: -x["score"])

    if args.max_per_script > 0:
        counter: Counter = Counter()
        filtered = []
        for item in detected:
            if counter[(item["script_id"], item["backend_name"])] < args.max_per_script:
                filtered.append(item)
                counter[(item["script_id"], item["backend_name"])] += 1
        detected = filtered

    n_high = sum(1 for d in detected if d["level"] == "HIGH")
    n_med = sum(1 for d in detected if d["level"] == "MEDIUM")
    n_bad_wav = sum(1 for d in detected if d["level"] == "BAD_WAV")
    print(f"  Candidates: {len(detected)} (HIGH={n_high}, MEDIUM={n_med}, BAD_WAV={n_bad_wav})")

    # Role-level stability metrics (Task1 V2.0 continuous Z-score scoring)
    role_stability: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for key, arr in grouped.items():
        script_id, backend_name, group_label = key
        cr = cluster_results.get(key)
        if (
            args.threshold_mode == "adaptive"
            and cr is not None
            and cr.adaptive_high is not None
            and cr.adaptive_med is not None
            and int(cr.dominant_size or 0) >= 2
        ):
            th_high = float(cr.adaptive_high)
            th_med = float(cr.adaptive_med)
            threshold_source = "adaptive"
        else:
            th_high = float(args.centroid_high)
            th_med = float(args.centroid_med)
            threshold_source = "fixed"
        if th_high > th_med:
            th_high, th_med = th_med, th_high

        evaluable = []
        for r in arr:
            if r.sim_to_centroid is None:
                continue
            if r.quality_class in {"PASS", "SHORT_SPEECH"}:
                evaluable.append(r)

        n_total = len(evaluable)
        n_role_high = 0
        n_role_med = 0
        if n_total == 0:
            stability = 0.0
            mean_loss = 0.0
        else:
            for r in evaluable:
                stc = float(r.sim_to_centroid)
                if stc < th_high:
                    n_role_high += 1
                elif stc < th_med:
                    n_role_med += 1

            if cr is not None and cr.dominant_sim_mu is not None and cr.dominant_sim_sigma is not None:
                z_mu = float(cr.dominant_sim_mu)
                z_sigma = float(cr.dominant_sim_sigma)
            else:
                # Fallback only for robustness when dominant-cluster stats are missing.
                # Prefer PASS samples; if unavailable, use all evaluable samples.
                fallback_sims = [
                    float(r.sim_to_centroid)
                    for r in arr
                    if r.sim_to_centroid is not None and r.quality_class == "PASS"
                ]
                if len(fallback_sims) < 1:
                    fallback_sims = [float(r.sim_to_centroid) for r in evaluable]
                z_mu = float(np.mean(fallback_sims)) if fallback_sims else 0.0
                z_sigma = float(np.std(fallback_sims)) if len(fallback_sims) >= 2 else 1e-8

            stability, mean_loss = calculate_continuous_stability_score(
                [float(r.sim_to_centroid) for r in evaluable],
                mu=z_mu,
                sigma=z_sigma,
                alpha=float(args.stability_alpha),
            )

        role_stability[key] = {
            "script_id": script_id,
            "backend_name": backend_name,
            "role": group_label,
            "group_label": group_label,
            "threshold_mode": args.threshold_mode,
            "threshold_source": threshold_source,
            "threshold_high": th_high,
            "threshold_med": th_med,
            "dominant_mu": (float(cr.dominant_sim_mu) if cr and cr.dominant_sim_mu is not None else None),
            "dominant_sigma": (float(cr.dominant_sim_sigma) if cr and cr.dominant_sim_sigma is not None else None),
            "dominant_size": (int(cr.dominant_size) if cr else 0),
            "n_total": n_total,
            "n_high": n_role_high,
            "n_med": n_role_med,
            "pass_count": sum(1 for r in arr if r.quality_class == "PASS"),
            "short_speech_count": sum(1 for r in arr if r.quality_class == "SHORT_SPEECH"),
            "bad_audio_count": sum(1 for r in arr if r.quality_class == "BAD_AUDIO"),
            "override_count": 0,
            "stability_score_model": "continuous_zscore_v2",
            "stability_alpha": float(args.stability_alpha),
            "stability_mean_loss": round(float(mean_loss), 6),
            "stability_score": round(float(stability), 6),
        }

    # ── Phase 6: Prepare candidate export ──────────────────────────────────────
    print("[Phase 6] Preparing candidate export...")

    # ── Phase 7: Export ────────────────────────────────────────────────────────
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_run_dir = os.path.join(args.out_root, run_id)
    os.makedirs(out_run_dir, exist_ok=True)

    print(f"[Phase 7] Exporting to {out_run_dir}...")

    used_dirs: Set[str] = set()
    used_normal_targets: Set[str] = set()
    exported_normal_counts: Dict[Tuple[str, str, str], int] = defaultdict(int)
    level_lists: Dict[str, List[str]] = defaultdict(list)
    export_stats = {"candidate": 0, "missing_audio": 0, "errors": 0}
    grouped_detected: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    grouped_rows: Dict[Tuple[str, str, str], List[Row]] = defaultdict(list)
    for item in detected:
        grouped_detected[(str(item.get("report_script_id", item["script_id"])), item["backend_name"], str(item.get("group_label", "")))].append(item)
    for row in rows:
        grouped_rows[build_report_group_key(row, args)].append(row)
    group_outputs: Dict[str, Dict[str, Any]] = {}

    if not args.dry_run and args.export_mode != "manifest":
        for item in detected:
            report_script_id = str(item.get("report_script_id", item["script_id"]))
            group_label = str(item.get("group_label", "") or "")
            script_safe = safe_path_part(report_script_id)
            backend_safe = safe_path_part(item.get("backend_name", "default"))
            group_root = os.path.join(out_run_dir, script_safe, backend_safe)
            if group_label:
                group_root = os.path.join(group_root, safe_path_part(group_label))
            role_safe = safe_filename_part(item["role"])
            line_norm = norm_line_id(item["line_id"]).zfill(3)
            level_root = os.path.join(group_root, "cases", role_safe, item["level"])
            case_base = os.path.join(level_root, f"{line_norm}.wav")
            case_path = case_base
            if case_path in used_dirs:
                idx = 2
                while os.path.join(level_root, f"{line_norm}__{idx}.wav") in used_dirs:
                    idx += 1
                case_path = os.path.join(level_root, f"{line_norm}__{idx}.wav")
            used_dirs.add(case_path)
            item["case_dir"] = level_root
            item["case_wav"] = case_path

            os.makedirs(level_root, exist_ok=True)
            try:
                if os.path.isfile(item["src_wav"]):
                    copy_or_link(item["src_wav"], case_path, args.export_mode)
                    export_stats["candidate"] += 1
                    level_lists[level_root].append(
                        f"{os.path.basename(case_path)}\t{str(item.get('target_text', '')).strip()}"
                    )
                else:
                    export_stats["missing_audio"] += 1

                normal_root = os.path.join(group_root, "cases", role_safe, "NORMAL")
                os.makedirs(normal_root, exist_ok=True)
                normal_group_key = (
                    report_script_id,
                    item.get("backend_name", "default"),
                    group_label,
                    item["role"],
                )
                for normal_line_id, normal_wav in zip(item.get("normal_line_ids", []), item.get("normal_wavs", [])):
                    if exported_normal_counts[normal_group_key] >= int(args.normals_per_case):
                        break
                    if not normal_wav:
                        continue
                    normal_line_norm = norm_line_id(normal_line_id).zfill(3)
                    normal_target = os.path.join(normal_root, f"{normal_line_norm}.wav")
                    if normal_target in used_normal_targets:
                        continue
                    if os.path.isfile(normal_wav):
                        copy_or_link(normal_wav, normal_target, args.export_mode)
                        used_normal_targets.add(normal_target)
                        exported_normal_counts[normal_group_key] += 1
                    else:
                        export_stats["missing_audio"] += 1
            except Exception as e:
                export_stats["errors"] += 1
                warnings.append(f"export_error: {case_path} ({e})")

        for level_root, lines in level_lists.items():
            try:
                def _line_sort_key(s: str) -> Tuple[int, str]:
                    name = str(s).split("\t", 1)[0].strip()
                    stem = os.path.splitext(name)[0]
                    try:
                        return (int(stem), name)
                    except Exception:
                        return (10**9, name)

                with open(os.path.join(level_root, "list.txt"), "w", encoding="utf-8") as f:
                    for line in sorted(lines, key=_line_sort_key):
                        f.write(line + "\n")
            except Exception as e:
                export_stats["errors"] += 1
                warnings.append(f"export_error: {level_root}/list.txt ({e})")

    # ── Phase 8: Plots ─────────────────────────────────────────────────────────
    print("[Phase 8] Generating plots...")
    for key in sorted(set(grouped_rows.keys()) | set(grouped_detected.keys())):
        script_id, backend_name, group_label = key
        script_safe = safe_path_part(script_id)
        backend_safe = safe_path_part(backend_name)
        group_root = os.path.join(out_run_dir, script_safe, backend_safe)
        if group_label:
            group_root = os.path.join(group_root, safe_path_part(group_label))
        report_root = os.path.join(group_root, "report")
        os.makedirs(report_root, exist_ok=True)

        group_rows = grouped_rows.get(key, [])
        group_detected = grouped_detected.get(key, [])
        group_cluster_results = {
            cluster_key: cr
            for cluster_key, cr in cluster_results.items()
            if cluster_key[0] == script_id and cluster_key[1] == backend_name and cluster_key[2] == group_label
        }
        group_role_stats = [
            role_stability[cluster_key]
            for cluster_key in sorted(group_cluster_results.keys(), key=lambda x: x[2])
            if cluster_key in role_stability
        ]
        group_n_total = sum(int(s.get("n_total", 0)) for s in group_role_stats)
        if group_n_total > 0:
            group_stability_score = float(
                sum(float(s.get("stability_score", 0.0)) * int(s.get("n_total", 0)) for s in group_role_stats)
                / group_n_total
            )
        else:
            group_stability_score = 0.0
        group_plots = make_plots(
            group_rows,
            group_detected,
            group_cluster_results,
            group_root,
            args,
            warnings,
            centroid_high=args.centroid_high,
            centroid_med=args.centroid_med,
            local_high=args.local_high,
            local_med=args.local_med,
        )

        group_summary = {
            "run_id": run_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "script_id": script_id,
            "backend_name": backend_name,
            "group_label": group_label,
            "group_by": str(args.group_by),
            "method": "cluster-based (v2)",
            "args": {k: v for k, v in vars(args).items()},
            "stats": {
                "rows_total": len(group_rows),
                "candidates_total": len(group_detected),
                "candidates_high": sum(1 for d in group_detected if d["level"] == "HIGH"),
                "candidates_medium": sum(1 for d in group_detected if d["level"] == "MEDIUM"),
                "candidates_bad_wav": sum(1 for d in group_detected if d["level"] == "BAD_WAV"),
                "override_count": sum(1 for d in group_detected if bool(d.get("gate_override", False))),
                "pass_count": sum(1 for r in group_rows if r.quality_class == "PASS"),
                "short_speech_count": sum(1 for r in group_rows if r.quality_class == "SHORT_SPEECH"),
                "bad_audio_count": sum(1 for r in group_rows if r.quality_class == "BAD_AUDIO"),
                "candidate_ratio": len(group_detected) / len(group_rows) if group_rows else 0,
                "stability_score": round(group_stability_score, 6),
                "role_count": len(group_role_stats),
            },
            "role_metrics": group_role_stats,
            "plots": group_plots,
            "warnings": warnings,
        }
        write_json(os.path.join(report_root, "summary.json"), group_summary)
        write_jsonl(os.path.join(report_root, "jump_candidates.jsonl"), group_detected)
        group_outputs[f"{script_id}|{backend_name}|{group_label}"] = {
            "group_root": group_root,
            "report_dir": report_root,
            "plots": group_plots,
            "candidates": len(group_detected),
            "group_label": group_label,
        }

    # ── Write summary and outputs ──────────────────────────────────────────────
    all_role_stats = list(role_stability.values())
    total_role_sentences = sum(int(s.get("n_total", 0)) for s in all_role_stats)
    if total_role_sentences > 0:
        run_stability_score = float(
            sum(float(s.get("stability_score", 0.0)) * int(s.get("n_total", 0)) for s in all_role_stats)
            / total_role_sentences
        )
    else:
        run_stability_score = 0.0

    run_summary = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "cluster-based (v2)",
        "args": {k: v for k, v in vars(args).items()},
        "stats": {
            "sim_files": len(sim_files),
            "rows_total": len(rows),
            "quality_gated_out": n_gated,
            "pass_count": sum(1 for r in rows if r.quality_class == "PASS"),
            "short_speech_count": sum(1 for r in rows if r.quality_class == "SHORT_SPEECH"),
            "bad_audio_count": sum(1 for r in rows if r.quality_class == "BAD_AUDIO"),
            "embeddings_available": n_with_emb,
            "roles_clustered": len(cluster_results),
            "candidates_total": len(detected),
            "candidates_high": n_high,
            "candidates_medium": n_med,
            "candidates_bad_wav": n_bad_wav,
            "override_count": sum(1 for d in detected if bool(d.get("gate_override", False))),
            "candidate_ratio": len(detected) / len(rows) if rows else 0,
            "stability_score": round(run_stability_score, 6),
            "stability_score_model": "continuous_zscore_v2",
            "stability_alpha": float(args.stability_alpha),
            "roles_scored": len(all_role_stats),
            "role_sentence_total": total_role_sentences,
            "export": export_stats,
        },
        "cluster_info": {
            f"{k[0]}|{k[1]}|{k[2]}": {
                "n_clusters": cr.n_clusters,
                "method": cr.method,
                "dominant_label": cr.dominant_label,
                "dominant_size": cr.dominant_size,
                "dominant_mu": cr.dominant_sim_mu,
                "dominant_sigma": cr.dominant_sim_sigma,
                "adaptive_high": cr.adaptive_high,
                "adaptive_med": cr.adaptive_med,
            }
            for k, cr in cluster_results.items()
        },
        "role_metrics": all_role_stats,
        "groups": group_outputs,
        "warnings": warnings,
    }

    write_json(os.path.join(out_run_dir, "run_summary.json"), run_summary)

    print("=" * 68)
    print(f"run_id: {run_id}")
    print(f"method: cluster-based | cluster_alg={args.cluster_method}")
    if args.threshold_mode == "adaptive":
        print(f"thresholds: mode=adaptive (high=mu-{args.sigma_high}*sigma, med=mu-{args.sigma_med}*sigma)")
    else:
        print(f"thresholds: mode=fixed centroid_high={args.centroid_high}, centroid_med={args.centroid_med}")
    print(f"            local_high={args.local_high}, local_med={args.local_med} (for diagnostics only)")
    print(f"quality_gate: min_dur={args.min_duration}s, min_rms={args.min_rms}, "
          f"max_silence={args.max_silence_ratio}, "
          f"extreme_short={args.extreme_short_sec}, short_rms_min={args.short_rms_min}, "
          f"short_max_silence={args.short_max_silence}, bad_override={args.bad_audio_high_override}")
    print(f"candidates: {len(detected)} (HIGH={n_high}, MEDIUM={n_med}, BAD_WAV={n_bad_wav}) / {len(rows)} total")
    print(f"stability_score: {run_stability_score:.6f} "
          f"(model=continuous_zscore_v2, alpha={args.stability_alpha})")
    print(f"output: {out_run_dir}")
    print("=" * 68)


if __name__ == "__main__":
    main()
