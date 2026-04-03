import argparse
import collections
import glob
import json
import os
import re
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
from scenetts_bench.paths import BENCHMARK_OUTPUT_ROOT

ISCOT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Reuse IndexTTS's speaker encoder backend (CAMPPlus).
INDEX_TTS_ROOT = os.getenv("SCENETTS_BENCH_INDEX_TTS_ROOT", os.getenv("INDEX_TTS_ROOT", ""))
if os.path.isdir(INDEX_TTS_ROOT) and INDEX_TTS_ROOT not in sys.path:
    sys.path.insert(0, INDEX_TTS_ROOT)
if os.path.isdir(INDEX_TTS_ROOT):
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(INDEX_TTS_ROOT, "checkpoints/hf_cache"))

from huggingface_hub import hf_hub_download
try:
    from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
except Exception:
    CAMPPlus = None

try:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
except Exception:
    plt = None

warnings.filterwarnings("ignore", category=UserWarning)


def safe_filename_part(text: str) -> str:
    cleaned = re.sub(r"\s+", "_", text.strip())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "Unknown"


def configure_matplotlib_fonts() -> None:
    if plt is None:
        return
    candidate_fonts = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "PingFang SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in candidate_fonts if name in installed]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    # Improve readability in generated reports.
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.titlesize"] = 15
    plt.rcParams["axes.labelsize"] = 13
    plt.rcParams["xtick.labelsize"] = 11
    plt.rcParams["ytick.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 11


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def load_audio_mono(audio_path: str, sr: int = 16000) -> np.ndarray:
    wav_t, src_sr = torchaudio.load(audio_path)
    if wav_t.numel() == 0:
        return np.zeros(1, dtype=np.float32)
    if wav_t.size(0) > 1:
        wav_t = torch.mean(wav_t, dim=0, keepdim=True)
    if src_sr != sr:
        wav_t = torchaudio.functional.resample(wav_t, src_sr, sr)
    return wav_t.squeeze(0).cpu().numpy().astype(np.float32)


def get_runtime_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class CampplusSpeakerEmbedder:
    """Speaker embedding backend based on CAMPPlus model."""

    def __init__(self, device: Optional[str] = None, local_only: bool = True) -> None:
        if CAMPPlus is None:
            raise RuntimeError(
                "CAMPPlus backend is unavailable. Install IndexTTS dependencies or set "
                "SCENETTS_BENCH_INDEX_TTS_ROOT to a valid checkout."
            )
        self.device = device or get_runtime_device()
        ckpt_path = self._resolve_checkpoint(local_only=local_only)
        model = CAMPPlus(feat_dim=80, embedding_size=192)
        state_dict = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict)
        self.model = model.to(self.device)
        self.model.eval()
        self.embedding_dim = 192
        self.ckpt_path = ckpt_path

    @staticmethod
    def _resolve_checkpoint(local_only: bool = True) -> str:
        # Prefer local IndexTTS cache path first.
        local_candidates = glob.glob(
            os.path.join(
                INDEX_TTS_ROOT,
                "checkpoints/hf_cache/models--funasr--campplus/snapshots/*/campplus_cn_common.bin",
            )
        )
        if local_candidates:
            return sorted(local_candidates)[-1]

        return hf_hub_download(
            repo_id="funasr/campplus",
            filename="campplus_cn_common.bin",
            local_files_only=local_only,
        )

    @torch.no_grad()
    def extract_embedding(self, audio_path: str) -> np.ndarray:
        wav = load_audio_mono(audio_path, sr=16000)
        if wav.size == 0:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        wav_t = torch.from_numpy(wav).float().unsqueeze(0).to(self.device)
        feat = torchaudio.compliance.kaldi.fbank(
            wav_t,
            num_mel_bins=80,
            dither=0,
            sample_frequency=16000,
        )
        if feat.numel() == 0:
            return np.zeros(self.embedding_dim, dtype=np.float32)

        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = self.model(feat.unsqueeze(0))
        emb_np = emb.squeeze().detach().cpu().numpy().astype(np.float32)
        if emb_np.ndim != 1:
            emb_np = emb_np.reshape(-1)
        return emb_np


def build_role_ref_map(characters: Any) -> Dict[str, str]:
    role_ref_map: Dict[str, str] = {}
    if not isinstance(characters, list):
        return role_ref_map
    for item in characters:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        ref_wav = str(item.get("ref_wav", "")).strip()
        if name:
            role_ref_map[name] = ref_wav
    return role_ref_map


def find_prev_next_same_role(data: List[Dict[str, Any]], idx: int, role: str) -> Tuple[Optional[int], Optional[int]]:
    prev_idx: Optional[int] = None
    next_idx: Optional[int] = None
    for i in range(idx - 1, -1, -1):
        if str(data[i].get("role", "")).strip() == role:
            prev_idx = i
            break
    for i in range(idx + 1, len(data)):
        if str(data[i].get("role", "")).strip() == role:
            next_idx = i
            break
    return prev_idx, next_idx


def build_line_wav_path(audio_dir: str, line_id: str, role: str) -> str:
    return os.path.join(audio_dir, f"{line_id.zfill(3)}_{safe_filename_part(role)}.wav")


def _line_id_candidates(line_id: str) -> List[str]:
    lid_raw = str(line_id or "").strip()
    candidates: List[str] = []
    if lid_raw:
        candidates.append(lid_raw)
        if lid_raw.isdigit():
            candidates.append(lid_raw.zfill(3))
    try:
        lid_int = str(int(lid_raw))
        candidates.append(lid_int)
        candidates.append(lid_int.zfill(3))
    except Exception:
        pass
    out: List[str] = []
    seen = set()
    for lid in candidates:
        if lid in seen:
            continue
        seen.add(lid)
        out.append(lid)
    return out


def _infer_role_from_wav_path(wav_path: str) -> str:
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    if "_" not in stem:
        return ""
    return stem.split("_", 1)[1].strip()


def _role_from_ref_wav(ref_wav: str) -> str:
    path = str(ref_wav or "").strip()
    if not path:
        return ""
    return os.path.splitext(os.path.basename(path))[0].strip()


def resolve_line_audio_and_role(audio_dir: str, line_id: str, role: str) -> Tuple[str, str]:
    role_raw = str(role or "").strip()
    if role_raw:
        exact = build_line_wav_path(audio_dir, line_id, role_raw)
        if os.path.exists(exact):
            return role_raw, exact
    for lid in _line_id_candidates(line_id):
        plain = os.path.join(audio_dir, f"{lid}.wav")
        if os.path.exists(plain):
            return role_raw or "Unknown", plain
        pattern = os.path.join(audio_dir, f"{lid}_*.wav")
        hits = sorted(glob.glob(pattern))
        if hits:
            inferred = _infer_role_from_wav_path(hits[0])
            return inferred or role_raw or "Unknown", hits[0]
    return role_raw or "Unknown", build_line_wav_path(audio_dir, line_id, role_raw or "Unknown")


def find_prev_next_same_role_resolved(resolved_roles: List[str], idx: int, role: str) -> Tuple[Optional[int], Optional[int]]:
    prev_idx: Optional[int] = None
    next_idx: Optional[int] = None
    for i in range(idx - 1, -1, -1):
        if resolved_roles[i] == role:
            prev_idx = i
            break
    for i in range(idx + 1, len(resolved_roles)):
        if resolved_roles[i] == role:
            next_idx = i
            break
    return prev_idx, next_idx


def compute_role_global_similarity_leave_one_out(
    cur_emb: np.ndarray,
    role_sum_emb: Optional[np.ndarray],
    role_count: int,
) -> Optional[float]:
    """
    计算“同说话人全局相似度”（leave-one-out）:
    - role_count >= 2: 当前句与“该说话人其余句子的均值向量”做余弦相似度
    - role_count < 2: 无法形成全局参照，返回None
    """
    if role_sum_emb is None or role_count < 2:
        return None
    ref = (role_sum_emb - cur_emb) / float(role_count - 1)
    return cosine_similarity(cur_emb, ref)


def _annotate_line_all_points(ax: Any, xs: List[int], ys: List[float], color: Any) -> None:
    """Annotate every point by idx for a single line."""
    if not xs or not ys:
        return
    for i in range(min(len(xs), len(ys))):
        x = float(xs[i])
        y = float(ys[i])
        label = str(int(xs[i]))  # 标注句子 idx
        # Alternate offsets to reduce overlap.
        dy = 10 if (i % 2 == 0) else -12
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(3, dy),
            textcoords="offset points",
            fontsize=9,
            color="black",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.58, "edgecolor": "none"},
            zorder=9,
        )


def _pick_roles_for_plot(results: List[Dict[str, Any]], max_roles: int = 4) -> List[str]:
    counter: Dict[str, int] = collections.Counter()
    for row in results:
        role = str(row.get("role", "")).strip() or "Unknown"
        counter[role] += 1
    sorted_roles = sorted(counter.items(), key=lambda x: (-x[1], x[0]))
    return [role for role, _ in sorted_roles[:max(1, max_roles)]]


def _moving_average(values: List[float], window: int) -> List[float]:
    if window <= 1 or len(values) <= 2:
        return values[:]
    arr = np.asarray(values, dtype=np.float32)
    w = min(window, len(values))
    kernel = np.ones(w, dtype=np.float32) / float(w)
    # 使用same长度，便于与原始x轴对齐
    smoothed = np.convolve(arr, kernel, mode="same")
    return smoothed.tolist()


def _apply_auto_ylim(ax: Any, vals: List[float]) -> None:
    if not vals:
        ax.set_ylim(0.0, 1.02)
        return
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    vrange = vmax - vmin
    # 最小可视窗口，避免曲线贴成一条直线
    min_window = 0.08
    target_range = max(vrange * 1.35, min_window)
    center = (vmin + vmax) / 2.0
    low = max(0.0, center - target_range / 2.0)
    high = min(1.0, center + target_range / 2.0)
    if high - low < min_window:
        low = max(0.0, low - (min_window - (high - low)) / 2.0)
        high = min(1.0, high + (min_window - (high - low)) / 2.0)
    ax.set_ylim(low, high)


def draw_combined_plot(
    results: List[Dict[str, Any]],
    out_plot: str,
    mark_k: int = 3,
    max_roles: int = 4,
    trend_window: int = 3,
) -> None:
    if plt is None:
        print("[warning] matplotlib 不可用，跳过绘图。")
        return

    role_rows: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in results:
        role = str(row.get("role", "")).strip() or "Unknown"
        role_rows[role].append(row)

    roles = _pick_roles_for_plot(results, max_roles=max_roles)
    if not roles:
        print("[warning] 没有可绘制的数据。")
        return

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    ax_global, ax_context = axes[0], axes[1]
    cmap = plt.get_cmap("tab10", max(1, len(roles)))
    role_alias: Dict[str, str] = {role: f"R{i+1}" for i, role in enumerate(roles)}

    all_global_vals: List[float] = []
    all_context_vals: List[float] = []
    legend_labels_global: List[str] = []
    legend_labels_context: List[str] = []

    for ridx, role in enumerate(roles):
        color = cmap(ridx)
        rows = sorted(role_rows[role], key=lambda x: int(x.get("seq_idx", 0)))
        label = f"{role_alias[role]}:{role}"

        x_global: List[int] = []
        y_global: List[float] = []
        x_context: List[int] = []
        y_context: List[float] = []

        for row in rows:
            seq_idx = int(row.get("seq_idx", 0))
            sim_global = row.get("sim_global")
            # 兼容旧结果字段
            if sim_global is None:
                sim_global = row.get("sim_ref")
            sim_context = row.get("sim_context")

            if sim_global is not None:
                fv_global = float(sim_global)
                x_global.append(seq_idx)
                y_global.append(fv_global)
            if sim_context is not None:
                fv_context = float(sim_context)
                x_context.append(seq_idx)
                y_context.append(fv_context)

        if x_global:
            ax_global.plot(
                x_global,
                y_global,
                marker="o",
                markersize=4,
                linewidth=2.3,
                alpha=0.98,
                color=color,
                label=label,
            )
            all_global_vals.extend(y_global)
            legend_labels_global.append(label)
            _annotate_line_all_points(ax_global, x_global, y_global, color)
        if x_context:
            ax_context.plot(
                x_context,
                y_context,
                marker="o",
                markersize=4,
                linewidth=2.3,
                alpha=0.98,
                color=color,
                label=label,
            )
            all_context_vals.extend(y_context)
            legend_labels_context.append(label)
            _annotate_line_all_points(ax_context, x_context, y_context, color)

    _apply_auto_ylim(ax_global, all_global_vals)
    _apply_auto_ylim(ax_context, all_context_vals)

    for ax in (ax_global, ax_context):
        ax.set_ylabel("Similarity")
        ax.tick_params(axis="both", labelsize=11)
        ax.grid(alpha=0.35, linestyle="--", linewidth=0.8)

    ax_context.set_xlabel("Sentence Index")
    ax_global.set_title("sim_global by role (current sentence vs same-role global profile)")
    ax_context.set_title("sim_context by role (current sentence vs prev/next same-role context)")

    if legend_labels_global:
        ax_global.legend(loc="lower right", fontsize=11, ncol=2, framealpha=0.9)
    if legend_labels_context:
        ax_context.legend(loc="lower right", fontsize=11, ncol=2, framealpha=0.9)

    os.makedirs(os.path.dirname(out_plot), exist_ok=True)
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(out_plot, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage6: 使用声纹模型嵌入计算相似度并生成图")
    parser.add_argument(
        "--script",
        type=str,
        default=os.path.join(ISCOT_ROOT, "output", "benchmark", "test", "tts_ready", "S001_职场商战.json"),
        help="输入 tts_ready JSON 文件路径",
    )
    parser.add_argument(
        "--audio_dir",
        type=str,
        default=os.path.join(ISCOT_ROOT, "output", "benchmark", "test", "audio"),
        help="Stage5 输出音频目录",
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default=os.path.join(ISCOT_ROOT, "output", "benchmark", "test", "sim_report", "S001_职场商战_sim_simple.json"),
        help="简化结果JSON输出路径",
    )
    parser.add_argument(
        "--out_plot",
        type=str,
        default=os.path.join(ISCOT_ROOT, "output", "benchmark", "test", "sim_report", "S001_职场商战_sim_simple.png"),
        help="合并图像输出路径（上下两张子图：sim_global / sim_context）",
    )
    parser.add_argument("--mark_k", type=int, default=3, help="保留参数，当前版本默认标注每个点idx")
    parser.add_argument("--plot_roles", type=int, default=4, help="每张图最多绘制的角色数量（按台词数排序）")
    parser.add_argument("--trend_window", type=int, default=3, help="保留参数，当前版本不显示平滑线")
    parser.add_argument("--embed_device", type=str, default="", help="CAMPPlus 推理设备，如 cuda:0 或 cpu")
    parser.add_argument(
        "--allow_model_download",
        action="store_true",
        help="允许联网下载 CAMPPlus（默认仅用本地缓存）",
    )
    args = parser.parse_args()

    with open(args.script, "r", encoding="utf-8") as f:
        root = json.load(f)
    configure_matplotlib_fonts()

    characters = root.get("characters", [])
    data = root.get("sentences", [])
    if not isinstance(data, list) or not data:
        data = root.get("data", [])
    if not isinstance(data, list):
        raise ValueError("script JSON 字段 sentences/data 不是数组")

    embedder = CampplusSpeakerEmbedder(
        device=args.embed_device.strip() or None,
        local_only=not bool(args.allow_model_download),
    )
    print(f"[stage6] speaker embedder: CAMPPlus, device={embedder.device}, ckpt={embedder.ckpt_path}")

    utt_emb_cache: Dict[str, np.ndarray] = {}
    line_embs: List[Optional[np.ndarray]] = [None] * len(data)
    role_sum_emb: Dict[str, np.ndarray] = {}
    role_count: Dict[str, int] = collections.Counter()

    resolved_roles: List[str] = []
    resolved_wavs: List[str] = []
    for idx, row in enumerate(data):
        if not isinstance(row, dict):
            resolved_roles.append("Unknown")
            resolved_wavs.append("")
            continue
        line_id = str(row.get("id", idx + 1))
        role_raw = str(row.get("role", "")).strip()
        if not role_raw:
            role_raw = _role_from_ref_wav(row.get("ref_wav", ""))
        role_resolved, utt_wav = resolve_line_audio_and_role(args.audio_dir, line_id, role_raw)
        resolved_roles.append(role_resolved)
        resolved_wavs.append(utt_wav)

    # 预提取每句 embedding，并统计每个说话人的全局均值所需信息。
    for idx, row in enumerate(data):
        if not isinstance(row, dict):
            continue
        line_id = str(row.get("id", idx + 1))
        role = resolved_roles[idx]
        utt_wav = resolved_wavs[idx]
        if not os.path.exists(utt_wav):
            continue
        try:
            emb = utt_emb_cache.get(utt_wav)
            if emb is None:
                emb = embedder.extract_embedding(utt_wav)
                utt_emb_cache[utt_wav] = emb
            line_embs[idx] = emb
            if role:
                if role in role_sum_emb:
                    role_sum_emb[role] = role_sum_emb[role] + emb
                else:
                    role_sum_emb[role] = emb.copy()
                role_count[role] += 1
        except Exception:
            continue

    results: List[Dict[str, Any]] = []

    for idx, row in enumerate(data):
        if not isinstance(row, dict):
            continue

        line_id = str(row.get("id", idx + 1))
        role = resolved_roles[idx]
        utt_wav = resolved_wavs[idx]
        if not os.path.exists(utt_wav):
            results.append(
                {
                    "seq_idx": idx + 1,
                    "id": line_id,
                    "role": role,
                    "sim_prev": None,
                    "sim_context": None,
                    "sim_global": None,
                    # 兼容 stage7 现有字段名
                    "sim_ref": None,
                }
            )
            continue

        try:
            cur_emb = line_embs[idx]
            if cur_emb is None:
                cur_emb = utt_emb_cache.get(utt_wav)
            if cur_emb is None:
                cur_emb = embedder.extract_embedding(utt_wav)
                utt_emb_cache[utt_wav] = cur_emb
        except Exception:
            results.append(
                {
                    "seq_idx": idx + 1,
                    "id": line_id,
                    "role": role,
                    "sim_prev": None,
                    "sim_context": None,
                    "sim_global": None,
                    # 兼容 stage7 现有字段名
                    "sim_ref": None,
                }
            )
            continue

        prev_idx, next_idx = find_prev_next_same_role_resolved(resolved_roles, idx, role)
        sim_prev: Optional[float] = None
        sim_next: Optional[float] = None

        if prev_idx is not None:
            prev_emb = line_embs[prev_idx]
            if prev_emb is None:
                prev_id = str(data[prev_idx].get("id", prev_idx + 1))
                prev_role = resolved_roles[prev_idx]
                prev_wav = resolved_wavs[prev_idx] or build_line_wav_path(args.audio_dir, prev_id, prev_role)
                if os.path.exists(prev_wav):
                    prev_emb = utt_emb_cache.get(prev_wav)
                    if prev_emb is None:
                        prev_emb = embedder.extract_embedding(prev_wav)
                        utt_emb_cache[prev_wav] = prev_emb
            if prev_emb is not None:
                sim_prev = cosine_similarity(cur_emb, prev_emb)

        if next_idx is not None:
            next_emb = line_embs[next_idx]
            if next_emb is None:
                next_id = str(data[next_idx].get("id", next_idx + 1))
                next_role = resolved_roles[next_idx]
                next_wav = resolved_wavs[next_idx] or build_line_wav_path(args.audio_dir, next_id, next_role)
                if os.path.exists(next_wav):
                    next_emb = utt_emb_cache.get(next_wav)
                    if next_emb is None:
                        next_emb = embedder.extract_embedding(next_wav)
                        utt_emb_cache[next_wav] = next_emb
            if next_emb is not None:
                sim_next = cosine_similarity(cur_emb, next_emb)

        context_vals = [x for x in [sim_prev, sim_next] if x is not None]
        sim_context = float(np.mean(context_vals)) if context_vals else None

        sim_global = compute_role_global_similarity_leave_one_out(
            cur_emb=cur_emb,
            role_sum_emb=role_sum_emb.get(role),
            role_count=int(role_count.get(role, 0)),
        )

        results.append({
            "seq_idx": idx + 1,
            "id": line_id,
            "role": role,
            "sim_prev": sim_prev,
            "sim_context": sim_context,
            "sim_global": sim_global,
            # 兼容 stage7 现有字段名，语义改为“同说话人全局相似度”
            "sim_ref": sim_global,
        })

        print(
            f"[{idx+1}/{len(data)}] id={line_id} role={role} "
            f"sim_prev={sim_prev} sim_context={sim_context} sim_global={sim_global}"
        )

    draw_combined_plot(
        results=results,
        out_plot=args.out_plot,
        mark_k=max(0, args.mark_k),
        max_roles=max(1, args.plot_roles),
        trend_window=max(1, args.trend_window),
    )
    legacy_prev_plot = f"{os.path.splitext(args.out_plot)[0]}_sim_prev{os.path.splitext(args.out_plot)[1] or '.png'}"
    if os.path.exists(legacy_prev_plot):
        try:
            os.remove(legacy_prev_plot)
        except OSError:
            pass

    out = {
        "script": os.path.abspath(args.script),
        "audio_dir": os.path.abspath(args.audio_dir),
        "total": len(data),
        "metric_note": {
            "sim_prev": "current vs previous same-role sentence",
            "sim_context": "mean(current vs prev/next same-role sentence)",
            "sim_global": "current vs same-role global profile (leave-one-out)",
            "sim_ref": "alias of sim_global (for backward compatibility)",
            "sim_ref_all": "removed",
        },
        "results": results,
        "plots": {
            "combined_plot": os.path.abspath(args.out_plot),
        },
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=" * 40)
    print(f"简化JSON: {os.path.abspath(args.out_json)}")
    print(f"合并图: {os.path.abspath(args.out_plot)}")
    print("=" * 40)


if __name__ == "__main__":
    main()
