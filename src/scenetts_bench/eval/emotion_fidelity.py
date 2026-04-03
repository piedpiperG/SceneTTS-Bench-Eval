from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseEvaluator, EvaluationRequest, EvaluationResult
from .common import EvalSample, iter_eval_samples, write_json


VALID_TENSION_TARGETS = {"high_arousal", "high_dominance", "normal"}
MIN_EMOTION_WAV_SAMPLES = 1600
_EMOTION_MODEL_CACHE: Dict[str, "_EmotionModel"] = {}


def _normalize_tension_target(value: Any) -> str:
    s = str(value or "").strip().lower()
    if s in VALID_TENSION_TARGETS:
        return s
    return "normal"


def calculate_under_acting_rate(
    sentence_metadata: List[dict],
    emotion_features: List[dict],
    arousal_threshold: float = 0.75,
    dominance_threshold: float = 0.75,
) -> Tuple[Optional[float], Dict[str, int]]:
    if len(sentence_metadata) != len(emotion_features):
        raise ValueError("sentence_metadata/emotion_features length mismatch")

    stats = {
        "total_high_arousal": 0,
        "total_high_dominance": 0,
        "failed_arousal_count": 0,
        "failed_dominance_count": 0,
    }

    for meta, feat in zip(sentence_metadata, emotion_features):
        target = _normalize_tension_target((meta or {}).get("tension_target"))
        feat = feat or {}
        if target == "high_arousal":
            stats["total_high_arousal"] += 1
            arousal = feat.get("Arousal")
            if arousal is None or float(arousal) < arousal_threshold:
                stats["failed_arousal_count"] += 1
        elif target == "high_dominance":
            stats["total_high_dominance"] += 1
            dominance = feat.get("Dominance")
            if dominance is None or float(dominance) < dominance_threshold:
                stats["failed_dominance_count"] += 1

    total = stats["total_high_arousal"] + stats["total_high_dominance"]
    failed = stats["failed_arousal_count"] + stats["failed_dominance_count"]
    if total == 0:
        return None, stats
    return failed / total, stats


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class _EmotionModel:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.ready = False
        self.error = ""
        self.processor = None
        self.model = None
        self.torch = None

        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
            from transformers import Wav2Vec2Processor  # type: ignore
            from transformers.models.wav2vec2.modeling_wav2vec2 import (  # type: ignore
                Wav2Vec2Model,
                Wav2Vec2PreTrainedModel,
            )

            self.torch = torch
            self.processor = Wav2Vec2Processor.from_pretrained(model_name)

            class RegressionHead(nn.Module):  # type: ignore
                def __init__(self, config: Any) -> None:
                    super().__init__()
                    self.dropout = nn.Dropout(config.final_dropout)
                    self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                    self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

                def forward(self, features: Any) -> Any:
                    x = self.dropout(features)
                    x = self.dense(x)
                    x = torch.tanh(x)
                    x = self.dropout(x)
                    x = self.out_proj(x)
                    return x

            class EmotionModel(Wav2Vec2PreTrainedModel):  # type: ignore
                def __init__(self, config: Any) -> None:
                    super().__init__(config)
                    self.config = config
                    self.wav2vec2 = Wav2Vec2Model(config)
                    self.classifier = RegressionHead(config)
                    self.init_weights()

                def forward(self, input_values: Any) -> Tuple[Any, Any]:
                    outputs = self.wav2vec2(input_values)
                    hidden_states = outputs[0]
                    hidden_states = torch.mean(hidden_states, dim=1)
                    logits = self.classifier(hidden_states)
                    return hidden_states, logits

            self.model = EmotionModel.from_pretrained(model_name)
            self.model.eval()
            self.ready = True
        except Exception as e:  # pragma: no cover - environment dependent
            self.error = str(e)

    def _heuristic_avd(self, wav_16k: np.ndarray) -> Tuple[float, float, float]:
        rms = float(np.sqrt(np.mean(np.square(wav_16k))) + 1e-8)
        arousal = max(0.0, min(1.0, rms * 15.0))
        valence = 0.5
        dominance = max(0.0, min(1.0, 0.35 + arousal * 0.4))
        return arousal, valence, dominance

    def infer_avd(self, wav_16k: np.ndarray) -> Tuple[float, float, float]:
        wav_16k = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if wav_16k.size == 0:
            wav_16k = np.zeros((MIN_EMOTION_WAV_SAMPLES,), dtype=np.float32)
        elif wav_16k.size < MIN_EMOTION_WAV_SAMPLES:
            wav_16k = np.pad(wav_16k, (0, MIN_EMOTION_WAV_SAMPLES - wav_16k.size), mode="constant")

        if self.ready and self.processor is not None and self.model is not None and self.torch is not None:
            try:
                with self.torch.no_grad():
                    inputs = self.processor(wav_16k, sampling_rate=16000, return_tensors="pt")
                    _, logits_tensor = self.model(inputs["input_values"])
                    logits = logits_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
                if logits.shape[0] < 3:
                    logits = np.pad(logits, (0, 3 - logits.shape[0]), mode="constant")
                if np.max(logits) > 1.0 or np.min(logits) < 0.0:
                    vals = _sigmoid(logits[:3])
                else:
                    vals = np.clip(logits[:3], 0.0, 1.0)
                return float(vals[0]), float(vals[1]), float(vals[2])
            except Exception:
                # Extremely short or malformed audio can still trip the convolution stack.
                # Fall back to a deterministic heuristic per-sample instead of failing the whole script.
                return self._heuristic_avd(wav_16k)

        # Fallback heuristic (no model)
        return self._heuristic_avd(wav_16k)


def _load_audio_16k(path: str) -> np.ndarray:
    import librosa  # type: ignore

    wav, _ = librosa.load(path, sr=16000, mono=True)
    if wav is None or len(wav) == 0:
        return np.zeros((MIN_EMOTION_WAV_SAMPLES,), dtype=np.float32)
    wav = wav.astype(np.float32)
    if wav.size < MIN_EMOTION_WAV_SAMPLES:
        wav = np.pad(wav, (0, MIN_EMOTION_WAV_SAMPLES - wav.size), mode="constant")
    return wav


class EmotionFidelityEvaluator(BaseEvaluator):
    evaluator_name = "emotion_fidelity"

    @staticmethod
    def _get_model(model_name: str) -> _EmotionModel:
        cached = _EMOTION_MODEL_CACHE.get(model_name)
        if cached is not None:
            return cached
        model = _EmotionModel(model_name)
        _EMOTION_MODEL_CACHE[model_name] = model
        return model

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        task = str(request.task or "").strip().lower()
        if task != "emotion_dynamics":
            raise ValueError(f"unsupported emotion task: {request.task}")
        return self._run_emotion_dynamics(request)

    def _run_emotion_dynamics(self, request: EvaluationRequest) -> EvaluationResult:
        script_json = str(request.input_paths["script"])
        audio_dir = str(request.input_paths["audio_dir"])
        out_json = str(request.output_paths["out_json"])
        out_detail = str(request.output_paths.get("out_detail_json") or (str(Path(out_json).with_suffix("")) + ".details.json"))
        out_pair = str(request.output_paths.get("out_pair_json") or (str(Path(out_detail).with_suffix("")) + ".pairs.json"))
        options = request.options or {}

        model_name = str(
            options.get("emotion_model_name", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")
        )
        arousal_threshold = float(options.get("arousal_threshold", 0.75))
        dominance_threshold = float(options.get("dominance_threshold", 0.75))

        samples = iter_eval_samples(script_json, audio_dir)
        model = self._get_model(model_name)

        details: List[Dict[str, Any]] = []
        vectors: List[Tuple[str, np.ndarray]] = []
        sample_meta: List[Dict[str, Any]] = []
        sentence_metadata: List[Dict[str, Any]] = []
        emotion_features: List[Dict[str, float]] = []
        trigger_total = 0
        under_acting_count = 0

        for sample in samples:
            wav = _load_audio_16k(sample.audio_path)
            a, v, d = model.infer_avd(wav)
            vec = np.array([a, v, d], dtype=np.float32)
            vectors.append((sample.line_id, vec))
            sample_meta.append(
                {
                    "line_id": sample.line_id,
                    "role": sample.role,
                    "text": sample.text,
                    "audio_path": sample.audio_path,
                }
            )
            target = _normalize_tension_target(sample.parsed.get("tension_target") or sample.item.get("tension_target"))
            sentence_metadata.append({"tension_target": target})
            emotion_features.append({"Arousal": a, "Valence": v, "Dominance": d})
            local_triggers = 0
            local_under = 0
            under_axis = ""
            if target == "high_arousal":
                local_triggers += 1
                if a < arousal_threshold:
                    local_under += 1
                    under_axis = "arousal"
            elif target == "high_dominance":
                local_triggers += 1
                if d < dominance_threshold:
                    local_under += 1
                    under_axis = "dominance"
            trigger_total += local_triggers
            under_acting_count += local_under

            details.append(
                {
                    "line_id": sample.line_id,
                    "role": sample.role,
                    "text": sample.text,
                    "audio_path": sample.audio_path,
                    "arousal": round(a, 6),
                    "valence": round(v, 6),
                    "dominance": round(d, 6),
                    "tension_target": target,
                    "under_acting_axis": under_axis,
                    "trigger_count": local_triggers,
                    "under_acting_count": local_under,
                }
            )

        contrasts: List[float] = []
        transition_details: List[Dict[str, Any]] = []
        for i in range(1, len(vectors)):
            prev = vectors[i - 1][1]
            cur = vectors[i][1]
            c = float(np.linalg.norm(cur - prev))
            if math.isfinite(c):
                contrasts.append(c)
                prev_meta = sample_meta[i - 1]
                cur_meta = sample_meta[i]
                transition_details.append(
                    {
                        "line_id_prev": prev_meta["line_id"],
                        "line_id_cur": cur_meta["line_id"],
                        "role_prev": prev_meta["role"],
                        "role_cur": cur_meta["role"],
                        "text_prev": prev_meta["text"],
                        "text_cur": cur_meta["text"],
                        "contrast_score": round(c, 6),
                    }
                )

        under_acting_rate, under_stats = calculate_under_acting_rate(
            sentence_metadata=sentence_metadata,
            emotion_features=emotion_features,
            arousal_threshold=arousal_threshold,
            dominance_threshold=dominance_threshold,
        )
        avg_transition = (sum(contrasts) / len(contrasts)) if contrasts else None

        summary: Dict[str, Any] = {
            "task": "emotion_dynamics",
            "script_json": script_json,
            "audio_dir": audio_dir,
            "samples": len(samples),
            "model_name": model_name,
            "model_ready": model.ready,
            "model_error": model.error if not model.ready else "",
            "arousal_threshold": arousal_threshold,
            "dominance_threshold": dominance_threshold,
            "trigger_total": trigger_total,
            # Keep backward-compat field name used by existing reports.
            "extreme_total": trigger_total,
            "under_acting_count": under_acting_count,
            "under_acting_rate": under_acting_rate,
            "total_high_arousal": under_stats["total_high_arousal"],
            "total_high_dominance": under_stats["total_high_dominance"],
            "failed_arousal_count": under_stats["failed_arousal_count"],
            "failed_dominance_count": under_stats["failed_dominance_count"],
            "transition_pairs": len(contrasts),
            "avg_transition_contrast": avg_transition,
            "detail_json": out_detail,
            "pair_detail_json": out_pair,
        }

        write_json(out_json, summary)
        write_json(out_detail, details)
        write_json(out_pair, transition_details)

        return EvaluationResult(
            evaluator=self.evaluator_name,
            task="emotion_dynamics",
            outputs={"out_json": out_json, "out_detail_json": out_detail, "out_pair_json": out_pair},
            metrics={
                "under_acting_rate": under_acting_rate,
                "avg_transition_contrast": avg_transition,
            },
            summary=summary,
        )
