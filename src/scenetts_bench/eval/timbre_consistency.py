from __future__ import annotations

from typing import Any, Dict

from scenetts_bench.eval.base import BaseEvaluator, EvaluationRequest, EvaluationResult
from scenetts_bench.legacy import import_legacy_module, invoke_cli_main


class TimbreConsistencyEvaluator(BaseEvaluator):
    evaluator_name = "timbre_consistency"

    def __init__(self) -> None:
        self.stage6 = None
        self.stage7 = None

    def _ensure_stage6(self):
        if self.stage6 is None:
            self.stage6 = import_legacy_module("stage6")
        return self.stage6

    def _ensure_stage7(self):
        if self.stage7 is None:
            self.stage7 = import_legacy_module("stage7")
        return self.stage7

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        task = str(request.task).strip().lower()
        if task == "similarity":
            return self._run_similarity(request)
        if task == "jump_detection":
            return self._run_jump_detection(request)
        raise ValueError(f"unsupported timbre task: {request.task}")

    def _run_similarity(self, request: EvaluationRequest) -> EvaluationResult:
        script_path = str(request.input_paths["script"])
        audio_dir = str(request.input_paths["audio_dir"])
        out_json = str(request.output_paths["out_json"])
        out_plot = str(request.output_paths["out_plot"])
        options = request.options
        stage6 = self._ensure_stage6()

        argv = [
            "stage6",
            "--script",
            script_path,
            "--audio_dir",
            audio_dir,
            "--out_json",
            out_json,
            "--out_plot",
            out_plot,
            "--mark_k",
            str(options.get("mark_k", 3)),
            "--plot_roles",
            str(options.get("plot_roles", 4)),
            "--trend_window",
            str(options.get("trend_window", 3)),
        ]
        embed_device = str(options.get("embed_device", "") or "")
        if embed_device:
            argv.extend(["--embed_device", embed_device])
        if bool(options.get("allow_model_download", False)):
            argv.append("--allow_model_download")

        invoke_cli_main(stage6.main, argv)
        return EvaluationResult(
            evaluator=self.evaluator_name,
            task="similarity",
            outputs={"out_json": out_json, "out_plot": out_plot},
            metrics={},
            summary={"script": script_path, "audio_dir": audio_dir},
        )

    def _run_jump_detection(self, request: EvaluationRequest) -> EvaluationResult:
        sim_root = str(request.input_paths["sim_root"])
        out_root = str(request.output_paths["out_root"])
        options = request.options
        stage7 = self._ensure_stage7()

        argv = [
            "stage7",
            "--sim-root",
            sim_root,
            "--out-root",
            out_root,
            "--min-duration",
            str(options.get("min_duration", stage7.DEFAULT_MIN_DURATION_SEC)),
            "--min-rms",
            str(options.get("min_rms", stage7.DEFAULT_MIN_ENERGY_RMS)),
            "--max-silence-ratio",
            str(options.get("max_silence_ratio", stage7.DEFAULT_MAX_SILENCE_RATIO)),
            "--extreme-short-sec",
            str(options.get("extreme_short_sec", stage7.DEFAULT_EXTREME_SHORT_SEC)),
            "--short-rms-min",
            str(options.get("short_rms_min", stage7.DEFAULT_SHORT_RMS_MIN)),
            "--short-max-silence",
            str(options.get("short_max_silence", stage7.DEFAULT_SHORT_MAX_SILENCE)),
            "--cluster-method",
            str(options.get("cluster_method", stage7.DEFAULT_CLUSTER_METHOD)),
            "--hdbscan-min-size",
            str(options.get("hdbscan_min_size", stage7.DEFAULT_CLUSTER_MIN_SIZE)),
            "--kmeans-k",
            str(options.get("kmeans_k", stage7.DEFAULT_KMEANS_K)),
            "--threshold-mode",
            str(options.get("threshold_mode", stage7.DEFAULT_THRESHOLD_MODE)),
            "--sigma-high",
            str(options.get("sigma_high", stage7.DEFAULT_SIGMA_HIGH)),
            "--sigma-med",
            str(options.get("sigma_med", stage7.DEFAULT_SIGMA_MED)),
            "--centroid-high",
            str(options.get("centroid_high", stage7.DEFAULT_CENTROID_HIGH)),
            "--centroid-med",
            str(options.get("centroid_med", stage7.DEFAULT_CENTROID_MED)),
            "--local-high",
            str(options.get("local_high", stage7.DEFAULT_LOCAL_SUPPORT_HIGH)),
            "--local-med",
            str(options.get("local_med", stage7.DEFAULT_LOCAL_SUPPORT_MED)),
            "--stability-high-weight",
            str(options.get("stability_high_weight", stage7.DEFAULT_STABILITY_HIGH_WEIGHT)),
            "--stability-med-weight",
            str(options.get("stability_med_weight", stage7.DEFAULT_STABILITY_MED_WEIGHT)),
            "--stability-alpha",
            str(options.get("stability_alpha", stage7.DEFAULT_STABILITY_ALPHA)),
            "--positive-exclusion-window",
            str(options.get("positive_exclusion_window", stage7.DEFAULT_POSITIVE_EXCLUSION_WINDOW)),
            "--positive-top-k",
            str(options.get("positive_top_k", 5)),
            "--normals-per-case",
            str(options.get("normals_per_case", 3)),
            "--export-mode",
            str(options.get("export_mode", "copy")),
            "--max-per-script",
            str(options.get("max_per_script", 0)),
        ]
        group_by = str(options.get("group_by", "") or "").strip()
        if group_by:
            argv.extend(["--group-by", group_by])
        aggregate_script_id = str(options.get("aggregate_script_id", "") or "").strip()
        if aggregate_script_id:
            argv.extend(["--aggregate-script-id", aggregate_script_id])
        if bool(options.get("skip_quality_gate", False)):
            argv.append("--skip-quality-gate")
        if bool(options.get("bad_audio_high_override", stage7.DEFAULT_BAD_AUDIO_HIGH_OVERRIDE)):
            argv.append("--bad-audio-high-override")
        else:
            argv.append("--no-bad-audio-high-override")
        if bool(options.get("require_local_support", True)):
            argv.append("--require-local-support")
        else:
            argv.append("--no-require-local-support")
        if bool(options.get("dry_run", False)):
            argv.append("--dry-run")

        invoke_cli_main(stage7.main, argv)
        return EvaluationResult(
            evaluator=self.evaluator_name,
            task="jump_detection",
            outputs={"out_root": out_root},
            metrics={},
            summary={"sim_root": sim_root},
        )
