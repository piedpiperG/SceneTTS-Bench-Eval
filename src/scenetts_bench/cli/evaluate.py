from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

from scenetts_bench.eval import (
    EmotionFidelityEvaluator,
    EvaluationRequest,
    NarrativeNaturalnessEvaluator,
    TimbreConsistencyEvaluator,
)
from scenetts_bench.paths import BENCHMARK_OUTPUT_ROOT
from scenetts_bench.reporting import write_stage_manifest


MODEL_JSON_FILES = ("indextts2.json", "cosyvoice3.json", "qwen3-tts.json", "fish-s2.json")
TASK_LEAF = {
    "task1": "sim_report",
    "task2": "emotion_report",
    "task4": "rhythm_report",
}
TASK_DIR = {
    "task1": "task1_sim_report",
    "task2": "task2_emotion_report",
    "task4": "task4_rhythm_report",
}
TASK_LABEL = {
    "task1": "音色一致性",
    "task2": "情感张力",
    "task4": "语速与节奏",
}

_WORKER_EVALUATORS: Dict[str, Any] | None = None


def resolve_default_root(data_language: str, leaf: str, mode: str = "test") -> str:
    if mode == "test":
        base = BENCHMARK_OUTPUT_ROOT / "test" / data_language
    else:
        base = BENCHMARK_OUTPUT_ROOT / data_language
    # New default layout: task id + task name in one folder (underscore linked).
    # e.g. .../tasks/task1_sim_report
    if leaf == "sim_report":
        return str(base / "tasks" / TASK_DIR["task1"])
    if leaf == "emotion_report":
        return str(base / "tasks" / TASK_DIR["task2"])
    if leaf == "rhythm_report":
        return str(base / "tasks" / TASK_DIR["task4"])
    return str(base / leaf)


def resolve_lang_dir(path_arg: str, data_language: str, leaf: str, both_mode: bool, arg_name: str, mode: str = "test") -> str:
    if not path_arg:
        return resolve_default_root(data_language, leaf, mode=mode)
    if "{lang}" in path_arg:
        return path_arg.replace("{lang}", data_language)
    if both_mode:
        raise SystemExit(
            f"When --data_language both, --{arg_name} must contain '{{lang}}' placeholder or be omitted: {path_arg}"
        )
    return path_arg


def collect_script_files(script_dir: str, pattern: str = "S*.json") -> List[str]:
    root = Path(script_dir)
    if not root.exists():
        return []
    return [str(path) for path in sorted(root.rglob(pattern)) if path.is_file()]


def find_latest_script_id(script_dir: str) -> str:
    root = Path(script_dir)
    if not root.exists():
        raise SystemExit(f"Script directory not found: {script_dir}")

    id_pattern = re.compile(r"^S(\d+)_")
    candidates = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        match = id_pattern.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path.name))
    if not candidates:
        raise SystemExit(f"No script directories like S001_xxx found under: {script_dir}")
    candidates.sort()
    return candidates[-1][1]


def collect_model_script_files(script_dir: str, script_id: str = "", all_scripts: bool = False) -> List[str]:
    root = Path(script_dir)
    if not root.exists():
        return []
    if all_scripts:
        files: List[str] = []
        for filename in MODEL_JSON_FILES:
            files.extend(str(path) for path in sorted(root.rglob(filename)) if path.is_file())
        return files

    target_script_id = script_id or find_latest_script_id(script_dir)
    target_dir = root / target_script_id
    if not target_dir.exists():
        raise SystemExit(f"Script directory not found: {target_dir}")

    files = []
    for filename in MODEL_JSON_FILES:
        path = target_dir / filename
        if path.is_file():
            files.append(str(path))
    if not files:
        raise SystemExit(f"No model JSON files found under: {target_dir}")
    return files


def resolve_script_name(script_json: str) -> str:
    path = Path(script_json)
    if path.name in MODEL_JSON_FILES:
        return path.parent.name
    return path.stem


def resolve_backend_name(script_json: str) -> str:
    return Path(script_json).stem


def parse_tasks(raw: str) -> List[str]:
    token_map = {
        "1": "task1",
        "2": "task2",
        "4": "task4",
        "task1": "task1",
        "task2": "task2",
        "task4": "task4",
        "all": "all",
    }
    toks = [t.strip().lower() for t in str(raw or "").split(",") if t.strip()]
    if not toks:
        return ["task1", "task2", "task4"]
    out: List[str] = []
    for t in toks:
        key = token_map.get(t)
        if not key:
            raise SystemExit(f"Unsupported task token: {t}")
        if key == "all":
            return ["task1", "task2", "task4"]
        if key not in out:
            out.append(key)
    return out


def _task_output_root(sim_root: str, task: str) -> str:
    sim_path = Path(sim_root)
    leaf = TASK_LEAF[task]
    task_dir = TASK_DIR[task]

    # New layout mode:
    #   .../test/<lang>/tasks/task1_sim_report
    # => taskN root:
    #   .../test/<lang>/tasks/taskN_xxx
    if sim_path.name == TASK_DIR["task1"] and sim_path.parent.name == "tasks":
        lang_root = sim_path.parent.parent
        return str(lang_root / "tasks" / task_dir)

    # Legacy layout mode (kept for compatibility):
    #   .../test/<lang>/tasks/task1/sim_report
    if (
        sim_path.name == "sim_report"
        and sim_path.parent.name == "task1"
        and sim_path.parent.parent.name == "tasks"
    ):
        lang_root = sim_path.parent.parent.parent
        return str(lang_root / "tasks" / task_dir)

    # Very old layout:
    #   .../test/<lang>/sim_report  -> siblings emotion/rhythm
    parent = sim_path.parent
    return str(parent / leaf)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Part 3: 多维自动评测（Task1/2/4）")
    parser.add_argument("--mode", choices=["test", "full"], default="test", help="test 使用 output/benchmark/test/<lang>，full 使用 output/benchmark/<lang>")
    parser.add_argument("--data_language", choices=["zh", "en", "both"], default="zh", help="数据目录语种；both 时按 zh/en 各跑一次")
    parser.add_argument("--script_dir", type=str, default="")
    parser.add_argument("--audio_root", type=str, default="")
    parser.add_argument("--out_root", type=str, default="", help="Task1(sim_report) 输出根目录；Task2/4 自动写同级目录")
    parser.add_argument("--script_id", type=str, default="", help="指定评测某个剧本ID，如 S004_喜剧搞笑")
    parser.add_argument("--all_scripts", action="store_true", help="评测所有剧本下的所有模型结果")
    parser.add_argument("--glob", type=str, default="", help="兼容旧用法；一般不需要")
    parser.add_argument("--tasks", type=str, default="task1,task2,task4", help="可选: task1,task2,task4,all")

    # Task1 options
    parser.add_argument("--mark_k", type=int, default=3)
    parser.add_argument("--plot_roles", type=int, default=4)
    parser.add_argument("--trend_window", type=int, default=3)
    parser.add_argument("--embed_device", type=str, default="")
    parser.add_argument("--allow_model_download", action="store_true")

    # Task2 options
    parser.add_argument("--emotion_model_name", type=str, default="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim")
    parser.add_argument("--arousal_threshold", type=float, default=0.75)

    # Task4 options
    parser.add_argument("--task4_ratio_threshold", type=float, default=1.5)
    parser.add_argument("--task4_compare_scope", choices=["all_pairs", "adjacent"], default="all_pairs")
    parser.add_argument("--task4_detector_profile", choices=["legacy", "realistic", "stress"], default="legacy")
    parser.add_argument("--task4_metric_aggregation", choices=["group", "adjacent_pair"], default="group")
    parser.add_argument("--task4_vad_backend", choices=["auto", "silero", "energy"], default="auto")
    parser.add_argument(
        "--task4_asr_url",
        type=str,
        default=os.environ.get("SCENETTS_BENCH_TASK4_ASR_URL", "http://127.0.0.1:8226/asr/upload"),
    )
    parser.add_argument("--task4_split_gap_ms", type=int, default=2000)
    parser.add_argument("--task4_long_utterance_ms", type=int, default=3000)
    parser.add_argument("--task4_cache_dir", type=str, default="")
    parser.add_argument("--workers", type=int, default=1, help="Part3 并行 worker 数；1 表示串行")

    parser.add_argument("--skip_existing_script", action="store_true", help="若目标评测产物已存在则跳过该脚本/模型")
    return parser


def _get_worker_evaluators() -> Dict[str, Any]:
    global _WORKER_EVALUATORS
    if _WORKER_EVALUATORS is None:
        _WORKER_EVALUATORS = {
            "task1": TimbreConsistencyEvaluator(),
            "task2": EmotionFidelityEvaluator(),
            "task4": NarrativeNaturalnessEvaluator(),
        }
    return _WORKER_EVALUATORS


def _evaluate_one_script(job: Dict[str, Any]) -> Dict[str, Any]:
    evaluators = _get_worker_evaluators()
    script_json = str(job["script_json"])
    script_dir = str(job["script_dir"])
    sim_root = str(job["sim_root"])
    tasks = list(job["tasks"])
    args = dict(job["args"])
    data_language = str(job["data_language"])
    rel_path = os.path.relpath(script_json, script_dir)
    rel_dir = os.path.dirname(rel_path)
    script_name = resolve_script_name(script_json)
    backend_name = resolve_backend_name(script_json)
    if rel_dir in ("", ".") or rel_dir.startswith(".."):
        rel_dir = script_name
    audio_dir = os.path.join(str(job["audio_root"]), rel_dir, backend_name)
    task_roots = {task: str(path) for task, path in job["task_roots"].items()}

    item: Dict[str, Any] = {
        "data_language": data_language,
        "script": script_json,
        "audio_dir": audio_dir,
        "script_name": script_name,
        "backend_name": backend_name,
        "tasks": {},
    }
    failures = 0
    logs: List[str] = [f"[{data_language} {job['display_index']}/{job['display_total']}] evaluating {script_name}/{backend_name} tasks={','.join(tasks)}"]

    for task in tasks:
        out_root = task_roots[task]
        out_dir = os.path.join(out_root, rel_dir, backend_name)
        os.makedirs(out_dir, exist_ok=True)
        task_label = TASK_LABEL.get(task, task)

        try:
            if task == "task1":
                out_json = os.path.join(out_dir, f"{script_name}_sim_simple.json")
                out_plot = os.path.join(out_dir, f"{script_name}_sim_simple.png")
                if args["skip_existing_script"] and os.path.isfile(out_json) and os.path.isfile(out_plot):
                    logs.append(f"  - [{task}] {task_label}: 跳过（已有产物）")
                    item["tasks"][task] = {"ok": True, "skipped": True, "out_json": out_json, "out_plot": out_plot}
                    continue
                logs.append(f"  - [{task}] {task_label}: 开始")
                result = evaluators["task1"].evaluate(
                    EvaluationRequest(
                        task="similarity",
                        input_paths={"script": script_json, "audio_dir": audio_dir},
                        output_paths={"out_json": out_json, "out_plot": out_plot},
                        options={
                            "mark_k": args["mark_k"],
                            "plot_roles": args["plot_roles"],
                            "trend_window": args["trend_window"],
                            "embed_device": args["embed_device"],
                            "allow_model_download": args["allow_model_download"],
                        },
                    )
                )
            elif task == "task2":
                out_json = os.path.join(out_dir, f"{script_name}_emotion_metrics.json")
                out_detail = os.path.join(out_dir, f"{script_name}_emotion_details.json")
                out_pair = os.path.join(out_dir, f"{script_name}_emotion_details.pairs.json")
                if args["skip_existing_script"] and os.path.isfile(out_json):
                    logs.append(f"  - [{task}] {task_label}: 跳过（已有产物）")
                    item["tasks"][task] = {"ok": True, "skipped": True, "out_json": out_json}
                    continue
                logs.append(f"  - [{task}] {task_label}: 开始")
                result = evaluators["task2"].evaluate(
                    EvaluationRequest(
                        task="emotion_dynamics",
                        input_paths={"script": script_json, "audio_dir": audio_dir},
                        output_paths={"out_json": out_json, "out_detail_json": out_detail, "out_pair_json": out_pair},
                        options={
                            "emotion_model_name": args["emotion_model_name"],
                            "arousal_threshold": args["arousal_threshold"],
                        },
                    )
                )
            elif task == "task4":
                out_json = os.path.join(out_dir, f"{script_name}_rhythm_metrics.json")
                out_detail = os.path.join(out_dir, f"{script_name}_rhythm_details.jsonl")
                emotion_pair_jsonl = os.path.join(
                    _task_output_root(sim_root, "task2"),
                    rel_dir,
                    backend_name,
                    f"{script_name}_emotion_details.pairs.jsonl",
                )
                if args["skip_existing_script"] and os.path.isfile(out_json):
                    logs.append(f"  - [{task}] {task_label}: 跳过（已有产物）")
                    item["tasks"][task] = {"ok": True, "skipped": True, "out_json": out_json}
                    continue
                logs.append(f"  - [{task}] {task_label}: 开始")
                result = evaluators["task4"].evaluate(
                    EvaluationRequest(
                        task="rhythm_continuity",
                        input_paths={
                            "script": script_json,
                            "audio_dir": audio_dir,
                            "emotion_pair_jsonl": emotion_pair_jsonl,
                        },
                        output_paths={"out_json": out_json, "out_detail_jsonl": out_detail},
                        options={
                            "data_language": data_language,
                            "task4_ratio_threshold": args["task4_ratio_threshold"],
                            "task4_compare_scope": args["task4_compare_scope"],
                            "task4_detector_profile": args["task4_detector_profile"],
                            "task4_metric_aggregation": args["task4_metric_aggregation"],
                            "task4_vad_backend": args["task4_vad_backend"],
                            "task4_asr_url": args["task4_asr_url"],
                            "task4_split_gap_ms": args["task4_split_gap_ms"],
                            "task4_long_utterance_ms": args["task4_long_utterance_ms"],
                            "task4_cache_dir": args["task4_cache_dir"],
                        },
                    )
                )
            else:
                raise ValueError(f"unknown task: {task}")

            item["tasks"][task] = {"ok": True, "outputs": result.outputs, "metrics": result.metrics}
            logs.append(f"  - [{task}] {task_label}: 完成")
        except Exception as exc:
            failures += 1
            item["tasks"][task] = {"ok": False, "error": str(exc)}
            logs.append(f"[warn] [{task}] {task_label} failed for {script_name}/{backend_name}: {exc}")

    return {
        "item": item,
        "failures": failures,
        "logs": logs,
        "job_index": int(job["job_index"]),
    }


def main() -> None:
    args = build_parser().parse_args()
    tasks = parse_tasks(args.tasks)
    workers = max(1, int(args.workers))
    if workers == 1:
        _get_worker_evaluators()

    languages = ["zh", "en"] if args.data_language == "both" else [args.data_language]
    both_mode = args.data_language == "both"
    items: List[Dict[str, Any]] = []
    failures = 0
    total = 0
    jobs: List[Dict[str, Any]] = []

    for data_language in languages:
        script_dir = resolve_lang_dir(args.script_dir, data_language, "tts_ready", both_mode=both_mode, arg_name="script_dir", mode=args.mode)
        audio_root = resolve_lang_dir(args.audio_root, data_language, "audio", both_mode=both_mode, arg_name="audio_root", mode=args.mode)
        sim_root = resolve_lang_dir(args.out_root, data_language, "sim_report", both_mode=both_mode, arg_name="out_root", mode=args.mode)
        task_roots = {task: _task_output_root(sim_root, task) for task in tasks}

        if str(args.glob or "").strip():
            script_files = collect_script_files(script_dir, pattern=args.glob)
        else:
            script_files = collect_model_script_files(
                script_dir,
                script_id=str(args.script_id or "").strip(),
                all_scripts=bool(args.all_scripts),
            )
        if not script_files:
            raise SystemExit(f"No script files found under: {script_dir}")

        total += len(script_files)
        for index, script_json in enumerate(script_files, start=1):
            jobs.append(
                {
                    "job_index": len(jobs),
                    "display_index": index,
                    "display_total": len(script_files),
                    "data_language": data_language,
                    "script_json": script_json,
                    "script_dir": script_dir,
                    "audio_root": audio_root,
                    "sim_root": sim_root,
                    "task_roots": task_roots,
                    "tasks": tasks,
                    "args": {
                        "skip_existing_script": bool(args.skip_existing_script),
                        "mark_k": args.mark_k,
                        "plot_roles": args.plot_roles,
                        "trend_window": args.trend_window,
                        "embed_device": args.embed_device,
                        "allow_model_download": bool(args.allow_model_download),
                        "emotion_model_name": args.emotion_model_name,
                        "arousal_threshold": args.arousal_threshold,
                        "task4_ratio_threshold": args.task4_ratio_threshold,
                        "task4_compare_scope": args.task4_compare_scope,
                        "task4_detector_profile": args.task4_detector_profile,
                        "task4_metric_aggregation": args.task4_metric_aggregation,
                        "task4_vad_backend": args.task4_vad_backend,
                        "task4_asr_url": args.task4_asr_url,
                        "task4_split_gap_ms": args.task4_split_gap_ms,
                        "task4_long_utterance_ms": args.task4_long_utterance_ms,
                        "task4_cache_dir": args.task4_cache_dir,
                    },
                }
            )

    if workers == 1:
        for job in jobs:
            result = _evaluate_one_script(job)
            for line in result["logs"]:
                print(line)
            items.append(result["item"])
            failures += int(result["failures"])
    else:
        print(f"[part3] workers={workers} parallel evaluation enabled")
        ordered_results: List[Dict[str, Any] | None] = [None] * len(jobs)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_map = {executor.submit(_evaluate_one_script, job): job for job in jobs}
            for future in as_completed(future_map):
                result = future.result()
                for line in result["logs"]:
                    print(line)
                ordered_results[int(result["job_index"])] = result
        for result in ordered_results:
            if result is None:
                continue
            items.append(result["item"])
            failures += int(result["failures"])

    manifest = write_stage_manifest(
        stage="part_evaluation",
        layer="evaluation",
        items=items,
        metadata={
            "script_dir": args.script_dir,
            "audio_root": args.audio_root,
            "out_root": args.out_root,
            "task_roots": {task: TASK_LEAF[task] for task in tasks},
            "tasks": tasks,
            "total_scripts": total,
            "failures": failures,
            "data_language": args.data_language,
        },
    )
    print(f"[benchmark] evaluation manifest: {manifest}")


if __name__ == "__main__":
    main()
