from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from scenetts_bench.data import build_sample_records
from scenetts_bench.reporting import write_stage_manifest
from scenetts_bench.schemas import EvaluationSchema, GenerationSchema, SceneSchema


def scene_items_from_dir(parsed_dir: str, language: str = "zh") -> List[Dict[str, Any]]:
    root = Path(parsed_dir)
    if not root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        scene_id = path.stem
        record = SceneSchema(
            scene_id=scene_id,
            title=scene_id,
            language=language,
            parsed_path=str(path),
        )
        items.append(record.to_dict())
    return items


def sample_items_from_tts_dir(tts_dir: str) -> List[Dict[str, Any]]:
    root = Path(tts_dir)
    if not root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(root.rglob("S*.json")):
        for sample in build_sample_records(str(path)):
            items.append(sample.to_dict())
    return items


def write_scene_manifest(stage: str, layer: str, items: List[Dict[str, Any]], metadata: Dict[str, Any] | None = None) -> str:
    manifest_path = write_stage_manifest(stage=stage, layer=layer, items=items, metadata=metadata or {})
    return str(manifest_path)


def write_generation_manifest(stage: str, backend: str, output_dir: str, summary: Dict[str, Any]) -> str:
    record = GenerationSchema(
        generation_id=f"{stage}:{backend}",
        backend=backend,
        input_path=summary.get("input_dir", ""),
        output_dir=output_dir,
        artifacts={"report_json": summary.get("report_json", "")},
        metrics={
            "success_files": summary.get("success_files", 0),
            "failed_files": summary.get("failed_files", 0),
            "succeeded_lines": summary.get("succeeded_lines", 0),
            "failed_lines": summary.get("failed_lines", 0),
        },
        metadata={"summary": summary},
    )
    return str(
        write_stage_manifest(
            stage=stage,
            layer="generation",
            items=[record.to_dict()],
            metadata={"backend": backend, "output_dir": output_dir},
        )
    )


def write_evaluation_manifest(stage: str, evaluator: str, task: str, outputs: Dict[str, Any], summary: Dict[str, Any]) -> str:
    record = EvaluationSchema(
        evaluation_id=f"{stage}:{task}",
        evaluator=evaluator,
        task=task,
        output_paths=outputs,
        metadata={"summary": summary},
    )
    return str(
        write_stage_manifest(
            stage=stage,
            layer="evaluation",
            items=[record.to_dict()],
            metadata={"evaluator": evaluator, "task": task},
        )
    )

