from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List

from scenetts_bench.io import dump_json
from scenetts_bench.paths import MANIFEST_ROOT
from scenetts_bench.schemas import StageManifest


def write_stage_manifest(stage: str, layer: str, items: Iterable[Dict[str, Any]], metadata: Dict[str, Any] | None = None) -> Path:
    manifest = StageManifest(stage=stage, layer=layer, items=list(items), metadata=metadata or {})
    path = MANIFEST_ROOT / f"{stage}.json"
    dump_json(path, manifest.to_dict())
    return path

