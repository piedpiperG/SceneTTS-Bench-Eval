from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scenetts_bench.legacy import import_legacy_module
from scenetts_bench.stages.common import sample_items_from_tts_dir, write_scene_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage3: parsed -> tts_ready")
    parser.add_argument("--variant", choices=["standard", "cosyvoice"], default="standard")
    parser.add_argument("--input_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--chunk_size", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.variant == "cosyvoice":
        legacy = import_legacy_module("stage3_cosyvoice")
        input_dir = args.input_dir or legacy.INPUT_DIR
        output_dir = args.output_dir or legacy.OUTPUT_DIR
        if int(args.chunk_size or 0) > 0 and hasattr(legacy, "CHUNK_SIZE"):
            legacy.CHUNK_SIZE = int(args.chunk_size)
        legacy.run(input_dir=input_dir, output_dir=output_dir, skip_existing=bool(args.skip_existing))
    else:
        legacy = import_legacy_module("stage3")
        input_dir = args.input_dir or legacy.INPUT_DIR
        output_dir = args.output_dir or legacy.OUTPUT_DIR
        if int(args.chunk_size or 0) > 0 and hasattr(legacy, "CHUNK_SIZE"):
            legacy.CHUNK_SIZE = int(args.chunk_size)
        legacy.run(input_dir=input_dir, output_dir=output_dir, skip_existing=bool(args.skip_existing))

    manifest = write_scene_manifest(
        stage="stage3",
        layer="data",
        items=sample_items_from_tts_dir(output_dir),
        metadata={"variant": args.variant, "input_dir": input_dir, "output_dir": output_dir},
    )
    print(f"[benchmark] stage3 manifest: {manifest}")


if __name__ == "__main__":
    main()
