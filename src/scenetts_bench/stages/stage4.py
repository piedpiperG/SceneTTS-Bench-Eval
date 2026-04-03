from __future__ import annotations

import argparse
import json
import os
from typing import List

from scenetts_bench.legacy import import_legacy_module
from scenetts_bench.paths import DATA_ROOT
from scenetts_bench.stages.common import sample_items_from_tts_dir, write_scene_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage4: ref_wav 回填")
    parser.add_argument("--voice_bank", type=str, default="")
    parser.add_argument("--tts_ready_json", action="append", default=[])
    parser.add_argument("--input_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--glob", type=str, default="*.json")
    parser.add_argument("--no_recursive", action="store_true")
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument("--min_rating", type=float, default=0.0)
    parser.add_argument("--language", type=str, default="中文")
    parser.add_argument("--only_usable", action="store_true", default=True)
    parser.add_argument("--no_only_usable", action="store_true")
    parser.add_argument("--allow_missing_audio", action="store_true")
    parser.add_argument("--overwrite_existing_ref", action="store_true")
    parser.add_argument("--report_json", type=str, default="")
    return parser


def main() -> None:
    legacy = import_legacy_module("stage4")
    args = build_parser().parse_args()

    voice_bank_path = args.voice_bank or os.getenv("SCENETTS_BENCH_VOICE_BANK", os.path.join(str(DATA_ROOT), "voicebank"))
    raw_voice_bank = legacy.load_voice_bank(voice_bank_path)
    voice_bank = legacy.prepare_voice_bank(raw_voice_bank)

    tts_files: List[str] = list(args.tts_ready_json)
    if not tts_files and args.input_dir:
        tts_files = legacy.collect_json_files(
            input_dir=args.input_dir,
            recursive=not bool(args.no_recursive),
            pattern=args.glob,
        )
    elif not tts_files and os.path.exists(legacy.DEFAULT_TTS_READY):
        tts_files = [legacy.DEFAULT_TTS_READY]

    summary = legacy.run_batch(
        tts_files=tts_files,
        voice_bank=voice_bank,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        top_k=args.top_k,
        only_usable=args.only_usable and not args.no_only_usable,
        min_rating=args.min_rating,
        language=args.language,
        require_audio_exists=not bool(args.allow_missing_audio),
        overwrite_existing_ref=bool(args.overwrite_existing_ref),
    )

    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as file_obj:
            json.dump(summary, file_obj, ensure_ascii=False, indent=2)

    output_dir = args.output_dir or args.input_dir
    manifest = write_scene_manifest(
        stage="stage4",
        layer="data",
        items=sample_items_from_tts_dir(output_dir) if output_dir else [],
        metadata={"voice_bank": voice_bank_path, "output_dir": output_dir, "report_json": args.report_json},
    )
    print(f"[benchmark] stage4 manifest: {manifest}")


if __name__ == "__main__":
    main()
