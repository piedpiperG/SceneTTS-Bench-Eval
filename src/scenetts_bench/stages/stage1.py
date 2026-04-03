from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List

from scenetts_bench.legacy import import_legacy_module
from scenetts_bench.stages.common import scene_items_from_dir, write_scene_manifest


def normalize_languages(language: str) -> List[str]:
    s = str(language or "").strip().lower()
    if s in {"both", "all"}:
        return ["zh", "en"]
    if s in {"en", "english"}:
        return ["en"]
    return ["zh"]


def distribute_counts(total: int, genres: List[str]) -> List[tuple[str, int]]:
    if not genres:
        return []
    total = max(1, int(total))
    base = total // len(genres)
    remainder = total % len(genres)
    plan: List[tuple[str, int]] = []
    for idx, genre in enumerate(genres):
        count = base + (1 if idx < remainder else 0)
        if count > 0:
            plan.append((genre, count))
    return plan


def script_items_from_dir(scripts_dir: str, language: str = "zh") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not os.path.isdir(scripts_dir):
        return items

    for script_id in sorted(os.listdir(scripts_dir)):
        script_dir = os.path.join(scripts_dir, script_id)
        if not os.path.isdir(script_dir):
            continue
        script_path = os.path.join(script_dir, f"{script_id}.txt")
        if not os.path.exists(script_path):
            continue
        items.append(
            {
                "scene_id": script_id,
                "title": script_id,
                "language": language,
                "script_path": script_path,
            }
        )
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage1: 剧本生成 / 对话解析")
    parser.add_argument("--mode", choices=["full", "test", "generate_only"], default="test")
    parser.add_argument("--scripts_per_genre", type=int, default=3)
    parser.add_argument(
        "--length_level",
        choices=["short", "medium", "long"],
        default="medium",
    )
    parser.add_argument("--test_count", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--genres", type=str, default="")
    parser.add_argument("--language", type=str, default="zh", choices=["zh", "en", "chinese", "english", "both"])
    return parser


def main() -> None:
    legacy = import_legacy_module("stage1")
    args = build_parser().parse_args()

    output_dir = args.output_dir or legacy.OUTPUT_DIR
    languages = normalize_languages(args.language)
    all_items: List[Dict[str, Any]] = []
    all_metadata: List[Dict[str, str]] = []

    if args.language == "both" and args.genres.strip():
        raise SystemExit("language=both 时暂不支持同时传 --genres；请分别按 zh/en 指定，或留空使用默认全部题材。")

    for language in languages:
        language_root = (
            os.path.join(output_dir, "test", language)
            if args.mode in {"test", "generate_only"}
            else os.path.join(output_dir, language)
        )
        try:
            selected_genres = legacy.parse_genres_arg(args.genres, language=language)
        except ValueError as exc:
            raise SystemExit(str(exc))

        runner = legacy.generate_only if args.mode == "generate_only" else legacy.run
        if args.mode in {"test", "generate_only"}:
            count = max(1, int(args.test_count))
            genres = selected_genres or legacy.get_genres(language)
            for genre, genre_count in distribute_counts(count, genres):
                runner(
                    genres=[genre],
                    scripts_per_genre=genre_count,
                    output_dir=language_root,
                    length_level=args.length_level,
                    language=language,
                )
        else:
            runner(
                genres=selected_genres,
                scripts_per_genre=args.scripts_per_genre,
                output_dir=language_root,
                length_level=args.length_level,
                language=language,
            )

        parsed_dir = os.path.join(language_root, "parsed")
        scripts_dir = os.path.join(language_root, "scripts")
        items = (
            script_items_from_dir(scripts_dir, language=language)
            if args.mode == "generate_only"
            else scene_items_from_dir(parsed_dir, language=language)
        )
        all_items.extend(items)
        all_metadata.append(
            {
                "language": language,
                "root": scripts_dir if args.mode == "generate_only" else parsed_dir,
            }
        )

    manifest = write_scene_manifest(
        stage="stage1",
        layer="data",
        items=all_items,
        metadata={"mode": args.mode, "language": args.language, "targets": all_metadata},
    )
    print(f"[benchmark] stage1 manifest: {manifest}")


if __name__ == "__main__":
    main()
