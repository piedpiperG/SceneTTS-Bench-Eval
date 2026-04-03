from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a SceneTTS-Bench manifest file")
    parser.add_argument("manifest", type=str, help="Path to a manifest JSON file")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    path = Path(args.manifest)
    with path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

