"""
将 stage4_report.json 的说话人匹配结果回填到 tts_ready_cosyvoice 文件。

输入:
  1) stage4_report.json (包含每个剧本角色的 ref_wav 匹配结果)
  2) tts_ready_cosyvoice/**/*.json

输出:
  回填后的 tts_ready_cosyvoice JSON（可原地覆盖或输出到新目录）
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List, Tuple


def norm_text(v: Any) -> str:
    return str(v or "").strip()


def script_id_from_path(path: str) -> str:
    base = os.path.basename(path)
    if base.lower().endswith(".json"):
        base = base[:-5]
    return base.strip()


def collect_json_files(input_dir: str, recursive: bool = True, pattern: str = "S*.json") -> List[str]:
    root = os.path.abspath(input_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    search = os.path.join(root, "**", pattern) if recursive else os.path.join(root, pattern)
    files = glob.glob(search, recursive=recursive)
    return sorted([p for p in files if os.path.isfile(p)])


def load_stage4_map(stage4_report_path: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    返回:
      {
        "S001_悬疑犯罪": {
          "沈砚": {"ref_wav": "...", "score": 10.9, "source": "...", "voice_uid": "..."},
          ...
        },
        ...
      }
    """
    with open(stage4_report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    results = report.get("results", [])
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for r in results:
        if not isinstance(r, dict):
            continue
        tts_ready_path = norm_text(r.get("tts_ready_path"))
        output_path = norm_text(r.get("output_path"))
        sid = script_id_from_path(tts_ready_path) or script_id_from_path(output_path)
        if not sid:
            continue

        details = r.get("details", [])
        role_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(details, list):
            for d in details:
                if not isinstance(d, dict):
                    continue
                name = norm_text(d.get("name"))
                ref_wav = norm_text(d.get("ref_wav"))
                if not name or not ref_wav:
                    continue
                role_map[name] = {
                    "ref_wav": ref_wav,
                    "score": d.get("score"),
                    "source": d.get("source"),
                    "voice_uid": d.get("voice_uid"),
                }
        if role_map:
            out[sid] = role_map

    return out


def apply_mapping_to_one(
    src_path: str,
    dst_path: str,
    script_role_map: Dict[str, Dict[str, Any]],
    write_data_ref_wav: bool = True,
) -> Dict[str, int]:
    with open(src_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    characters = obj.get("characters", [])
    data = obj.get("data", [])
    sentences = obj.get("sentences", [])

    char_ref_map: Dict[str, str] = {}
    char_assigned = 0
    char_total = 0

    if isinstance(characters, list):
        for c in characters:
            if not isinstance(c, dict):
                continue
            char_total += 1
            name = norm_text(c.get("name"))
            if not name:
                continue
            hit = script_role_map.get(name)
            if not hit:
                continue
            c["ref_wav"] = hit["ref_wav"]
            c["voice_match"] = {
                "score": hit.get("score"),
                "source": hit.get("source"),
                "voice_uid": hit.get("voice_uid"),
            }
            char_ref_map[name] = hit["ref_wav"]
            char_assigned += 1

    data_assigned = 0
    data_total = 0
    if write_data_ref_wav and isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            data_total += 1
            role = norm_text(row.get("role"))
            if not role:
                continue
            ref_wav = char_ref_map.get(role)
            if not ref_wav:
                hit = script_role_map.get(role)
                if hit:
                    ref_wav = hit.get("ref_wav", "")
            if not ref_wav:
                continue
            row["ref_wav"] = ref_wav
            data_assigned += 1

    sentences_assigned = 0
    sentences_total = 0
    if write_data_ref_wav and isinstance(sentences, list):
        for row in sentences:
            if not isinstance(row, dict):
                continue
            sentences_total += 1
            role = norm_text(row.get("role"))
            if not role:
                continue
            ref_wav = char_ref_map.get(role)
            if not ref_wav:
                hit = script_role_map.get(role)
                if hit:
                    ref_wav = hit.get("ref_wav", "")
            if not ref_wav:
                continue
            row["ref_wav"] = ref_wav
            sentences_assigned += 1

    obj["speaker_match_source"] = "stage4_report"

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    return {
        "characters_total": char_total,
        "characters_assigned": char_assigned,
        "data_total": data_total,
        "data_assigned": data_assigned,
        "sentences_total": sentences_total,
        "sentences_assigned": sentences_assigned,
    }


def run(
    stage4_report: str,
    cosy_input_dir: str,
    cosy_output_dir: str,
    recursive: bool = True,
    pattern: str = "S*.json",
    write_data_ref_wav: bool = True,
    skip_existing: bool = False,
    report_json: str = "",
) -> Dict[str, Any]:
    stage4_map = load_stage4_map(stage4_report)
    files = collect_json_files(cosy_input_dir, recursive=recursive, pattern=pattern)
    if not files:
        raise RuntimeError(f"未找到可处理JSON: {cosy_input_dir}")

    src_root = os.path.abspath(cosy_input_dir)
    dst_root = os.path.abspath(cosy_output_dir) if cosy_output_dir else src_root
    in_place = (src_root == dst_root)

    print("=" * 64)
    print("Apply Stage4 report -> tts_ready_cosyvoice")
    print(f"stage4_report: {os.path.abspath(stage4_report)}")
    print(f"input_dir: {src_root}")
    print(f"output_dir: {dst_root} ({'原地覆盖' if in_place else '输出到新目录'})")
    print(f"files: {len(files)} | write_data_ref_wav={write_data_ref_wav} | skip_existing={skip_existing}")
    print("=" * 64)

    results: List[Dict[str, Any]] = []
    ok = 0
    no_mapping = 0
    skipped = 0

    for idx, src in enumerate(files, start=1):
        rel = os.path.relpath(src, src_root)
        dst = os.path.join(dst_root, rel)
        sid = script_id_from_path(src)
        print(f"[{idx}/{len(files)}] {sid}")

        if skip_existing and os.path.isfile(dst):
            print("  - 跳过: 目标已存在")
            skipped += 1
            continue

        role_map = stage4_map.get(sid, {})
        if not role_map:
            print("  - 无匹配: stage4_report 未找到该剧本")
            no_mapping += 1
            results.append(
                {
                    "script_id": sid,
                    "src_path": src,
                    "dst_path": dst,
                    "ok": False,
                    "error": "no_mapping_in_stage4_report",
                }
            )
            continue

        stats = apply_mapping_to_one(
            src_path=src,
            dst_path=dst,
            script_role_map=role_map,
            write_data_ref_wav=write_data_ref_wav,
        )
        ok += 1
        print(
            f"  ✓ characters {stats['characters_assigned']}/{stats['characters_total']} | "
            f"data ref_wav {stats['data_assigned']}/{stats['data_total']} | "
            f"sentences ref_wav {stats['sentences_assigned']}/{stats['sentences_total']}"
        )
        results.append(
            {
                "script_id": sid,
                "src_path": src,
                "dst_path": dst,
                "ok": True,
                **stats,
            }
        )

    summary = {
        "ok": ok == len(files) - skipped,
        "total_files": len(files),
        "success_files": ok,
        "no_mapping_files": no_mapping,
        "skipped_files": skipped,
        "results": results,
    }

    if report_json:
        rp = os.path.abspath(report_json)
        os.makedirs(os.path.dirname(rp), exist_ok=True)
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[report] {rp}")

    print("=" * 64)
    print(
        f"完成: success={summary['success_files']}, "
        f"no_mapping={summary['no_mapping_files']}, skipped={summary['skipped_files']}"
    )
    print("=" * 64)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply stage4_report speaker matching to tts_ready_cosyvoice files"
    )
    parser.add_argument("--stage4_report", type=str, required=True, help="stage4_report.json 路径")
    parser.add_argument("--cosy_input_dir", type=str, required=True, help="tts_ready_cosyvoice 输入目录")
    parser.add_argument(
        "--cosy_output_dir",
        type=str,
        default="",
        help="输出目录；为空则原地覆盖输入目录",
    )
    parser.add_argument("--glob", type=str, default="S*.json", help="扫描模式")
    parser.add_argument("--no_recursive", action="store_true", help="关闭递归扫描")
    parser.add_argument("--no_data_ref_wav", action="store_true", help="不写入 data[].ref_wav")
    parser.add_argument("--skip_existing", action="store_true", help="目标已存在时跳过")
    parser.add_argument("--report_json", type=str, default="", help="汇总报告JSON输出路径")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(
        stage4_report=args.stage4_report,
        cosy_input_dir=args.cosy_input_dir,
        cosy_output_dir=args.cosy_output_dir,
        recursive=not bool(args.no_recursive),
        pattern=args.glob,
        write_data_ref_wav=not bool(args.no_data_ref_wav),
        skip_existing=bool(args.skip_existing),
        report_json=args.report_json,
    )


if __name__ == "__main__":
    main()
