from __future__ import annotations


def test_build_data_parser_accepts_language_and_backend() -> None:
    from scenetts_bench.cli.build_data import build_parser

    parser = build_parser()
    args = parser.parse_args(["--language", "both", "--backend", "all"])
    assert args.language == "both"
    assert args.backend == "all"

