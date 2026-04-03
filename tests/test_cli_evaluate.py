from __future__ import annotations


def test_evaluate_parser_accepts_workers() -> None:
    from scenetts_bench.cli.evaluate import _get_worker_evaluators, build_parser

    parser = build_parser()
    args = parser.parse_args(["--workers", "2", "--tasks", "task4"])
    assert args.workers == 2
    assert args.tasks == "task4"

    first = _get_worker_evaluators()
    second = _get_worker_evaluators()
    assert first["task1"] is second["task1"]
    assert first["task2"] is second["task2"]
    assert first["task4"] is second["task4"]

