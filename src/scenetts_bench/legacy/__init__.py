from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator, List


def import_legacy_module(module_name: str):
    return importlib.import_module(f"scenetts_bench.legacy.{module_name}")


@contextmanager
def patched_argv(argv: Iterable[str]) -> Iterator[None]:
    old_argv = sys.argv[:]
    sys.argv = list(argv)
    try:
        yield
    finally:
        sys.argv = old_argv


def invoke_cli_main(main_fn: Callable[[], None], argv: List[str]) -> None:
    with patched_argv(argv):
        main_fn()

