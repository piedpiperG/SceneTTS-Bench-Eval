from __future__ import annotations

from scenetts_bench.eval.rhythm_continuity import _clean_char_count, _count_rate_units


def test_chinese_keeps_char_count() -> None:
    text = "你看见那个人了吗？"
    assert _count_rate_units(text, "zh") == _clean_char_count(text)
    assert _count_rate_units(text, "zh") == 8


def test_english_uses_word_count() -> None:
    text = "Do you see that man?"
    assert _clean_char_count(text) == 15
    assert _count_rate_units(text, "en") == 5

