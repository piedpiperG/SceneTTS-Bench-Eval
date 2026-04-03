from __future__ import annotations

from scenetts_bench.eval.task4_pairing import (
    build_stress_expression_profile,
    build_track_prompt_suffix,
    contains_explicit_speed_hint,
    derive_stress_rows,
    iter_pair_indices,
    judge_pair_jump,
    merge_prompts,
)


def test_prompt_suffix_avoids_explicit_speed_tokens() -> None:
    first = build_track_prompt_suffix(
        detector_track="stress",
        order=1,
        size=3,
        role="沈砚",
        text="夹板、工装纤维、镇静剂，这套东西太熟了。",
        emotion="压抑",
        tension_target="normal",
        context="联想到旧案手法",
        emotion_reason="触发熟悉阴影",
    )
    second = build_track_prompt_suffix(
        detector_track="stress",
        order=2,
        size=3,
        role="沈砚",
        text="三年前我办过一起意外猝死，现场干净得像样板间。",
        emotion="压抑",
        tension_target="normal",
        context="回忆旧案",
        emotion_reason="旧案阴影未散",
    )
    assert not contains_explicit_speed_hint(first)
    assert not contains_explicit_speed_hint(second)
    assert first != second


def test_iter_pair_indices_supports_adjacent_scope() -> None:
    assert iter_pair_indices(4, "adjacent") == [(0, 1), (1, 2), (2, 3)]
    assert iter_pair_indices(4, "all_pairs") == [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    ]


def test_derive_stress_rows_adds_same_role_runs() -> None:
    rows = [
        {"id": "1", "role": "甲", "text": "我先看了一眼门口。", "task4": False},
        {"id": "2", "role": "甲", "text": "地上没有拖拽痕迹。", "task4": False},
        {"id": "3", "role": "乙", "text": "继续说。", "task4": False},
        {"id": "4", "role": "甲", "text": "窗台上有灰。", "task4": False},
        {"id": "5", "role": "甲", "text": "而且是两层颜色不同的灰。", "task4": False},
    ]
    stress_rows, stats = derive_stress_rows(rows)
    assert len(stress_rows) == 4
    assert stats["total_groups"] == 2
    assert {row["task4_group_id"] for row in stress_rows} == {"ST4G001", "ST4G002"}


def test_stress_detector_is_more_sensitive() -> None:
    realistic = judge_pair_jump(
        rate_ratio=1.22,
        silence_gap=0.16,
        max_pause_ratio=1.55,
        detector_profile="realistic",
        rate_threshold=1.5,
    )
    stress = judge_pair_jump(
        rate_ratio=1.22,
        silence_gap=0.16,
        max_pause_ratio=1.55,
        detector_profile="stress",
        rate_threshold=1.5,
    )
    assert realistic is False
    assert stress is True


def test_merge_prompts_strips_chinese_speed_words_from_base() -> None:
    merged = merge_prompts(
        "整体压低，后半放慢下沉，末句加速收束。",
        "像把结论钉住，别回头修饰。",
    )
    assert "放慢" not in merged
    assert "加速" not in merged
    assert not contains_explicit_speed_hint(merged)


def test_merge_prompts_keeps_suffix_inside_endofprompt_wrapper() -> None:
    merged = merge_prompts(
        "You are a helpful assistant. 整体压低，后半放慢下沉。<|endofprompt|>",
        "像把结论钉住，别回头修饰。",
    )
    assert "<|endofprompt|>" in merged
    assert merged.endswith("<|endofprompt|>")
    assert "像把结论钉住，别回头修饰。<|endofprompt|>" in merged
    assert "<|endofprompt|>。像把结论钉住" not in merged
    assert "放慢" not in merged


def test_stress_expression_profile_creates_wave() -> None:
    start = build_stress_expression_profile(order=1, size=4, base_emotion="压抑", base_intensity=0.8)
    push = build_stress_expression_profile(order=2, size=4, base_emotion="压抑", base_intensity=0.6)
    release = build_stress_expression_profile(order=3, size=4, base_emotion="压抑", base_intensity=0.6)
    end = build_stress_expression_profile(order=4, size=4, base_emotion="压抑", base_intensity=0.6)
    assert start["intensity"] < push["intensity"]
    assert release["intensity"] < end["intensity"]
    assert push["tension_target"] == "high_arousal"
    assert end["tension_target"] == "high_dominance"


def test_derive_stress_rows_rewrites_emotion_wave() -> None:
    rows = [
        {"id": "1", "role": "甲", "text": "我先看了一眼门口。", "emotion": "压抑", "intensity": 0.8},
        {"id": "2", "role": "甲", "text": "地上没有拖拽痕迹。", "emotion": "压抑", "intensity": 0.8},
        {"id": "3", "role": "甲", "text": "门把手上有新的擦拭纹。", "emotion": "压抑", "intensity": 0.8},
        {"id": "4", "role": "甲", "text": "这不是临时起意，这是准备好的。", "emotion": "压抑", "intensity": 0.8},
    ]
    stress_rows, _ = derive_stress_rows(rows, max_groups=1)
    assert [row["task4_emotion_profile_stage"] for row in stress_rows] == ["start", "push", "release", "end"]
    assert stress_rows[0]["intensity"] < stress_rows[1]["intensity"]
    assert stress_rows[2]["intensity"] < stress_rows[3]["intensity"]
    assert stress_rows[1]["emotion"] == "焦虑"
    assert stress_rows[3]["tension_target"] == "high_dominance"

