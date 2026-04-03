from __future__ import annotations

from scenetts_bench.eval.rhythm_continuity import _resolve_vad_backend, _summarize_vad_segments


def test_resolve_vad_backend_maps_auto_to_energy() -> None:
    assert _resolve_vad_backend("auto") == "energy"
    assert _resolve_vad_backend("energy") == "energy"
    assert _resolve_vad_backend("silero") == "silero"


def test_summarize_vad_segments_counts_gaps_as_pauses() -> None:
    stats = _summarize_vad_segments(
        [(0.1, 0.5), (0.8, 1.2), (1.3, 1.5)],
        total_duration=2.0,
        pause_min_sec=0.12,
    )
    assert round(stats["active_duration"], 6) == 1.0
    assert round(stats["silence_duration"], 6) == 1.0
    assert stats["pause_count"] == 2.0
    assert round(stats["max_pause_sec"], 6) == 0.5

