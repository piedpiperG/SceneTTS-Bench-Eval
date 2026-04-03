# Reproducibility

This document describes a minimal public workflow for reproducing SceneTTS-Bench data preparation and evaluation.

## 1. Install

```bash
python -m pip install -e ".[dev]"
```

## 2. Download Data

Benchmark data is hosted on Hugging Face:

- <https://huggingface.co/datasets/isabeth/SceneTTS-Bench>

Suggested local layout:

```text
workspace/
  SceneTTS-Bench-data/
    parsed/
    tts_ready/
    audio/
```

You can either use the released materials directly or rebuild parts of the pipeline from the provided scripts.

## 3. Build Public Inputs

Example:

```bash
python -m scenetts_bench.cli.build_data \
  --backend all \
  --mode test \
  --language zh \
  --output_root ./output/benchmark
```

If you use your own voice bank, pass:

```bash
--voice_bank /path/to/voicebank
```

## 4. Generate Audio

Use your own TTS backend adapter and save audio under:

```text
output/benchmark/test/<lang>/audio/<scene_id>/<backend_name>/*.wav
```

See [docs/external-tts-integration.md](external-tts-integration.md).

## 5. Run Evaluation

Example:

```bash
python -m scenetts_bench.cli.evaluate \
  --mode test \
  --data_language zh \
  --tasks task1,task2,task4 \
  --script_dir ./output/benchmark/test/zh/tts_ready \
  --audio_root ./output/benchmark/test/zh/audio \
  --out_root ./output/benchmark/test/zh/tasks/task1_sim_report
```

## 6. Optional Dependencies

- Task 1 may require local CAMPPlus / IndexTTS-compatible dependencies
- Task 2 may download a Hugging Face emotion model
- Task 4 may require:
  - a local ASR service endpoint
  - optional Silero VAD assets

You can configure these through environment variables:

- `SCENETTS_BENCH_AZURE_OPENAI_API_KEY`
- `SCENETTS_BENCH_AZURE_OPENAI_ENDPOINT`
- `SCENETTS_BENCH_INDEX_TTS_ROOT`
- `SCENETTS_BENCH_TASK4_ASR_URL`
- `SCENETTS_BENCH_VOICE_BANK`

## 7. Public / Non-Public Boundary

This repository is intended to release:

- public benchmark logic
- public data preparation logic
- public evaluation logic

It is not intended to release:

- third-party vendor backends
- internal service deployments
- private credentials
