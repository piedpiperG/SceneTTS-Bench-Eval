# SceneTTS-Bench-Eval

Open-source data preparation and automatic evaluation toolkit for **SceneTTS-Bench**.

This repository releases the public benchmark pipeline used in the paper, with a focus on:

- scene/script preparation and synthetic scene generation logic
- `parsed -> tts_ready` standardization for multiple TTS backends
- automatic evaluation for
  - Task 1: timbre consistency
  - Task 2: emotional under-acting
  - Task 4: rhythm continuity

The benchmark data is hosted on Hugging Face:

- Dataset: <https://huggingface.co/datasets/isabeth/SceneTTS-Bench>

## What This Repository Includes

- Public data-building logic for SceneTTS-Bench
- Synthetic scene generation logic inherited from the original benchmark pipeline
- Voice-bank matching and `ref_wav` / `ref_text` assignment utilities
- Standardized `tts_ready` materialization for multiple backend formats
- Automatic evaluation scripts for Task 1 / 2 / 4
- Manifest generation and reproducibility helpers

## What This Repository Does Not Include

- Proprietary or third-party TTS backend implementations
- Internal experiment logs, temporary outputs, or large generated artifacts
- Full benchmark data inside Git
- Pre-generated benchmark audio inside Git

## Installation

```bash
python -m pip install -e ".[dev]"
```

Optional audio / model dependencies are not required for every workflow.

- Task 1 may require IndexTTS / CAMPPlus-compatible dependencies.
- Task 2 can use a Hugging Face emotion model, but includes a heuristic fallback.
- Task 4 uses local VAD and an external ASR service endpoint.

## Quick Start

### 1. Get the data

Download the benchmark data from Hugging Face and place it under your local workspace according to your needs.

See [docs/reproducibility.md](docs/reproducibility.md) for a suggested layout.

### 2. Build `tts_ready` materials

```bash
python -m scenetts_bench.cli.build_data \
  --backend all \
  --mode test \
  --language zh \
  --output_root ./output/benchmark
```

### 3. Generate audio with your own TTS backend

This repository does not ship backend-specific generation code. Instead, read:

- [docs/external-tts-integration.md](docs/external-tts-integration.md)

and generate audio into the standard layout:

```text
audio/<scene_id>/<backend_name>/*.wav
```

### 4. Run automatic evaluation

```bash
python -m scenetts_bench.cli.evaluate \
  --mode test \
  --data_language zh \
  --tasks task1,task2,task4 \
  --script_dir ./output/benchmark/test/zh/tts_ready \
  --audio_root ./output/benchmark/test/zh/audio \
  --out_root ./output/benchmark/test/zh/tasks/task1_sim_report
```

## Repository Layout

```text
src/scenetts_bench/
  cli/         user-facing entrypoints
  data/        data building and prompt normalization
  eval/        Task 1 / 2 / 4 evaluation logic
  legacy/      preserved algorithm implementations still used by the pipeline
  reporting/   manifest writers
  stages/      thin wrappers around legacy stage entrypoints
docs/
  data-format.md
  external-tts-integration.md
  reproducibility.md
examples/
  demo_input/
  demo_audio/
```

## Environment Variables

Common optional environment variables:

- `SCENETTS_BENCH_AZURE_OPENAI_API_KEY`
- `SCENETTS_BENCH_AZURE_OPENAI_ENDPOINT`
- `SCENETTS_BENCH_AZURE_OPENAI_API_VERSION`
- `SCENETTS_BENCH_AZURE_OPENAI_DEPLOYMENT`
- `SCENETTS_BENCH_VOICE_BANK`
- `SCENETTS_BENCH_INDEX_TTS_ROOT`
- `SCENETTS_BENCH_TASK4_ASR_URL`

No private key or endpoint is bundled in this repository.

## Additional Documentation

- Data formats: [docs/data-format.md](docs/data-format.md)
- External backend integration: [docs/external-tts-integration.md](docs/external-tts-integration.md)
- Reproducibility notes: [docs/reproducibility.md](docs/reproducibility.md)

## License

Code in this repository is released under the MIT License.
