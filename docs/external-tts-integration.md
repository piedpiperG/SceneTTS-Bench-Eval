# External TTS Integration

This repository does not bundle vendor-specific TTS generation code.

Instead, you should:

1. build or download `tts_ready` JSON inputs
2. write a small adapter for your own TTS backend
3. generate audio into the standard SceneTTS-Bench layout
4. run `scenetts_bench.cli.evaluate`

## 1. Input Contract

Your adapter should read:

```text
tts_ready/<scene_id>/<backend_name>.json
```

The most important sentence-level fields are:

- `id`
- `role`
- `text`
- `ref_wav`
- `ref_text`
- `emotion`
- `emotion_instruct`
- `instruct_prompt`
- `emotion_prompt`

Not every field is present for every backend format. Your adapter can decide which subset to use.

## 2. Output Contract

Write generated audio into:

```text
audio/<scene_id>/<backend_name>/<line_id>_<role>.wav
```

Example:

```text
audio/S001_Example/my_backend/001_Alice.wav
audio/S001_Example/my_backend/002_Bob.wav
```

## 3. Minimal Adapter Template

```python
from __future__ import annotations

import json
from pathlib import Path


def synthesize_backend(script_json: str, output_dir: str) -> None:
    script_path = Path(script_json)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    with script_path.open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)

    for row in payload.get("sentences", []):
        line_id = str(row["id"]).zfill(3)
        role = str(row.get("role", "Unknown")).replace(" ", "")
        text = str(row.get("text", "")).strip()
        ref_wav = str(row.get("ref_wav", "")).strip()
        ref_text = str(row.get("ref_text", "")).strip()
        prompt = str(
            row.get("instruct_prompt")
            or row.get("emotion_prompt")
            or row.get("emotion_instruct")
            or ""
        ).strip()

        wav_bytes = call_your_tts_api(
            text=text,
            ref_wav=ref_wav,
            ref_text=ref_text,
            prompt=prompt,
        )

        target = output_root / f"{line_id}_{role}.wav"
        target.write_bytes(wav_bytes)
```

## 4. Recommended Workflow

### Offline generation

- Build `tts_ready`
- Run your adapter in batch mode
- Save audio to the standard layout
- Evaluate later

### Online generation

- Read one `tts_ready` file
- Call your backend line by line
- Stream outputs to the expected audio directory
- Evaluate after the batch completes

## 5. Backend-Specific Notes

- Some backends need `ref_wav` and `ref_text`
- Some backends care about `emotion_prompt`
- Some backends care about `instruct_prompt`
- Some backends only need plain `text`

Treat `tts_ready` as a normalized superset. Your adapter can ignore unsupported fields.

