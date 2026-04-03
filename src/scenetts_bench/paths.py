from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_ROOT = PROJECT_ROOT
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "output"
BENCHMARK_OUTPUT_ROOT = OUTPUT_ROOT / "benchmark"
MANIFEST_ROOT = OUTPUT_ROOT / "manifests"
