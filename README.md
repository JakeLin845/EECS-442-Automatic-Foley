# EECS 442 · Automatic Foley for Silent Videos

University of Michigan Computer Vision · Fall 2026 · Armaan Nalli, Jake Lin, and Ohm Kumblekere

The project retrieves and synchronizes sound effects for silent videos. The Qwen3-VL pipeline describes actions in each shot, estimates their timing, and matches the descriptions to library clips with BGE. The CLIP RN50 baseline matches frames directly to the same catalog descriptions and places sounds when frame scores exceed a threshold.

[Silent typing input](data/video_library/typing_no_sound.mp4) · [CLIP Foley render](outputs/examples/typing_no_sound_clip.mp4) · [Demo predictions](outputs/examples/typing_no_sound_clip.json)

## Reported results

Both methods received the same four frames per annotated interval. The original prompt experiments used 1,004 clips. The later category-scoring runs used 1,019 clips across 188 categories. The team reported the same held-out clip-ID rankings for both catalogs.

| Method | Top-1 | Top-5 | Top-10 | Category Top-1 |
| --- | ---: | ---: | ---: | ---: |
| CLIP RN50, mean pooling | 8/19 | 11/19 | 14/19 | 10/19 |
| Qwen3-VL description + BGE | 11/19 | 13/19 | 14/19 | 14/19 |
| Qwen3-VL category picking + BGE | 12/19 | 13/19 | 17/19 | 16/19 |

The main description + BGE configuration was selected on the development split. Its paired differences from CLIP at top-1 and top-5 did not reach statistical significance. Retrieval scores use annotated event intervals. The demo illustrates timing and mixing. [Benchmark results](docs/results.md) · [Reported counts (CSV)](benchmark/reported_results.csv)

## Setup

Run commands from the repository root. The Conda environment uses Python 3.11 and ffmpeg. The CLIP baseline runs on macOS, Windows, and Linux. The Qwen3-VL scripts require Apple Silicon and MLX. Model weights download the first time you run a model.

```bash
conda env create -f environment.yml
conda activate foley
```

Download `foley-benchmark-media.zip` from the [benchmark media release](https://github.com/JakeLin845/EECS-442-Automatic-Foley/releases/tag/benchmark-data-v1) and extract it at the repository root. The archive contains the exact audio for both benchmark catalogs, the remaining 18 benchmark videos, and the basketball demo video and additional demo recordings. The typing input and its rendered example are in the clone. [Archive checksum](docs/media.sha256) · [Benchmark audio credits](data/audio_library/fsd50k/README.md) · [Demo audio credits](data/audio_library/demo/README.md) · [Video source notes](data/video_library/ANNOTATION_SOURCES.md)

```bash
python -m zipfile -e foley-benchmark-media.zip .
python -m benchmark.run_comparison --check-only --split dev
python -m benchmark.run_comparison --check-only --split test
```

## Render a demo

Run CLIP on the typing video to generate a mixed MP4 and JSON event predictions in `outputs/clip_baseline/`.

```bash
python -m scripts.clip_baseline --video data/video_library/typing_no_sound.mp4 --model RN50 --pool mean --mix
```

On Apple Silicon, run the Qwen3-VL pipeline. It writes an MP4 and JSON containing shot boundaries, model prompts and responses, event times, and ranked clips in `outputs/`.

```bash
export HF_HUB_CACHE="$PWD/data/models/huggingface"
python scripts/foley_test.py data/video_library/typing_no_sound.mp4
```

For the basketball demo with its own catalog:

```bash
python scripts/foley_test.py data/video_library/pexels_basketball_10397728.mp4 --catalog data/audio_library/demo/library.csv
```

## Rerun the retrieval benchmark

The [event labels](benchmark/events.csv) split nine animated development videos and ten real test videos by video. Each split has 19 positive events. The shared runner samples the same four frames per event and saves clip-ID and category top-k scores, paired statistics, timing, and rankings. Running both methods together requires Apple Silicon.

```bash
python -m benchmark.run_comparison --split dev --vlm-mode label --matcher bge
python -m benchmark.run_comparison --split test --vlm-mode label --matcher bge
```

Use `--catalog data/audio_library/fsd50k/library-1004.csv` to run against the historical candidate set. Use the default catalog for the 1,019-clip benchmark. To generate CLIP rankings alone on any supported platform:

```bash
python -m scripts.clip_baseline --annotations benchmark/events.csv --split test --model RN50 --pool mean --predictions outputs/clip-test.json
```

To score a pair of ranking exports without loading either model, run `python -m benchmark.evaluate benchmark/events.csv --split test --clip PATH_TO_CLIP_JSON --vlm PATH_TO_VLM_JSON`. Use predictions from the same split and pass the matching `--catalog` when scoring runs made with the historical catalog.

## Team contributions

- Armaan Nalli developed the VLM pipeline and prompt experiments and led the quantitative comparison.
- Ohm Kumblekere developed the standalone CLIP baseline and led video selection and event labeling.
- Jake Lin curated the Foley sound library and worked on mixing and rendering.
