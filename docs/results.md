# Benchmark results

The original prompt and model comparisons used the [1,004-clip catalog](../data/audio_library/fsd50k/library-1004.csv). The later category-scoring runs used the [1,019-clip catalog](../data/audio_library/fsd50k/library.csv). Within each run, both methods rank the same catalog using the same four frames sampled inside each labeled sound event. A clip-ID hit means an acceptable clip ID from `benchmark/events.csv` appears among the first k results. The dev split has 9 animated videos and the test split has 10 real videos. Each split has 19 positive sound events. The [reported counts CSV](../benchmark/reported_results.csv) records both sets of results.

## Retrieval

| Method | Dev top-1 / top-5 / top-10 | Test top-1 / top-5 / top-10 |
| --- | --- | --- |
| CLIP RN50, mean pooling | 3 / 4 / 7 | 8 / 11 / 14 |
| Qwen3-VL, original prompt, MiniLM matcher | 3 / 4 / 7 | not run |
| Qwen3-VL, description prompt, MiniLM matcher | 10 / 13 / 16 | 6 / 10 / 12 |
| **Qwen3-VL, description prompt, BGE matcher (main result)** | **12 / 14 / 17** | **11 / 13 / 14** |
| Qwen3-VL, category picking, BGE matcher (ablation) | 10 / 14 / 15 | 12 / 13 / 17 |

- The main configuration was chosen on dev before its test run. The category configuration is reported as an ablation because it scored lower on dev.
- The initial MiniLM test run included category mismatches such as computer typing retrieved as typewriter sounds, cars as road traffic, and door closing as door creaks.
- Removing the ". Recording title: ..." suffix from catalog descriptions lowered dev scores for every method and was not adopted.
- On development data, BGE outscored MPNet and CLAP. RN50 with mean pooling performed best among the tested CLIP models and pooling options.

## Paired statistics on test

McNemar exact test on events where the methods disagree, and a 95% bootstrap interval for VLM minus CLIP that resamples whole videos (10,000 resamples).

| Configuration | k | VLM-only hits | CLIP-only hits | p | VLM − CLIP, 95% CI (pp) |
| --- | --- | --- | --- | --- | --- |
| Description + BGE | 1 | 4 | 1 | 0.375 | −6.7 to +41.2 |
| Description + BGE | 5 | 3 | 1 | 0.625 | −11.8 to +31.8 |
| Category + BGE | 1 | 6 | 2 | 0.289 | −16.7 to +47.4 |
| Category + BGE | 10 | 4 | 1 | 0.375 | 0.0 to +33.3 |

The paired top-1 and top-5 differences for the main description + BGE configuration did not reach statistical significance across the 19 test events.

## Run time

Wall-clock time on an Apple Silicon Mac with 24 GB of memory, including model loading. Frames sent to Qwen3-VL are capped at 1280 px on the longest side.

| Method | Dev (360p animation) | Test (up to 4K video) |
| --- | --- | --- |
| CLIP | 0.3 s per event | 0.6 s per event |
| Qwen3-VL, description + BGE | 1.2 s per event | 3.4 s per event |
| Qwen3-VL, category + BGE | 1.7 s per event | 3.9 s per event |

The full VLM Foley pipeline (`scripts/foley_test.py`) took 7 s for the 10.7-second typing clip, 20 s for the door clip, and 38 s for the 15.5-second traffic clip. Most of that time is Qwen3-VL.

## Category scoring

Clip-ID scoring counts only the recordings listed in `acceptable_sfx_ids`. Category scoring also counts a ranked clip whose catalog category is in the event's `acceptable_categories`. The team added this metric after seeing the initial test results.

These runs use the current catalog of 1,019 clips: the original 1,004 plus 14 ESC-50 clips and one additional typing recording from the prototype library. The team recorded identical test rankings for the 1,004- and 1,019-clip runs.

| Configuration | Split | Clip ID top-1 / top-5 / top-10 | Category top-1 / top-5 / top-10 |
| --- | --- | --- | --- |
| CLIP | dev | 2 / 4 / 7 | 6 / 9 / 13 |
| Qwen3-VL, description + BGE | dev | 12 / 14 / 16 | 13 / 15 / 17 |
| Qwen3-VL, category + BGE | dev | 10 / 13 / 15 | 13 / 14 / 15 |
| CLIP | test | 8 / 11 / 14 | 10 / 12 / 14 |
| **Qwen3-VL, description + BGE** | **test** | **11 / 13 / 14** | **14 / 15 / 15** |
| Qwen3-VL, category + BGE | test | 12 / 13 / 17 | 16 / 16 / 17 |

Paired statistics on test with category scoring:

| Configuration | k | VLM-only hits | CLIP-only hits | p | VLM − CLIP, 95% CI (pp) |
| --- | --- | --- | --- | --- | --- |
| Description + BGE | 1 | 4 | 0 | 0.125 | 0.0 to +45.5 |
| Description + BGE | 5 | 3 | 0 | 0.250 | 0.0 to +28.6 |
| Category + BGE | 1 | 7 | 1 | 0.070 | 0.0 to +53.8 |
| Category + BGE | 5 | 5 | 1 | 0.219 | −10.0 to +44.0 |

Under category scoring, the main VLM configuration led CLIP by four test events at top-1. This difference did not reach statistical significance. The primary results use clip-ID scoring.

## Reproduce the test run

Run the description + BGE test configuration with `python -m benchmark.run_comparison --split test --vlm-mode label --matcher bge`. The command writes new rankings and reports under `outputs/`. The original per-event ranking exports were unavailable for this snapshot.

## Windows CLIP verification

RN50 with mean pooling ran on Windows CPU using Python 3.14.3, OpenCV 5.0.0, OpenCLIP 4.2.2, and PyTorch 2.15.0. The earlier Windows run used the 1,004-clip catalog. The refreshed run used the 1,019-clip catalog. Both used four frames per event, and both sets of predictions were evaluated with the refreshed category scorer. These independent CLIP runs produced different results from the team runs above. Qwen3-VL requires the Apple Silicon environment.

| Catalog | Split | Clip ID top-1 / top-5 / top-10 | Category top-1 / top-5 / top-10 | Predictions |
| ---: | --- | --- | --- | --- |
| 1,004 | Dev | 1 / 4 / 7 | 1 / 5 / 9 | [CLIP dev (1,004)](../benchmark/predictions/clip-windows-1004-dev.json) |
| 1,004 | Test | 9 / 12 / 15 | 11 / 12 / 15 | [CLIP test (1,004)](../benchmark/predictions/clip-windows-1004-test.json) |
| 1,019 | Dev | 0 / 3 / 5 | 4 / 10 / 12 | [CLIP dev (1,019)](../benchmark/predictions/clip-windows-1019-dev.json) |
| 1,019 | Test | 9 / 11 / 15 | 11 / 11 / 15 | [CLIP test (1,019)](../benchmark/predictions/clip-windows-1019-test.json) |
