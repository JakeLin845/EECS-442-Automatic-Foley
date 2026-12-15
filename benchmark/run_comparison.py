"""Run the CLIP and VLM retrieval pilot from the hand-labeled events."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmark.evaluate import DEFAULT_CATALOG, load_catalog, load_events, retrieval_events


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ROOT / "benchmark/events.csv")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--video-dir", type=Path, default=ROOT / "data/video_library")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--frames", type=int, default=4, help="shared sampled frames per event (default: 4)")
    parser.add_argument("--out-dir", type=Path, help="new directory for the rankings and report")
    parser.add_argument("--vlm-mode", choices=("label", "category"), default="label")
    parser.add_argument("--matcher", choices=("bge", "minilm"), default="bge")
    parser.add_argument("--check-only", action="store_true", help="validate inputs without loading any models")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")

    annotations = args.annotations.resolve()
    catalog_path = args.catalog.resolve()
    video_dir = args.video_dir.resolve()
    try:
        catalog = load_catalog(catalog_path)
        events = load_events(annotations, catalog)
        selected = retrieval_events(events, args.split)
        videos = sorted({event.video for event in selected})
        missing = [video for video in videos if not (video_dir / video).is_file()]
        if missing:
            raise ValueError(f"Missing input videos in {video_dir}: {', '.join(missing)}")
        silent_count = sum(event.is_negative and event.split == args.split for event in events.values())
        print(f"{args.split} split | videos: {len(videos)} | sound events: {len(selected)} | "
              f"silent intervals excluded: {silent_count} | candidate effects: {len(catalog)}", flush=True)
        if args.check_only:
            print("Input labels, catalog IDs, and video paths passed.")
            return

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = (args.out_dir or ROOT / f"outputs/benchmark-{args.split}/{timestamp}").resolve()
        if output_dir.exists():
            raise ValueError(f"Output directory already exists: {output_dir}")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        shared_args = ["--catalog", str(catalog_path), "--split", args.split]
        event_args = ["--annotations", str(annotations), "--video-dir", str(video_dir),
                      "--frames", str(args.frames), *shared_args]
        with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".comparison-") as directory:
            work = Path(directory) / "results"
            wall = {}
            started = time.perf_counter()
            subprocess.run([
                sys.executable, "-m", "scripts.feasibility_test", "--vlm-only",
                "--predictions-dir", str(work), "--vlm-mode", args.vlm_mode,
                "--matcher", args.matcher, *event_args,
            ], cwd=ROOT, check=True)
            wall["vlm_s"] = round(time.perf_counter() - started, 1)
            started = time.perf_counter()
            subprocess.run([
                sys.executable, "-m", "scripts.clip_baseline",
                "--predictions", str(work / "clip.json"), *event_args,
            ], cwd=ROOT, check=True)
            wall["clip_s"] = round(time.perf_counter() - started, 1)
            wall["events"] = len(selected)
            (work / "timing.json").write_text(json.dumps(wall, indent=2) + "\n", encoding="utf-8")
            print(f"Wall time for {len(selected)} events: VLM {wall['vlm_s']}s "
                  f"({wall['vlm_s'] / len(selected):.1f}s/event), CLIP {wall['clip_s']}s "
                  f"({wall['clip_s'] / len(selected):.1f}s/event), including model loading", flush=True)
            subprocess.run([
                sys.executable, "-m", "benchmark.evaluate", str(annotations),
                "--clip", str(work / "clip.json"), "--vlm", str(work / "vlm.json"),
                "--out", str(work / "report.json"), *shared_args,
            ], cwd=ROOT, check=True)
            work.rename(output_dir)
        print(f"Saved rankings and report to {output_dir}")
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode, "Comparison stopped. See the model or scorer error above.\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
