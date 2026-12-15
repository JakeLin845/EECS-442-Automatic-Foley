"""Smoke test: sample frames from a video and ask Qwen3-VL (MLX, 4-bit) for sound events.

Usage:
    conda activate foley
    python scripts/vlm_smoke_test.py path/to/video.mp4 [--fps 1] [--max-frames 8]
"""
import argparse
import tempfile
from pathlib import Path

import cv2
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

MODEL = "mlx-community/Qwen3-VL-4B-Instruct-4bit"


def sample_frames(video_path, fps, max_frames, out_dir):
    cap = cv2.VideoCapture(str(video_path))
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(native_fps / fps))
    frames, idx = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t = idx / native_fps
            p = Path(out_dir) / f"frame_{len(frames):03d}.jpg"
            cv2.imwrite(str(p), frame)
            frames.append((t, str(p)))
        idx += 1
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=8)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        frames = sample_frames(args.video, args.fps, args.max_frames, tmp)
        print(f"Sampled {len(frames)} frames at t = {[round(t, 1) for t, _ in frames]} s")

        model, processor = load(MODEL)
        times = ", ".join(f"frame {i + 1} = {t:.1f}s" for i, (t, _) in enumerate(frames))
        prompt = (
            f"These are frames sampled in order from a silent video ({times}). "
            "List the sound-producing events a Foley artist would add. For each, give "
            "a short description and the approximate start and end time in seconds."
        )
        formatted = apply_chat_template(processor, model.config, prompt, num_images=len(frames))
        out = generate(model, processor, formatted, [p for _, p in frames],
                       max_tokens=300, temperature=0.0, verbose=False)
        print(getattr(out, "text", out))


if __name__ == "__main__":
    main()
