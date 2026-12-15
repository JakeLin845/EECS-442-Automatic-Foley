r"""Soundify-style CLIP baseline for retrieval-based Foley.

Reimplements the core of Soundify (Lin et al., UIST 2023) from the paper:
  1. sample frames (same --fps as the generative VLM pipeline, 2.0 by default)
  2. CLIP image encoder on frames, CLIP text encoder on every catalog description
  3. pool frame embeddings, rank catalog descriptions by cosine similarity, keep top-k
  4. synchronize: score every frame against each top label; runs of consecutive
     frames above a threshold become (start, end) intervals (a label may have several)
  5. optionally split into scenes with a color-histogram cut detector (--split-scenes)
  6. optionally mix the retrieved .wav files into the video (--mix)
Soundify's Grad-CAM pan/gain is out of scope.

Usage (run from repo root, conda env `foley`):
    python scripts/clip_baseline.py --video data/video_library/typing_no_sound.mp4 \
        --fps 2 --model RN50 --threshold 0.5 --out-dir outputs/clip_baseline
    python -m scripts.clip_baseline --annotations benchmark/events.csv \
        --predictions outputs/clip-test.json

Outputs per video, in --out-dir:
    <video>_clip.json   same schema as the generative VLM sidecar (events[].description/start/end/ranking)
    <video>_clip.csv    video_id,method,rank,sound_id,score,start_sec,end_sec
    <video>_scores.csv  per-frame similarity of each top label (for plots/threshold tuning)
    <video>_clip.mp4    only with --mix
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT / "data" / "audio_library" / "fsd50k" / "library.csv"
DEFAULT_PRETRAINED = {"RN50": "openai", "ViT-B-32": "laion2b_s34b_b79k"}
METHOD = "clip"


# ----------------------------------------------------------------- catalog
def clean_description(text):
    """Drop the noisy '. Recording title: ...' suffix of FSD50K descriptions."""
    return re.split(r"\.?\s*Recording title:", text)[0].strip()


def load_catalog(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["text"] = clean_description(r["description"])
    return rows


def group_by_text(rows):
    """Unique cleaned descriptions -> list of catalog row indices (clips share a label)."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["text"], []).append(i)
    return list(groups.keys()), list(groups.values())


# ----------------------------------------------------------------- video
def sample_frames(video, fps):
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 30
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / native
    times, frames = [], []
    for t in np.arange(0, duration, 1 / fps):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            break
        times.append(float(t))
        frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return times, frames, duration


def detect_cuts(frames, thresh=0.5):
    """Indices i where a scene starts (histogram distance between frames i-1 and i is large)."""
    hists = []
    for im in frames:
        hsv = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        hists.append(cv2.normalize(h, h).flatten())
    cuts = [0]
    for i in range(1, len(hists)):
        if cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA) > thresh:
            cuts.append(i)
    return cuts


# ----------------------------------------------------------------- CLIP + cache
def norm(x):
    return x / x.norm(dim=-1, keepdim=True)


def load_clip(model_name, pretrained):
    import open_clip

    config = open_clip.get_pretrained_cfg(model_name, pretrained)
    model, _, prep = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, force_quick_gelu=config.get("quick_gelu", False),
        cache_dir=str(ROOT / "data/models/open_clip"))
    model.eval()
    return model, prep, open_clip.get_tokenizer(model_name)


def save_embeddings(cache_file, embeddings):
    descriptor, name = tempfile.mkstemp(dir=cache_file.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            np.save(file, embeddings)
        temporary.replace(cache_file)
    finally:
        temporary.unlink(missing_ok=True)


def encode_texts(model, tok, texts, cache_file):
    if cache_file.exists():
        return np.load(cache_file)

    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            out.append(norm(model.encode_text(tok(texts[i:i + 128]))).numpy())
    emb = np.concatenate(out)
    save_embeddings(cache_file, emb)
    return emb


def encode_frames(model, prep, frames, cache_file=None):
    if cache_file is not None and cache_file.exists():
        return np.load(cache_file)

    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(frames), 32):
            out.append(norm(model.encode_image(torch.stack([prep(f) for f in frames[i:i + 32]]))).numpy())
    emb = np.concatenate(out)
    if cache_file is not None:
        save_embeddings(cache_file, emb)
    return emb


def catalog_embeddings(model, tok, texts, args):
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(json.dumps([args.model, args.pretrained, texts]).encode()).hexdigest()[:12]
    return encode_texts(model, tok, texts, args.cache_dir / f"clip_text_{key}.npy")


# ----------------------------------------------------------------- scoring / timing
def pool(frame_emb, how):
    if how == "mean":
        v = frame_emb.mean(0)
    elif how == "middle":
        v = frame_emb[len(frame_emb) // 2]
    else:
        raise ValueError(how)
    return v / np.linalg.norm(v)


def pooled_scores(frame_emb, text_emb, how):
    """Clip-level cosine of every text vs. the pooled frames. 'max' pools the scores, not the embeddings."""
    if how == "max":
        return (frame_emb @ text_emb.T).max(0)
    return text_emb @ pool(frame_emb, how)


def frame_scores(frame_emb, text_emb, label_idx, mode, temp=100.0):
    """Per-frame score of one label. 'prob': softmax over the whole library (scale-free,
    ~1 when the label is the best match for that frame). 'cos': raw cosine."""
    sims = frame_emb @ text_emb.T                       # (frames, labels)
    if mode == "cos":
        return sims[:, label_idx]
    z = temp * sims
    z = np.exp(z - z.max(1, keepdims=True))
    return (z / z.sum(1, keepdims=True))[:, label_idx]


def runs_to_intervals(times, scores, threshold, smooth, min_dur, step, duration):
    """Smooth, threshold, group consecutive frames, drop runs shorter than min_dur seconds."""
    s = np.asarray(scores, dtype=float)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        s = np.convolve(np.pad(s, (smooth // 2, smooth - 1 - smooth // 2), mode="edge"), k, mode="valid")
    on = s >= threshold
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            start, end = times[i], min(times[j] + step, duration)
            if end - start >= min_dur:
                out.append((round(start, 3), round(end, 3)))
            i = j + 1
        else:
            i += 1
    return out


# ----------------------------------------------------------------- mixing
def place(sound, dur_ms, fade=60):
    """Copy of foley_test.place (that module imports MLX at import time, so we can't reuse it)."""
    from pydub import AudioSegment
    from pydub.silence import detect_leading_silence
    lead = detect_leading_silence(sound, silence_threshold=-60)
    tail = detect_leading_silence(sound.reverse(), silence_threshold=-60)
    sound = sound[lead:len(sound) - tail]
    if len(sound) == 0:
        return AudioSegment.silent(dur_ms)
    reps = dur_ms // len(sound) + 1
    return (sound * reps)[:dur_ms].fade_in(fade).fade_out(fade)


def mix_video(video, duration, events, catalog_dir, out_path, n_labels):
    from pydub import AudioSegment
    mix = AudioSegment.silent(int(duration * 1000), frame_rate=44100)
    for e in events:
        if e["rank"] > n_labels:
            continue
        for s, t in e["intervals"]:
            snd = AudioSegment.from_file(catalog_dir / e["file"])
            mix = mix.overlay(place(snd, int((t - s) * 1000)), position=int(s * 1000))
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "mix.wav"
        mix.export(wav, format="wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(wav),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                        "-shortest", str(out_path)], check=True)


# ----------------------------------------------------------------- main
def run_video(video, args, model, prep, rows, texts, groups, text_emb, cache_dir):
    times, frames, duration = sample_frames(video, args.fps)
    key = hashlib.md5(f"{video.resolve()}{video.stat().st_mtime}{args.fps}{args.model}{args.pretrained}".encode()).hexdigest()[:12]
    frame_emb = encode_frames(model, prep, frames, cache_dir / f"clip_frames_{video.stem}_{key}.npy")
    step = 1 / args.fps

    cuts = detect_cuts(frames) if args.split_scenes else [0]
    bounds = list(zip(cuts, cuts[1:] + [len(frames)]))
    events, score_cols = [], {}
    for scene_no, (a, b) in enumerate(bounds):
        femb, ft = frame_emb[a:b], times[a:b]
        sc = pooled_scores(femb, text_emb, args.pool)
        order = np.argsort(-sc)[:args.topk]
        for rank, li in enumerate(order, 1):
            fs = frame_scores(femb, text_emb, li, args.score_mode)
            ivs = runs_to_intervals(ft, fs, args.threshold, args.smooth, args.min_dur, step,
                                    min(duration, ft[-1] + step))
            row = rows[groups[li][0]]
            score_cols[f"s{scene_no}_r{rank}_{row['sfx_id']}"] = (a, fs)
            events.append({
                "description": texts[li], "rank": rank, "scene": scene_no,
                "sfx_id": row["sfx_id"], "file": row["file"], "score": round(float(sc[li]), 4),
                "intervals": ivs,
                "start": ivs[0][0] if ivs else None, "end": ivs[-1][1] if ivs else None,
                "ranking": [{"sfx_id": rows[groups[j][0]]["sfx_id"], "description": texts[j],
                             "score": round(float(sc[j]), 4)} for j in np.argsort(-sc)[:10]],
            })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    with open(out / f"{stem}_clip.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "method", "rank", "sound_id", "score", "start_sec", "end_sec"])
        for e in events:
            for s, t in (e["intervals"] or [("", "")]):
                w.writerow([video.name, METHOD, e["rank"], e["sfx_id"], e["score"], s, t])
    with open(out / f"{stem}_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_sec"] + list(score_cols))
        for i, t in enumerate(times):
            w.writerow([t] + [round(float(v[i - a]), 5) if 0 <= i - a < len(v) else "" for a, v in score_cols.values()])
    result = {
        "video": video.name, "duration": round(duration, 3), "fps": args.fps, "method": METHOD,
        "clip_model": f"{args.model}/{args.pretrained}", "pool": args.pool,
        "score_mode": args.score_mode, "threshold": args.threshold, "smooth": args.smooth,
        "min_dur": args.min_dur, "split_scenes": args.split_scenes, "scene_cuts": cuts,
        "run_at": datetime.now().isoformat(timespec="seconds"), "events": events,
    }
    (out / f"{stem}_clip.json").write_text(json.dumps(result, indent=2))
    if args.mix:
        mix_video(video, duration, events, args.catalog.parent, out / f"{stem}_clip.mp4", args.mix_labels)

    print(f"\n{video.name}  ({duration:.1f}s, {len(frames)} frames @ {args.fps} fps, scenes={len(bounds)})")
    for e in events:
        ivs = ", ".join(f"{s:.1f}-{t:.1f}s" for s, t in e["intervals"]) or "no frames above threshold"
        print(f"  #{e['rank']} {e['sfx_id']:<14} {e['score']:.3f}  {e['description'][:45]:<45} {ivs}")


def run_benchmark(args):
    """Rank all catalog clip IDs within each labeled sound event."""
    from benchmark.evaluate import TOP_K, load_catalog as load_benchmark_catalog, load_events, retrieval_events
    from .retrieval import frames_in, ranked_effects

    catalog = load_benchmark_catalog(args.catalog)
    selected = retrieval_events(load_events(args.annotations, catalog), args.split)
    videos = {name: args.video_dir / name for name in dict.fromkeys(event.video for event in selected)}
    for video in videos.values():
        if not video.is_file():
            raise ValueError(f"missing benchmark video {video}")

    ids = list(catalog)
    model, prep, tok = load_clip(args.model, args.pretrained)
    text_emb = catalog_embeddings(model, tok, list(catalog.values()), args)
    print(f"{args.split}: ranking {len(ids)} clips with CLIP {args.model}/{args.pretrained}", flush=True)
    predictions = []
    for event in selected:
        frames = frames_in(videos[event.video], event.start, event.end, args.frames)
        if not frames:
            raise ValueError(f"no readable frames in {event.video}/{event.event_id} ({event.start:g}–{event.end:g}s)")
        frame_emb = encode_frames(model, prep, [frame for _, frame in frames])
        scores = pooled_scores(frame_emb, text_emb, args.pool)
        predictions.append({"video": event.video, "event_id": event.event_id,
                            "ranking": ranked_effects(ids, scores, max(TOP_K))})

    result = {"clip_model": f"{args.model}/{args.pretrained}", "pool": args.pool,
              "frames_per_event": args.frames, "split": args.split, "events": predictions}
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.predictions}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", nargs="+", type=Path)
    inputs.add_argument("--annotations", type=Path, help="benchmark event CSV")
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--video-dir", type=Path, default=ROOT / "data/video_library", help="benchmark videos")
    ap.add_argument("--split", choices=("dev", "test"), default="test", help="benchmark split (default: test)")
    ap.add_argument("--frames", type=int, default=4, help="sampled frames per annotated event")
    ap.add_argument("--predictions", type=Path, help="output JSON for the benchmark scorer")
    ap.add_argument("--fps", type=float, default=2.0, help="must match the generative VLM pipeline (2.0)")
    ap.add_argument("--model", default="RN50", choices=["RN50", "ViT-B-32"])
    ap.add_argument("--pretrained", default=None, help="open_clip weights tag (default per model)")
    ap.add_argument("--pool", default="mean", choices=["mean", "max", "middle"],
                    help="how frames are pooled for retrieval")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--score-mode", default="prob", choices=["prob", "cos"],
                    help="per-frame score used for timing: library softmax prob, or raw cosine")
    ap.add_argument("--threshold", type=float, default=0.5, help="TUNE ON DEV CLIPS ONLY")
    ap.add_argument("--smooth", type=int, default=3, help="moving-average window, frames")
    ap.add_argument("--min-dur", type=float, default=0.5, help="drop intervals shorter than this (s)")
    ap.add_argument("--split-scenes", action="store_true", help="color-histogram cut detection")
    ap.add_argument("--mix", action="store_true", help="write <video>_clip.mp4 with the sounds placed")
    ap.add_argument("--mix-labels", type=int, default=1, help="how many top labels to place when mixing")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "clip_baseline"))
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "cache")
    args = ap.parse_args()
    args.pretrained = args.pretrained or DEFAULT_PRETRAINED[args.model]
    if args.annotations:
        if not __package__:
            ap.error("run annotation mode as python -m scripts.clip_baseline from the repository root")
        if not args.predictions or args.frames < 1:
            ap.error("--annotations requires --predictions and a positive --frames count")
        if args.mix or args.split_scenes:
            ap.error("--mix and --split-scenes require --video")
        try:
            run_benchmark(args)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        return
    if args.predictions:
        ap.error("--predictions requires --annotations")

    rows = load_catalog(args.catalog)
    texts, groups = group_by_text(rows)
    model, prep, tok = load_clip(args.model, args.pretrained)
    text_emb = catalog_embeddings(model, tok, texts, args)
    print(f"{len(rows)} clips -> {len(texts)} unique descriptions; CLIP {args.model}/{args.pretrained}")
    for v in args.video:
        run_video(v, args, model, prep, rows, texts, groups, text_emb, args.cache_dir)


if __name__ == "__main__":
    main()
