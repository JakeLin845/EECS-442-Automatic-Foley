"""End-to-end Foley check on one silent video.

  1. The video is split into shots at scene cuts. For each shot, Qwen3-VL (MLX) looks at
     timestamped frames and lists sound events as JSON, kept inside the shot.
  2. Each event description is matched against the selected library descriptions
     (FSD50K by default, plus text-only distractors).
  3. The matched sound is looped/trimmed to the event and mixed into the video.
  4. If --reference is given (same video WITH its real audio), the timing of the
     generated soundtrack is scored against it.

Usage:
    conda activate foley
    python scripts/foley_test.py data/video_library/typing_no_sound.mp4
Outputs: outputs/<video>_foley.mp4 and outputs/<video>_foley.json
"""
import argparse
import csv
import json
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from pydub import AudioSegment
from pydub.silence import detect_leading_silence
from sentence_transformers import SentenceTransformer

VLM = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
TEXT_EMB = "sentence-transformers/all-MiniLM-L6-v2"
# Text matchers for VLM descriptions. BGE scored best in the Dec 5 benchmark; it
# expects a prefix on queries but not on catalog descriptions.
MATCHERS = {
    "bge": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: "),
    "minilm": (TEXT_EMB, ""),
}
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT / "data" / "audio_library" / "fsd50k" / "library.csv"
# Longest side of frames sent to the VLM. Qwen3-VL otherwise takes 4K frames at
# full size (~8k image tokens each).
VLM_MAX_SIDE = 1280

# A cut is a frame whose HSV histogram differs from the previous frame by more than this
# Bhattacharyya distance.
CUT_THRESHOLD = 0.5
# Events whose description says nothing should be heard.
NO_SOUND = re.compile(r"\bno (sound|sounds|action|actions|audible)\b", re.I)

# Text-only distractors: retrieval must beat these, but they have no audio file.
DISTRACTORS = ["silence, nothing makes a sound"]


def sample_frames(video, fps, out_dir):
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 30
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / native
    frames = []
    for t in np.arange(0, duration, 1 / fps):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            break
        scale = VLM_MAX_SIDE / max(f.shape[:2])
        if scale < 1:
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # Burn the timestamp into the frame so the VLM can read it.
        cv2.putText(f, f"t={t:.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        p = Path(out_dir) / f"f{len(frames):03d}.jpg"
        cv2.imwrite(str(p), f)
        frames.append((float(t), str(p)))
    cap.release()
    return frames, duration


def scene_cuts(video, threshold=CUT_THRESHOLD):
    """Times (s) of hard cuts, from HSV histogram changes between consecutive frames."""
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 30
    cuts, prev, i = [], None, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small = cv2.cvtColor(cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        hist = cv2.normalize(cv2.calcHist([small], [0, 1], None, [16, 8], [0, 180, 0, 256]), None).flatten()
        if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > threshold:
            cuts.append(round(i / native, 3))
        prev, i = hist, i + 1
    cap.release()
    return cuts


def shot_prompt(start, end, frames):
    stamps = ", ".join(f"frame {i + 1} = {t:.1f}s" for i, (t, _) in enumerate(frames))
    return (
        f"These frames are sampled in order from one {end - start:.1f}-second shot of a silent video, "
        f"from {start:.1f}s to {end:.1f}s ({stamps}); each frame also shows its timestamp. "
        "List the sounds a Foley artist would add for what you see: actions such as hitting, cutting, "
        "placing, or opening things; people, animals, bicycles, or vehicles moving or making noise; and "
        "machines or water running. Only include sounds whose source you can clearly see; base timing on "
        "when the sound is actually happening.\n\nFirst write one sentence describing what happens. Then "
        "output a JSON list where each item has a short \"description\" of the sound and its \"start\" "
        "and \"end\" time in seconds."
    )


def parse_events(text):
    """Read each complete {...} item, so a list cut off by the token limit keeps its finished items."""
    events = []
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            e = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict) and all(k in e for k in ("description", "start", "end")):
            events.append(e)
    return events


def detect_events(frames, duration, cuts, fps):
    """Prompt the VLM once per shot; keep each event inside its shot."""
    model, proc = load(VLM)
    bounds = [0.0] + [c for c in cuts if 0 < c < duration] + [duration]
    shots, events = [], []
    for start, end in zip(bounds, bounds[1:]):
        shot_frames = [(t, p) for t, p in frames if start <= t < end]
        if not shot_frames:
            continue
        prompt = shot_prompt(start, end, shot_frames)
        fmt = apply_chat_template(proc, model.config, prompt, num_images=len(shot_frames))
        out = generate(model, proc, fmt, [p for _, p in shot_frames],
                       max_tokens=800, temperature=0.0, verbose=False)
        text = getattr(out, "text", out)
        shots.append({"start": start, "end": end, "prompt": prompt, "vlm_raw": text})
        for e in parse_events(text):
            try:
                s, t = max(start, float(e["start"])), min(end, float(e["end"]))
            except (TypeError, ValueError):
                continue
            desc = str(e["description"]).strip()
            if NO_SOUND.search(desc) or s >= end:
                continue
            # A point event ("at t=24.5s") lasts one sampling interval.
            t = t if t > s else min(end, s + 1 / fps)
            # Merge back-to-back repeats of the same sound into one event.
            if events and events[-1]["description"] == desc and s - events[-1]["end"] <= 1 / fps:
                events[-1]["end"] = max(events[-1]["end"], t)
            else:
                events.append({"description": desc, "start": round(s, 3), "end": round(t, 3)})
    return shots, events


def load_library(catalog=DEFAULT_CATALOG):
    with catalog.open(encoding="utf-8", newline="") as f:
        real = list(csv.DictReader(f))
    return real + [{"sfx_id": None, "file": None, "description": d} for d in DISTRACTORS]


def place(sound, dur_ms, fade=60):
    """Strip leading/trailing silence, then loop/trim `sound` to exactly dur_ms with short fades."""
    lead = detect_leading_silence(sound, silence_threshold=-60)
    tail = detect_leading_silence(sound.reverse(), silence_threshold=-60)
    sound = sound[lead:len(sound) - tail]
    if len(sound) == 0:
        return AudioSegment.silent(dur_ms)
    reps = dur_ms // len(sound) + 1
    return (sound * reps)[:dur_ms].fade_in(fade).fade_out(fade)


def activity(audio, hop_ms=50, rel_db=-25):
    """Boolean 'sound is happening' mask: RMS within rel_db of the clip's loud frames."""
    x = np.array(audio.set_channels(1).get_array_of_samples(), dtype=np.float32)
    hop = int(audio.frame_rate * hop_ms / 1000)
    rms = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-9)
                    for i in range(0, len(x) - hop + 1, hop)])
    db = 20 * np.log10(rms + 1e-9)
    return db > (np.percentile(db, 95) + rel_db)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--reference", help="same video with its original audio, for scoring")
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG,
                    help="sound catalog CSV (default: data/audio_library/fsd50k/library.csv)")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--matcher", choices=tuple(MATCHERS), default="bge",
                    help="text model that matches VLM descriptions to the catalog (default: bge)")
    args = ap.parse_args()

    video = Path(args.video)
    catalog = args.catalog.resolve()
    lib = load_library(catalog)
    out = Path(args.out) if args.out else ROOT / "outputs" / f"{video.stem}_foley.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    timing = {}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        frames, duration = sample_frames(video, args.fps, tmp)
        cuts = scene_cuts(video)
        timing["sample_frames_s"] = time.perf_counter() - t0
        print(f"Sampled {len(frames)} frames over {duration:.1f}s; "
              f"{len(cuts) + 1} shots (cuts at {', '.join(f'{c:.2f}s' for c in cuts) or 'none'})")
        t0 = time.perf_counter()
        shots, events = detect_events(frames, duration, cuts, args.fps)
        timing["vlm_load_and_generate_s"] = time.perf_counter() - t0
        for shot in shots:
            print(f"\nVLM output for shot {shot['start']:.1f}-{shot['end']:.1f}s:\n{shot['vlm_raw'].strip()}")
        print()
        if not events:
            print("FAIL: no parseable events from the VLM.")
            return

        t0 = time.perf_counter()
        text_model, query_prefix = MATCHERS[args.matcher]
        st = SentenceTransformer(text_model)
        lib_emb = st.encode([l["description"] for l in lib], normalize_embeddings=True)

        total_ms = int(duration * 1000)
        mix = AudioSegment.silent(total_ms, frame_rate=44100)
        print("Events -> retrieval:")
        for e in events:
            scores = lib_emb @ st.encode([query_prefix + e["description"]], normalize_embeddings=True)[0]
            order = np.argsort(-scores)
            top = lib[order[0]]
            e["ranking"] = [{"sfx_id": lib[i]["sfx_id"], "description": lib[i]["description"],
                             "score": round(float(scores[i]), 4)} for i in order[:10]]
            e["placed"] = top["sfx_id"] if top["file"] else None
            top5 = ", ".join(f"{lib[i]['description']} ({scores[i]:.2f})" for i in order[:5])
            print(f"  [{e['start']:.1f}-{e['end']:.1f}s] {e['description']!r}\n    top-5: {top5}")
            if top["file"] is None:
                print("    -> top match has no audio file; skipped")
                continue
            sound = AudioSegment.from_file(catalog.parent / top["file"])
            seg = place(sound, int((e["end"] - e["start"]) * 1000))
            mix = mix.overlay(seg, position=int(e["start"] * 1000))
            print(f"    -> placed {top['file']}")

        timing["retrieve_and_mix_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        wav = Path(tmp) / "mix.wav"
        mix.export(wav, format="wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(wav),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                        "-shortest", str(out)], check=True)
        timing["render_s"] = time.perf_counter() - t0
        timing["total_s"] = time.perf_counter() - started
        timing = {k: round(v, 2) for k, v in timing.items()}
        print(f"\nWrote {out}")
        print("Timing: " + ", ".join(f"{k} {v}" for k, v in timing.items()))

        result = {
            "video": video.name, "duration": round(duration, 3), "fps": args.fps,
            "vlm_model": VLM, "text_model": text_model, "timing": timing,
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "scene_cuts": cuts, "shots": shots, "events": events,
        }
        json_path = out.with_suffix(".json")
        json_path.write_text(json.dumps(result, indent=2))
        print(f"Wrote {json_path}")

        if args.reference:
            ref = activity(AudioSegment.from_file(args.reference))
            gen = activity(mix)
            n = min(len(ref), len(gen))
            ref, gen = ref[:n], gen[:n]
            inter, union = (ref & gen).sum(), (ref | gen).sum()
            iou = inter / union if union else 1.0
            print("\nTiming check vs reference audio (50 ms bins):")
            print(f"  reference active: {ref.mean():.0%} of clip, generated active: {gen.mean():.0%}")
            print(f"  recall (ref sound covered):     {inter / max(ref.sum(), 1):.0%}")
            print(f"  precision (gen sound justified): {inter / max(gen.sum(), 1):.0%}")
            print(f"  temporal IoU:                    {iou:.2f}")
            print("  timeline (R=ref, G=gen, 1 char = 0.25 s):")
            for name, m in (("R", ref), ("G", gen)):
                print(f"  {name} " + "".join("#" if m[i:i + 5].any() else "."
                                              for i in range(0, n, 5)))


if __name__ == "__main__":
    main()
