"""Feasibility test: VLM-description retrieval vs CLIP frame retrieval on one video.

Retrieval compares text descriptions and sampled frames. With benchmark
annotations, both methods rank clip IDs from the same catalog.

Usage:
    conda activate foley
    python scripts/feasibility_test.py clip.mp4                       # 3 s windows
    python scripts/feasibility_test.py clip.mp4 --events 0-3,3-6,6-9  # your own intervals
"""
import argparse
import csv
import json
import re
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .retrieval import frames_in, ranked_effects
else:
    from retrieval import frames_in, ranked_effects

VLM = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
TEXT_EMB = "sentence-transformers/all-MiniLM-L6-v2"
# Benchmark text matchers. BGE scored best on the dev split (Dec 5); it expects a
# prefix on queries but not on the catalog descriptions.
MATCHERS = {
    "bge": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: "),
    "minilm": (TEXT_EMB, ""),
}
# Longest side of frames sent to the VLM. Qwen3-VL otherwise takes 4K frames at
# full size (~8k image tokens each). CLIP still receives the original frames.
VLM_MAX_SIDE = 1280

# Toy library with deliberate near-confusers (e.g. typing vs idle office).
LIBRARY = [
    "typing on a computer keyboard", "quiet office room ambience, no activity",
    "mouse clicking", "footsteps on a hardwood floor", "footsteps on gravel",
    "door opening and closing", "knocking on a door", "water pouring into a glass",
    "water splashing", "running faucet", "chopping vegetables on a cutting board",
    "glass clinking", "paper rustling", "turning a book page", "writing with a pen on paper",
    "basketball bouncing", "hands clapping", "dog barking", "car engine idling",
    "car passing by on a street", "birds chirping outdoors", "wind blowing", "rain falling",
    "crunching chips while eating", "zipper opening", "drawer sliding open",
    "plates and dishes clattering", "phone vibrating on a table", "clothes rustling",
    "silence, nothing makes a sound",
]


def video_duration(video):
    cap = cv2.VideoCapture(str(video))
    d = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()
    return d


def parse_categories(text, categories, category_emb, encode_query, limit=5):
    """Split a category-mode answer into (description, chosen categories).

    Names not in the catalog map to the nearest category by the text matcher.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first = lines[0] if lines else text
    desc = re.sub(r"^(sound effect|sound source|description|sound)\s*:\s*", "", first, flags=re.I)
    desc = re.split(r"\s*Categories\s*:", desc, flags=re.I)[0].strip() or first
    match = re.search(r"Categories\s*:\s*(.+)", text, re.I | re.S)
    names = re.split(r"[,\n]", match.group(1)) if match else []
    chosen = []
    for name in names:
        name = name.strip(" .`'\"*").lower().replace(" ", "_")
        if not name:
            continue
        if name not in categories:
            name = categories[int(np.argmax(category_emb @ encode_query([name.replace("_", " ")])[0]))]
        if name not in chosen:
            chosen.append(name)
        if len(chosen) == limit:
            break
    return desc, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--events", help="comma-separated start-end seconds, e.g. 0-3,3-6")
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--annotations", type=Path, help="benchmark event CSV; run with python -m scripts.feasibility_test")
    ap.add_argument("--catalog", type=Path, help="shared benchmark catalog CSV")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--video-dir", type=Path, default=Path("data/video_library"))
    ap.add_argument("--predictions-dir", type=Path, help="write rankings for the benchmark scorer")
    ap.add_argument("--vlm-only", action="store_true", help="export only vlm.json in annotation mode")
    ap.add_argument("--vlm-mode", choices=("label", "category"), default="label",
                    help="annotation mode: 'label' matches the VLM description to the catalog; "
                         "'category' also asks the VLM to pick five catalog categories")
    ap.add_argument("--matcher", choices=tuple(MATCHERS), default="bge",
                    help="annotation mode text matcher for VLM descriptions (default: bge)")
    args = ap.parse_args()
    if args.frames < 1:
        ap.error("--frames must be positive")
    if args.annotations:
        if not __package__:
            ap.error("run annotation mode as python -m scripts.feasibility_test from the repository root")
        if args.video or args.events or not args.predictions_dir:
            ap.error("--annotations requires --predictions-dir and supplies the videos and intervals")
        from benchmark.evaluate import DEFAULT_CATALOG, TOP_K, load_catalog, load_events, retrieval_events

        try:
            catalog = load_catalog(args.catalog or DEFAULT_CATALOG)
            selected = retrieval_events(load_events(args.annotations, catalog), args.split)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        jobs = [(args.video_dir / event.video, event.event_id, event.start, event.end) for event in selected]
        for video in dict.fromkeys(job[0] for job in jobs):
            if not video.is_file():
                ap.error(f"missing benchmark video {video}")
        ids = list(catalog)
        descriptions = list(catalog.values())
        with open(args.catalog or DEFAULT_CATALOG, encoding="utf-8-sig", newline="") as f:
            category_of = {r["sfx_id"]: r["category"] for r in csv.DictReader(f)}
        categories = sorted(set(category_of.values()))
    else:
        if not args.video or args.catalog or args.predictions_dir or args.vlm_only:
            ap.error("provide a video for toy mode, or use --annotations for benchmark mode")
        if args.events:
            events = [tuple(map(float, e.split("-"))) for e in args.events.split(",")]
        else:
            d = video_duration(args.video)
            events = [(s, min(s + args.window, d)) for s in np.arange(0, d - 0.5, args.window)]
        jobs = [(Path(args.video), str(i), s, e) for i, (s, e) in enumerate(events)]
        descriptions = LIBRARY

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from sentence_transformers import SentenceTransformer

    print("Loading models...")
    t_start = time.perf_counter()
    vlm, proc = load(VLM)
    matcher, query_prefix = MATCHERS[args.matcher] if args.annotations else (TEXT_EMB, "")
    st = SentenceTransformer(matcher)
    encode_query = lambda texts: st.encode([query_prefix + t for t in texts], normalize_embeddings=True)
    lib_st = st.encode(descriptions, normalize_embeddings=True)
    if args.annotations and args.vlm_mode == "category":
        category_st = st.encode([c.replace("_", " ") for c in categories], normalize_embeddings=True)
    load_seconds = time.perf_counter() - t_start
    gen_seconds = []
    results = {"vlm": []}
    if not args.vlm_only:
        import open_clip
        import torch

        clip, _, prep = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        tok = open_clip.get_tokenizer("ViT-B-32")
        clip.eval()
        with torch.no_grad():
            lib_clip = clip.encode_text(tok(descriptions))
            lib_clip = (lib_clip / lib_clip.norm(dim=-1, keepdim=True)).numpy()
        results["clip"] = []

    frame_ext = "png" if args.annotations else "jpg"
    with tempfile.TemporaryDirectory() as tmp:
        for i, (video, event_id, s, e) in enumerate(jobs):
            frames = frames_in(video, s, e, args.frames)
            if not frames:
                if args.annotations:
                    ap.error(f"no readable frames in {video.name}/{event_id} ({s:g}–{e:g}s)")
                continue

            # --- VLM description -> text retrieval
            paths = []
            for j, (_, im) in enumerate(frames):
                p = Path(tmp) / f"e{i}_{j}.{frame_ext}"
                small = im.copy()
                small.thumbnail((VLM_MAX_SIDE, VLM_MAX_SIDE))
                small.save(p)
                paths.append(str(p))
            head = f"These {len(frames)} frames are in order from a {e - s:.1f}-second silent clip. "
            if args.annotations and args.vlm_mode == "category":
                prompt = head + (
                    "Something in this clip makes a sound. On the first line, describe the main sound "
                    "effect a Foley artist should add, as a short sound-library description: the sound "
                    "source and what it is doing, in plain words. On the second line, write 'Categories:' "
                    "followed by the five categories from the list below that best match the sound, best "
                    "first, separated by commas and copied exactly.\n\nCategories to choose from: "
                    + ", ".join(categories)
                )
            elif args.annotations:
                # Benchmark events are labeled sound events, so the prompt offers no
                # "silence" answer and asks for a sound-library style description.
                # Chosen on the dev split (Dec 5): top-1 10/19 vs 3/19 for the old prompt.
                prompt = head + (
                    "Something in this clip makes a sound. Name the main sound effect a Foley "
                    "artist should add, as a short sound-library description: the sound source "
                    "and what it is doing, in plain words (for example 'a dog barking' or "
                    "'glass shattering on a tile floor'). Answer with the description only."
                )
            else:
                prompt = head + (
                    "In one short phrase, describe the main sound a Foley artist should add "
                    "(focus on the action, not just visible objects). If nothing in the clip "
                    "would make a sound, answer 'silence'."
                )
            fmt = apply_chat_template(proc, vlm.config, prompt, num_images=len(paths))
            t_gen = time.perf_counter()
            desc = generate(vlm, proc, fmt, paths, max_tokens=160 if args.vlm_mode == "category" else 120,
                            temperature=0.0, verbose=False)
            gen_seconds.append(time.perf_counter() - t_gen)
            desc = getattr(desc, "text", desc).strip()
            chosen = []
            if args.annotations and args.vlm_mode == "category":
                desc, chosen = parse_categories(desc, categories, category_st, encode_query)
            elif args.annotations and desc:
                desc = desc.splitlines()[0].strip()
            vlm_scores = lib_st @ encode_query([desc])[0]
            if chosen:
                # Clips in the VLM's chosen categories come first, in the VLM's order;
                # the text matcher orders clips within each category.
                rank_of = {c: len(chosen) - r for r, c in enumerate(chosen)}
                vlm_scores = vlm_scores + 10 * np.array([rank_of.get(category_of[i], 0) for i in ids])

            if args.annotations:
                print(f"{video.name}/{event_id} [{s:g}–{e:g}s] VLM: {desc}"
                      + (f" | categories: {', '.join(chosen)}" if chosen else ""))
                results["vlm"].append({"video": video.name, "event_id": event_id,
                                       "ranking": ranked_effects(ids, vlm_scores, max(TOP_K))})
                if args.vlm_only:
                    continue

            # --- CLIP frames -> library text
            with torch.no_grad():
                img = clip.encode_image(torch.stack([prep(im) for _, im in frames]))
                img = img / img.norm(dim=-1, keepdim=True)
                img = img.mean(0)
                img = (img / img.norm()).numpy()
            clip_scores = lib_clip @ img

            if args.annotations:
                results["clip"].append({"video": video.name, "event_id": event_id,
                                        "ranking": ranked_effects(ids, clip_scores, max(TOP_K))})
                continue

            print(f"\n=== Event {i}: {s:.1f}-{e:.1f}s ===")
            print(f"VLM says: {desc!r}")
            print(f"{'VLM top-5':<45}| CLIP top-5")
            vt, ct = np.argsort(-vlm_scores)[:5], np.argsort(-clip_scores)[:5]
            for a, b in zip(vt, ct):
                print(f"  {LIBRARY[a][:36]:<36} {vlm_scores[a]:.2f}  |  "
                      f"{LIBRARY[b][:36]:<36} {clip_scores[b]:.2f}")


    timing = {"model_load_s": round(load_seconds, 2),
              "vlm_generate_mean_s": round(float(np.mean(gen_seconds)), 2) if gen_seconds else None,
              "vlm_generate_total_s": round(float(np.sum(gen_seconds)), 2),
              "total_s": round(time.perf_counter() - t_start, 2), "events": len(gen_seconds)}
    print(f"Timing: load {timing['model_load_s']}s, VLM {timing['vlm_generate_mean_s']}s/event, "
          f"total {timing['total_s']}s for {timing['events']} events")
    if args.annotations:
        args.predictions_dir.mkdir(parents=True, exist_ok=True)
        for name, events in results.items():
            path = args.predictions_dir / f"{name}.json"
            doc = {"events": events}
            if name == "vlm":
                doc.update(vlm_mode=args.vlm_mode, matcher=matcher, timing=timing)
            path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
