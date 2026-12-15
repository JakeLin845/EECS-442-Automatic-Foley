"""Compare ranked Foley predictions against hand-labeled event intervals."""

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "data/audio_library/fsd50k/library.csv"
TOP_K = (1, 5, 10)


@dataclass(frozen=True)
class Event:
    video: str
    event_id: str
    start: float
    end: float
    split: str
    acceptable_ids: tuple[str, ...]
    is_negative: bool
    acceptable_categories: tuple[str, ...] = ()

    @property
    def key(self):
        return self.video, self.event_id


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: wrong number of columns")
            yield reader.line_num, row


def load_catalog(path):
    catalog = {}
    for line, row in read_rows(path, ("sfx_id", "description")):
        sfx_id = row["sfx_id"].strip()
        description = row["description"].strip()
        if not sfx_id or not description or sfx_id in catalog:
            raise ValueError(f"{path}:{line}: expected a unique sfx_id and a description")
        catalog[sfx_id] = description
    if not catalog:
        raise ValueError(f"{path} has no sound effects")
    return catalog


def load_categories(path):
    """Map each catalog sfx_id to its category, or to an empty string when the column is absent."""
    return {row["sfx_id"].strip(): row.get("category", "").strip() for _, row in read_rows(path, ("sfx_id",))}


def load_events(path, catalog):
    required = ("video", "event_id", "start", "end", "acceptable_sfx_ids", "is_negative", "split")
    events = {}
    video_splits = {}
    for line, row in read_rows(path, required):
        where = f"{path}:{line}"
        video, event_id, split = (row[key].strip() for key in ("video", "event_id", "split"))
        if not video or any(char in video for char in "/\\:") or video in {".", ".."}:
            raise ValueError(f"{where}: expected a video filename")
        if not event_id or split not in {"dev", "test"}:
            raise ValueError(f"{where}: expected an event_id and a dev or test split")
        if video_splits.setdefault(video, split) != split:
            raise ValueError(f"{where}: {video} appears in both splits")
        try:
            start, end = float(row["start"]), float(row["end"])
        except ValueError as exc:
            raise ValueError(f"{where}: expected numeric start and end times") from exc
        if not 0 <= start < end or not math.isfinite(end):
            raise ValueError(f"{where}: expected finite times with 0 <= start < end")
        flag = row["is_negative"].strip()
        if flag not in {"0", "1"}:
            raise ValueError(f"{where}: is_negative must be 0 or 1")
        ids = tuple(dict.fromkeys(s.strip() for s in row["acceptable_sfx_ids"].split("|") if s.strip()))
        unknown = set(ids) - catalog.keys()
        if unknown:
            raise ValueError(f"{where}: unknown acceptable IDs: {', '.join(sorted(unknown))}")
        if flag == "1" and ids:
            raise ValueError(f"{where}: a negative interval cannot have acceptable IDs")
        categories = tuple(dict.fromkeys(c.strip() for c in row.get("acceptable_categories", "").split("|") if c.strip()))
        event = Event(video, event_id, start, end, split, ids, flag == "1", categories)
        if event.key in events:
            raise ValueError(f"{where}: duplicate event {video}/{event_id}")
        events[event.key] = event
    return events


def retrieval_events(events, split):
    selected = [event for event in events.values() if event.split == split and not event.is_negative]
    if not selected:
        raise ValueError(f"No positive events in the {split} split")
    for event in selected:
        if not event.acceptable_ids:
            raise ValueError(f"{event.video}/{event.event_id}: add at least one acceptable_sfx_id")
    return selected


def load_predictions(path, events, catalog):
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or not isinstance(document.get("events"), list):
        raise ValueError(f"{path}: expected an object with an events array")
    predictions = {}
    for row in document["events"]:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in ("video", "event_id")):
            raise ValueError(f"{path}: each prediction needs a video and event_id")
        key = row["video"], row["event_id"]
        where = f"{path}: {key[0]}/{key[1]}"
        if key not in events or key in predictions:
            raise ValueError(f"{where}: unknown or duplicate event")
        if not isinstance(row.get("ranking"), list):
            raise ValueError(f"{where}: expected a ranking array")
        ranking = []
        seen = set()
        for result in row["ranking"]:
            sfx_id = result.get("sfx_id") if isinstance(result, dict) else None
            if not isinstance(sfx_id, str) or sfx_id not in catalog or sfx_id in seen:
                raise ValueError(f"{where}: unknown or duplicate ranked sfx_id {sfx_id!r}")
            seen.add(sfx_id)
            ranking.append(sfx_id)
        predictions[key] = ranking
    return predictions


def compare(events, clip, vlm, categories=None):
    """Score both methods by clip ID, and by category when a sfx_id-to-category map is given.

    A category hit is a ranked clip that is an acceptable ID or whose category is one of the
    event's acceptable_categories. It counts right-kind sounds the labels did not list.
    """
    methods = {"clip": clip, "vlm": vlm}
    details = []
    for event in events:
        row = {"video": event.video, "event_id": event.event_id, "start": event.start, "end": event.end,
               "acceptable_sfx_ids": list(event.acceptable_ids),
               "acceptable_categories": list(event.acceptable_categories)}
        for name, predictions in methods.items():
            if event.key not in predictions:
                raise ValueError(f"Missing {name.upper()} prediction for {event.video}/{event.event_id}")
            ranking = predictions[event.key][:max(TOP_K)]
            first_hit = next((i for i, sfx_id in enumerate(ranking, 1) if sfx_id in event.acceptable_ids), None)
            row[name] = {"ranking": ranking, "first_acceptable_rank": first_hit}
            if categories is not None:
                row[name]["first_category_rank"] = next(
                    (i for i, sfx_id in enumerate(ranking, 1)
                     if sfx_id in event.acceptable_ids or categories.get(sfx_id) in event.acceptable_categories),
                    None)
        details.append(row)

    report = {"events_scored": len(details), "metrics": topk_metrics(details, "first_acceptable_rank"),
              "stats": paired_stats(details, "first_acceptable_rank")}
    if categories is not None:
        report["category_metrics"] = topk_metrics(details, "first_category_rank")
        report["category_stats"] = paired_stats(details, "first_category_rank")
    report["events"] = details
    return report


def topk_metrics(details, field):
    count = len(details)
    metrics = {}
    for k in TOP_K:
        hits = {name: sum(row[name][field] in range(1, k + 1) for row in details) for name in ("clip", "vlm")}
        metrics[f"top_{k}"] = {
            "clip_hits": hits["clip"], "vlm_hits": hits["vlm"],
            "clip_rate": hits["clip"] / count, "vlm_rate": hits["vlm"] / count,
            "vlm_minus_clip_pp": 100 * (hits["vlm"] - hits["clip"]) / count,
        }
    return metrics


def mcnemar_exact(vlm_only, clip_only):
    """Two-sided exact McNemar p-value from the discordant event counts."""
    n = vlm_only + clip_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(vlm_only, clip_only) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_stats(details, field="first_acceptable_rank", resamples=10000, seed=0):
    """Per top-k: McNemar test on paired hits, and a 95% bootstrap CI for VLM - CLIP.

    The bootstrap resamples whole videos, because events from one video are not independent.
    """
    by_video = {}
    for row in details:
        by_video.setdefault(row["video"], []).append(row)
    videos = sorted(by_video)
    rng = random.Random(seed)
    stats = {}
    for k in TOP_K:
        hit = lambda row, name: row[name][field] in range(1, k + 1)
        vlm_only = sum(hit(r, "vlm") and not hit(r, "clip") for r in details)
        clip_only = sum(hit(r, "clip") and not hit(r, "vlm") for r in details)
        diffs = []
        for _ in range(resamples):
            rows = [r for v in (rng.choice(videos) for _ in videos) for r in by_video[v]]
            diffs.append(100 * sum(hit(r, "vlm") - hit(r, "clip") for r in rows) / len(rows))
        diffs.sort()
        stats[f"top_{k}"] = {
            "vlm_only_hits": vlm_only, "clip_only_hits": clip_only,
            "mcnemar_p": round(mcnemar_exact(vlm_only, clip_only), 4),
            "diff_pp_ci95": [round(diffs[int(0.025 * resamples)], 1), round(diffs[int(0.975 * resamples) - 1], 1)],
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--clip", type=Path, required=True, help="CLIP prediction JSON")
    parser.add_argument("--vlm", type=Path, required=True, help="VLM prediction JSON")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--out", type=Path, help="write a JSON report with per-event results")
    args = parser.parse_args()
    try:
        catalog = load_catalog(args.catalog)
        events = load_events(args.annotations, catalog)
        selected = retrieval_events(events, args.split)
        report = compare(selected, load_predictions(args.clip, events, catalog),
                         load_predictions(args.vlm, events, catalog), load_categories(args.catalog))
        report["split"] = args.split
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")

    count = report["events_scored"]
    print(f"{args.split}: {count} labeled sound events")
    for title, mkey, skey in (("Clip ID hits", "metrics", "stats"),
                              ("Category hits (acceptable ID or acceptable category)", "category_metrics", "category_stats")):
        print(title)
        for k in TOP_K:
            metric = report[mkey][f"top_{k}"]
            print(f"Top-{k}  CLIP {metric['clip_hits']}/{count} ({metric['clip_rate']:.1%})  "
                  f"VLM {metric['vlm_hits']}/{count} ({metric['vlm_rate']:.1%})  "
                  f"VLM - CLIP {metric['vlm_minus_clip_pp']:+.1f} pp")
        print("Paired statistics (McNemar exact test; 95% CI from resampling whole videos):")
        for k in TOP_K:
            st = report[skey][f"top_{k}"]
            low, high = st["diff_pp_ci95"]
            print(f"Top-{k}  VLM-only hits {st['vlm_only_hits']}, CLIP-only hits {st['clip_only_hits']}, "
                  f"p = {st['mcnemar_p']:.3f}, VLM - CLIP 95% CI [{low:+.1f}, {high:+.1f}] pp")

if __name__ == "__main__":
    main()
