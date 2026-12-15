"""Build the demo catalog: the default catalog plus longer Freesound recordings for demo videos.

The demo catalog is separate from the benchmark catalog, so benchmark results do not change.
It lists every row of data/audio_library/fsd50k/library.csv (paths rewritten to stay valid) and
adds full-length recordings for sounds that the default catalog lacks or covers only with short
clips. Downloads are Freesound's full-length HQ MP3 previews, which need no API key.

    python scripts/build_demo_library.py
    python scripts/foley_test.py data/video_library/pexels_basketball_10397728.mp4 \
        --catalog data/audio_library/demo/library.csv
"""

import csv
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/audio_library/fsd50k/library.csv"
DEMO = ROOT / "data/audio_library/demo"
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
BY4 = "https://creativecommons.org/licenses/by/4.0/"

# (freesound id, uploader, preview URL, license, category, description, recording title, seconds)
SOUNDS = [
    (453757, "kyles", "https://cdn.freesound.org/previews/453/453757_612689-hq.mp3", CC0,
     "basketball_dribble", "a basketball dribbled on an outdoor hard court",
     "basketball ext dribble bounce hard surface.flac", 23.9),
    (451642, "toddcircle", "https://cdn.freesound.org/previews/451/451642_9133009-hq.mp3", CC0,
     "basketball_dribble", "a basketball bouncing repeatedly",
     "basketball bounce.wav", 17.2),
    (262507, "OBXJohn", "https://cdn.freesound.org/previews/262/262507_3719168-hq.mp3", CC0,
     "basketball_dribble", "a person dribbling a basketball",
     "Dribbling basketball", 44.8),
    (262506, "OBXJohn", "https://cdn.freesound.org/previews/262/262506_3719168-hq.mp3", CC0,
     "basketball_shot", "a basketball dribbled and shot at a hoop",
     "Basketball dribbling and shooting", 44.2),
    (381410, "fattirewhitey", "https://cdn.freesound.org/previews/381/381410_4838185-hq.mp3", CC0,
     "basketball_shot", "a basketball shot hitting the rim on an outdoor court",
     "Outdoor Basketball Shot.wav", 12.8),
    (518048, "Hann90", "https://cdn.freesound.org/previews/518/518048_3663300-hq.mp3", CC0,
     "basketball_shot", "a basketball swishing through the net",
     "Basketball Net Swish Sound.wav", 6.0),
    (616906, "Trashcan_Studios", "https://cdn.freesound.org/previews/616/616906_12973965-hq.mp3", BY4,
     "basketball_court_ambience", "ambience of an outdoor city basketball court",
     "005-NYC outdoor basketball court, ambience .wav", 43.9),
    # Anime clip (anime_silent.mp4): countryside cycling, a cat, garden, cooking, lunch box.
    (846064, "TSP-Talk", "https://cdn.freesound.org/previews/846/846064_14079354-hq.mp3", CC0,
     "cat_purring", "a cat purring contentedly",
     "Norwegian Forest Cat – Purring & Grooming in Quiet", 104.0),
    (866343, "busukbangak", "https://cdn.freesound.org/previews/866/866343_12867887-hq.mp3", CC0,
     "cat_purring", "a cat purring softly",
     "cat purring loop", 23.1),
    (760374, "Colonnades", "https://cdn.freesound.org/previews/760/760374_11666191-hq.mp3", CC0,
     "vegetable_chopping", "a knife chopping leafy greens on a wooden cutting board",
     "Chopping Lettuce on a Cutting Board", 11.2),
    (272220, "spanrucker", "https://cdn.freesound.org/previews/272/272220_220835-hq.mp3", CC0,
     "vegetable_chopping", "a knife chopping vegetables on a cutting board",
     "cutting peppers chopping board knife", 30.8),
    (514103, "JenFarrow", "https://cdn.freesound.org/previews/514/514103_3622314-hq.mp3", CC0,
     "wicker_basket", "a woven wicker basket handled, creaking and rustling",
     "Wicker Basket Sound", 62.4),
    (545539, "rsellick", "https://cdn.freesound.org/previews/545/545539_6233742-hq.mp3", CC0,
     "wicker_basket", "a woven basket lid opened and things placed in a wicker basket",
     "wicker basket sounds wood touch.wav", 21.1),
    (447319, "antoineopeng", "https://cdn.freesound.org/previews/447/447319_6400805-hq.mp3", CC0,
     "dragonfly", "a dragonfly's wings buzzing as it hovers",
     "Dragonfly.wav", 24.5),
    (692892, "klankbeeld", "https://cdn.freesound.org/previews/692/692892_1648170-hq.mp3", BY4,
     "countryside_ambience", "summer countryside ambience with birds singing over fields and forest",
     "summer field forest NL 11.34AM 230623_0610", 151.5),
    (532082, "SiriusParsec", "https://cdn.freesound.org/previews/532/532082_11066904-hq.mp3", CC0,
     "bicycle", "a person riding a bicycle past",
     "Bicycle1.wav", 14.2),
]


def main():
    (DEMO / "mp3").mkdir(parents=True, exist_ok=True)
    with BASE.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = []
        for row in reader:
            # Base paths are relative to fsd50k/; demo paths are relative to demo/.
            row["file"] = (Path("../fsd50k") / row["file"]).as_posix()
            rows.append(row)

    for sid, user, url, lic, category, desc, title, seconds in SOUNDS:
        path = DEMO / "mp3" / f"{sid}.mp3"
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
            time.sleep(0.5)
        row = dict.fromkeys(fields, "")
        row.update(sfx_id=f"demo_{sid}", file=f"mp3/{sid}.mp3",
                   description=f"{desc}. Recording title: {title.rsplit('.', 1)[0] if title.endswith(('.wav', '.flac')) else title}",
                   category=category, source=f"https://freesound.org/s/{sid}/", uploader=user, license=lic,
                   source_title=title, category_group="Demo", match_basis="Demo addition (full-length recording)",
                   source_id=str(sid), duration_seconds=str(seconds))
        rows.append(row)

    with (DEMO / "library.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows ({len(SOUNDS)} demo additions) to {DEMO / 'library.csv'}")


if __name__ == "__main__":
    main()
