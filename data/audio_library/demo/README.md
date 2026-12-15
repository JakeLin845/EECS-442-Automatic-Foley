# Demo catalog

Use `library.csv` for demo renders and `../fsd50k/library.csv` for the benchmark.

The demo catalog contains the default recordings and longer Freesound previews for selected actions and ambience. Longer recordings reduce audible repetition when an event outlasts a clip. The demo additions are stored in `mp3/`, and all `file` paths resolve relative to this directory.

Rebuild from the repository root after changing the default catalog or the `SOUNDS` list in `scripts/build_demo_library.py`.

```
python scripts/build_demo_library.py
python scripts/foley_test.py data/video_library/pexels_basketball_10397728.mp4 --catalog data/audio_library/demo/library.csv
```

| ID | Recording | Uploader | Length | License |
| --- | --- | --- | --- | --- |
| `demo_453757` | [basketball ext dribble bounce hard surface](https://freesound.org/s/453757/) | kyles | 23.9 s | CC0 |
| `demo_451642` | [basketball bounce](https://freesound.org/s/451642/) | toddcircle | 17.2 s | CC0 |
| `demo_262507` | [Dribbling basketball](https://freesound.org/s/262507/) | OBXJohn | 44.8 s | CC0 |
| `demo_262506` | [Basketball dribbling and shooting](https://freesound.org/s/262506/) | OBXJohn | 44.2 s | CC0 |
| `demo_381410` | [Outdoor Basketball Shot](https://freesound.org/s/381410/) | fattirewhitey | 12.8 s | CC0 |
| `demo_518048` | [Basketball Net Swish Sound](https://freesound.org/s/518048/) | Hann90 | 6.0 s | CC0 |
| `demo_616906` | [005-NYC outdoor basketball court, ambience](https://freesound.org/s/616906/) | Trashcan_Studios | 43.9 s | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `demo_846064` | [Norwegian Forest Cat – Purring & Grooming in Quiet](https://freesound.org/s/846064/) | TSP-Talk | 104.0 s | CC0 |
| `demo_866343` | [cat purring loop](https://freesound.org/s/866343/) | busukbangak | 23.1 s | CC0 |
| `demo_760374` | [Chopping Lettuce on a Cutting Board](https://freesound.org/s/760374/) | Colonnades | 11.2 s | CC0 |
| `demo_272220` | [cutting peppers chopping board knife](https://freesound.org/s/272220/) | spanrucker | 30.8 s | CC0 |
| `demo_514103` | [Wicker Basket Sound](https://freesound.org/s/514103/) | JenFarrow | 62.4 s | CC0 |
| `demo_545539` | [wicker basket sounds wood touch](https://freesound.org/s/545539/) | rsellick | 21.1 s | CC0 |
| `demo_447319` | [Dragonfly](https://freesound.org/s/447319/) | antoineopeng | 24.5 s | CC0 |
| `demo_692892` | [summer field forest NL 11.34AM 230623_0610](https://freesound.org/s/692892/) | klankbeeld | 151.5 s | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `demo_532082` | [Bicycle1](https://freesound.org/s/532082/) | SiriusParsec | 14.2 s | CC0 |

The first seven recordings support the included basketball demo. The remaining recordings cover cycling, animals, food preparation, and countryside ambience.
