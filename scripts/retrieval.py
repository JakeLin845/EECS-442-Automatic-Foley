"""Frame sampling and clip-ID ranking shared by the retrieval benchmarks."""

import cv2
import numpy as np
from PIL import Image


def frames_in(video, start, end, count):
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        for timestamp in np.linspace(start, end, count + 2)[1:-1]:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
            if ok:
                frames.append((timestamp, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
    finally:
        cap.release()
    return frames


def ranked_effects(ids, scores, limit):
    order = sorted(range(len(ids)), key=lambda index: (-float(scores[index]), ids[index]))[:limit]
    return [{"sfx_id": ids[index], "score": float(scores[index])} for index in order]
