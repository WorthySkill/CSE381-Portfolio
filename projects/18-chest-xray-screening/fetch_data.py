"""Download 1,125 frontal chest X-rays collected by Ozturk et al. 2020 (normal, pneumonia, COVID-19).

Photos are shrunk to 320 px as they arrive, so the folder stays near 30 MB although the source is 800 MB.
"""
import csv
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BASE = "https://raw.githubusercontent.com/muhammedtalo/COVID-19/master/"


def get(r):
    out = Path("data") / r["file"]
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(BASE + urllib.parse.quote(r["path"]), timeout=120).read()
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(out), cv2.resize(im, (320, 320), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    rows = list(csv.DictReader(open("split.csv", encoding="utf-8")))
    with ThreadPoolExecutor(12) as ex:
        for i, _ in enumerate(ex.map(get, rows), 1):
            if i % 100 == 0:
                print(f"{i}/{len(rows)}", flush=True)
