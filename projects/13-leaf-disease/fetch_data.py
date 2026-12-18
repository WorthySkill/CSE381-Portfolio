"""Download the 3,000 PlantVillage tomato photos listed in split.csv (about 50 MB)."""
import csv
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/"


def get(r):
    out = Path("data") / r["split"] / r["label"] / Path(r["path"]).name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(urllib.request.urlopen(BASE + urllib.parse.quote(r["path"]), timeout=60).read())


if __name__ == "__main__":
    rows = list(csv.DictReader(open("split.csv", encoding="utf-8")))
    with ThreadPoolExecutor(16) as ex:
        for i, _ in enumerate(ex.map(get, rows), 1):
            if i % 250 == 0:
                print(f"{i}/{len(rows)}")
