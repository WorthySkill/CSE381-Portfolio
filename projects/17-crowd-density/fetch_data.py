"""Download VisDrone2019-DET val and test-dev (about 390 MB): street scenes seen from above, boxes labelled."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://github.com/ultralytics/yolov5/releases/download/v1.0/"

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for n in ("VisDrone2019-DET-val", "VisDrone2019-DET-test-dev"):
        z = Path("data") / (n + ".zip")
        if not (Path("data") / n).exists():
            print("downloading", n, flush=True)
            with urllib.request.urlopen(BASE + n + ".zip") as r, open(z, "wb") as f:
                shutil.copyfileobj(r, f)
            zipfile.ZipFile(z).extractall("data")
            z.unlink()
