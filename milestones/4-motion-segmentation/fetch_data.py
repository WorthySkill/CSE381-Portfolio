"""Download the Balloon dataset (74 photos with outlines, 37 MB) and OpenCV's vtest.avi (8 MB)."""
import io
import urllib.request
import zipfile
from pathlib import Path

ZIP = "https://github.com/matterport/Mask_RCNN/releases/download/v2.1/balloon_dataset.zip"
CLIP = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    if not Path("data/balloon").exists():
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ZIP, timeout=300).read())).extractall("data")
    if not Path("data/vtest.avi").exists():
        Path("data/vtest.avi").write_bytes(urllib.request.urlopen(CLIP, timeout=300).read())
    print("data/ ready")
