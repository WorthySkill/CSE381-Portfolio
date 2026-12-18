"""Download CIFAR-10 (60,000 small photos) and Flower-17 (1,360 photos) from public GitHub mirrors. Needs git."""
import subprocess
from pathlib import Path

REPOS = {"cifar": "https://github.com/YoongiKim/CIFAR-10-images", "flowers": "https://github.com/Softdude47/Flower-17-dataset"}

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for name, url in REPOS.items():
        if not (Path("data") / name).exists():
            subprocess.run(["git", "clone", "--depth", "1", url, f"data/{name}"], check=True)
