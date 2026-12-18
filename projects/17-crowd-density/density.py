"""Density regression on frozen MobileNetV2 features, plus an edge-density baseline."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

import net

W, H, S = 960, 544, 8           # one tile: network input and output stride
GW, GH = W // S, H // S
TILES = 2                        # the photo is read as 2 x 2 tiles, so distant people keep enough pixels
PEOPLE = {1, 2}                  # VisDrone: pedestrian, people


def items(split):
    root = Path("data") / f"VisDrone2019-DET-{split}"
    if not root.exists():
        raise SystemExit("Run python fetch_data.py first")
    return sorted((root / "images").glob("*.jpg"))


def target(path, shape):
    """Each person adds exactly 1 to the map, spread by a small Gaussian."""
    h, w = shape[:2]
    gh, gw = GH * TILES, GW * TILES
    m = np.zeros((gh, gw), np.float32)
    for line in (path.parent.parent / "annotations" / (path.stem + ".txt")).read_text().splitlines():
        x, y, bw, bh, score, c = map(int, line.strip().strip(",").split(",")[:6])
        if score and c in PEOPLE:
            m[min(gh - 1, int((y + bh / 2) / h * gh)), min(gw - 1, int((x + bw / 2) / w * gw))] += 1
    n = m.sum()
    m = cv2.GaussianBlur(m, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
    return m * (n / m.sum()) if n else m


def prepare(bgr):
    return cv2.cvtColor(cv2.resize(bgr, (W * TILES, H * TILES), interpolation=cv2.INTER_AREA if bgr.shape[1] > W * TILES else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def tile(a, j, i, h, w):
    return a[j * h:(j + 1) * h, i * w:(i + 1) * w]


def edge_map(rgb):
    """Crude classical proxy: edge pixels per cell."""
    e = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 60, 160)
    return cv2.resize((e > 0).astype(np.float32), (GW, GH), interpolation=cv2.INTER_AREA)


class Features(nn.Module):
    """Stride 4, 8 and 16 features of MobileNetV2, aligned at stride 8."""
    def __init__(self):
        super().__init__()
        m = net.backbone()
        self.stem, self.blocks = nn.Sequential(m.conv_stem, m.bn1), m.blocks[:5]

    @torch.inference_mode()
    def forward(self, rgb):
        x = torch.from_numpy(((rgb.astype(np.float32) / 255 - net.MEAN) / net.STD).transpose(2, 0, 1))[None].to(net.DEVICE)
        x = self.stem(x)
        out = []
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i in (1, 2, 4):
                out.append(x)
        a, b, c = out
        c = nn.functional.interpolate(c, size=(GH, GW), mode="bilinear", align_corners=False)
        return torch.cat([nn.functional.avg_pool2d(a, 2), nn.functional.max_pool2d(a, 2), b, c], 1)[0].half()


class DensityHead(nn.Module):
    def __init__(self, n=24 * 2 + 32 + 96):
        super().__init__()
        self.net = nn.Sequential(nn.BatchNorm2d(n), nn.Conv2d(n, 48, 1), nn.ReLU(), nn.Conv2d(48, 48, 3, padding=1, groups=48), nn.Conv2d(48, 48, 1), nn.ReLU(),
                                 nn.Conv2d(48, 48, 3, padding=2, dilation=2, groups=48), nn.Conv2d(48, 32, 1), nn.ReLU(), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        return nn.functional.softplus(self.net(x) - 3)[:, 0]


def load_head(path="density.pt"):
    h = DensityHead()
    h.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return h.eval()


class Estimator:
    def __init__(self):
        self.f, self.h = Features(), load_head()

    def __call__(self, bgr):
        rgb = prepare(bgr)
        with torch.inference_mode():
            return np.vstack([np.hstack([self.h(self.f(tile(rgb, j, i, H, W)).float()[None].cpu())[0].numpy() for i in range(TILES)]) for j in range(TILES)])


def train(n_train=900, epochs=14, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f = Features()
    files = items("test-dev")
    files = [files[i] for i in rng.permutation(len(files))[:n_train]]
    X = np.lib.format.open_memmap("features.npy", "w+", np.float16, (len(files), 176, GH, GW))
    Y, E = np.zeros((len(files), GH, GW), np.float32), []
    for i, p in enumerate(files):
        im = cv2.imread(str(p))
        rgb = prepare(im)
        t = target(p, im.shape)
        E.append((edge_map(rgb).mean(), t.sum()))
        # One tile per photo, usually a busy one, so that crowds are not drowned by empty road.
        n = np.array([tile(t, a, b, GH, GW).sum() for a in range(TILES) for b in range(TILES)])
        k = int(rng.choice(len(n), p=(n + 2) / (n + 2).sum()))
        a, b = divmod(k, TILES)
        X[i], Y[i] = f(tile(rgb, a, b, H, W)).cpu().numpy(), tile(t, a, b, GH, GW)
        if i % 100 == 0:
            print(f"  features {i}/{len(files)}", flush=True)
    E = np.array(E)
    line = np.polyfit(E[:, 0], E[:, 1], 1)  # baseline: people = a * edge density + b
    h = DensityHead()
    opt = torch.optim.AdamW(h.parameters(), lr=3e-3, weight_decay=1e-3)
    n_step = len(files) // 8
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * n_step)
    for e in range(epochs):
        h.train()
        tot = 0
        for idx in np.array_split(rng.permutation(len(files))[: n_step * 8], n_step):
            x, y = torch.from_numpy(X[np.sort(idx)].astype(np.float32)), torch.from_numpy(Y[np.sort(idx)])
            if rng.random() < 0.5:
                x, y = x.flip(3), y.flip(2)
            p = h(x)
            # Poisson loss per cell suits counts; the second term keeps the totals honest.
            loss = (p - y * torch.log(p + 1e-4)).mean() * 50 + 0.02 * ((p.sum((1, 2)) - y.sum((1, 2))).abs() / (y.sum((1, 2)) + 10).sqrt()).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(h.parameters(), 5)
            opt.step(); sched.step()
            tot += loss.item()
        print(f"epoch {e + 1}/{epochs}  loss {tot / n_step:.3f}", flush=True)
    torch.save(h.state_dict(), "density.pt")
    Path("features.npy").unlink()
    return line
