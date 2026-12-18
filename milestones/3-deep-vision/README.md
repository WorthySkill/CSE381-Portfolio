# Deep Vision: CNN and Transfer Learning

Three steps into deep learning: an MLP, then a CNN from scratch on CIFAR-10, then transfer learning with MobileNetV2 on 17 flower species. Includes a web demo that also shows where the model looked. (CSE381 labs 10 and 11.)

![demo](demo.gif)

## Result

CIFAR-10: CNN 83.0% against 54.9% for the MLP, with 6 times fewer parameters · Flowers: 96.5% by training only 21,777 weights

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/deep-vision
cd deep-vision
pip install -r requirements.txt
python app.py
python fetch_data.py
python main.py flowers
python main.py cifar
```

## Files

| File | Purpose |
|---|---|
| `cifar.py` | MLP, CNN and the training loop |
| `net.py` | frozen MobileNetV2, head, occlusion map |
| `main.py` | training, evaluation, demo |
| `app.py` | web demo for Hugging Face Spaces |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

[CIFAR-10](https://github.com/YoongiKim/CIFAR-10-images) and [Flower-17](https://github.com/Softdude47/Flower-17-dataset) (Nilsback and Zisserman). Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- The flower model knows 17 species and will name one of them for any photo.
- Both networks were trained for only 8 epochs on a CPU.

<!-- reflection -->

## What I learned

The CNN beat a bigger MLP because it reuses the same small filters everywhere, so more parameters is not automatically better. Transfer learning surprised me: training only about 22,000 weights was enough for 17 flower species.
<!-- /reflection -->

## Built with

Python · PyTorch · timm · OpenCV · Gradio. CSE381 Computer Vision, MSA University.
