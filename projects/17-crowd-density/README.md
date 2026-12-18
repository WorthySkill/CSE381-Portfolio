# Crowd Density Estimator

Estimates how many people are in an elevated view and where they are packed. A small density head on frozen MobileNetV2 features produces a heat map whose sum is the count, with safe, caution and overcrowded zones, and an alarm on how fast the count grows.

![demo](demo.gif)

## Result

Mean error 9.7 people per image on 548 test images (mean 25.5 people) · edge-density baseline 16.08 · always guessing the mean 16.31

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/crowd-density-estimator
cd crowd-density-estimator
pip install -r requirements.txt
python main.py image my_photo.jpg
python main.py video my_clip.mp4
python fetch_data.py
python main.py train
```

## Files

| File | Purpose |
|---|---|
| `density.py` | targets, features, density head, baseline |
| `net.py` | frozen backbone |
| `main.py` | zones, rate alarm, evaluation |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

[VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset) street scenes from above: one tile from each of 900 images to train, 548 to test. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Trained on streets, not on dense pilgrim crowds. A Hajj scene is far outside this data.
- **It misses most crowded zones** (recall 0.192, precision 0.441): dense groups are undercounted, which is the dangerous direction. Counts for a whole image are more useful than the zone labels.
- Zone limits are people per zone, not per square metre, and are placeholders. Do not use for real safety decisions.
- The growth alarm has not been tested on a filling crowd.

<!-- reflection -->

## What I learned

The total count was reasonable, but the model missed most of the crowded zones, which are the ones that matter. An average error can look good while the dangerous cases are still wrong.
<!-- /reflection -->

## Built with

Python · PyTorch · timm · OpenCV. CSE381 Computer Vision, MSA University.
