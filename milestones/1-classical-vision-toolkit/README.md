# Classical Vision Toolkit

Three classic computer-vision tools in one repo, checked against OpenCV or ground truth: filters, pyramids and a Harris corner detector written from scratch in NumPy, SIFT matching with a ratio-test ablation, and an explainable lane detector. (CSE381 labs 1 to 4.)

![demo](demo.gif)

## Result

Ratio test at 0.75 lifts match precision from 30% to 86% · from-scratch Harris repeats 88.3% of corners after a 20° rotation, OpenCV 88.7%

| Ratio | Matches kept | Precision | Recall |
|---|---|---|---|
| 0.5 | 63 | 0.984 | 0.076 |
| 0.6 | 183 | 0.973 | 0.219 |
| 0.7 | 352 | 0.909 | 0.395 |
| 0.75 | 482 | 0.857 | 0.509 |
| 0.8 | 628 | 0.782 | 0.605 |
| 0.9 | 1128 | 0.582 | 0.809 |
| 1.0 | 2674 | 0.303 | 1.0 |

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/classical-vision-toolkit
cd classical-vision-toolkit
pip install -r requirements.txt
python main.py eval
python main.py lane samples/lane.mp4
```

## Files

| File | Purpose |
|---|---|
| `filtering.py` | convolution, Gaussian, pyramid |
| `harris.py` | corner response and non-maximum suppression |
| `matching.py` | SIFT and the ratio-test ablation |
| `lane.py` | Canny and Hough lane detector |
| `main.py` | evaluation and demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Images from OpenCV's samples (including the Oxford graffiti pair with its known homography) and one [Udacity CarND](https://github.com/udacity/CarND-LaneLines-P1) clip. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- The lane detector is tuned for clear highway markings.
- From-scratch filters are for learning: OpenCV is much faster.

<!-- reflection -->

## What I learned

The ratio test is a trade: at 0.75 most matches left are right, but about half of the good ones are thrown away too. Writing Harris myself also showed me it is mostly just smoothing and gradients done in the right order.
<!-- /reflection -->

## Built with

Python · NumPy · OpenCV. CSE381 Computer Vision, MSA University.
