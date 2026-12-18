# AR Museum and Campus Guide

Point a camera at a printed marker and an information card appears, locked to the marker in 3D. ArUco detection, solvePnP pose, and a different card or 3D box for each marker, all set in one JSON file.

![demo](demo.gif)

## Result

Markers detected in 100% of views over 90 rendered frames · median rotation error 0.45° · mean reprojection error 0.096 px · 6/6 markers in a real photo

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/ar-exhibit-guide
cd ar-exhibit-guide
pip install -r requirements.txt
python main.py markers
python main.py calibrate boards/
python main.py live --source 0
```

## Files

| File | Purpose |
|---|---|
| `ar.py` | pose and overlay |
| `exhibits.json` | the text shown for each marker |
| `scenes.py` | renders a test walk with known pose |
| `main.py` | markers, calibration, live view |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

The walk is rendered. The real test photo is from OpenCV's ArUco test data. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Live mode needs your own calibration for a correct pose.
- Labels are drawn with OpenCV fonts, so Arabic text is not supported yet.

<!-- reflection -->

## What I learned

A flat square seen from a distance can fit two different poses, which makes the overlay flip. Comparing with the previous frame is a simple way to choose the right one.
<!-- /reflection -->

## Built with

Python · OpenCV (ArUco) · NumPy. CSE381 Computer Vision, MSA University.
