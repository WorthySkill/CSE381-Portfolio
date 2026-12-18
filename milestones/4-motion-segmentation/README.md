# Motion and Segmentation Toolkit

Optical flow, background subtraction and image segmentation, each with numbers. Pyramidal Lucas-Kanade is written from scratch and checked on known motion, and five segmentation methods compete against a do-nothing baseline. (CSE381 labs 12 and 13.)

![demo](demo.gif)

## Result

GrabCut reaches 0.91 mean IoU on 30 objects; Otsu (0.55) loses to a plain ellipse (0.785) · from-scratch Lucas-Kanade: 0.098 px median error, same as OpenCV

| Method | Mean IoU | Mean Dice | ms per object |
|---|---|---|---|
| ellipse baseline | 0.785 | 0.871 | 0.0 |
| Otsu | 0.55 | 0.688 | 0.7 |
| colour distance | 0.739 | 0.818 | 4.1 |
| k-means | 0.79 | 0.867 | 17.3 |
| watershed | 0.838 | 0.893 | 1.2 |
| GrabCut | 0.91 | 0.949 | 93.9 |

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/motion-segmentation-toolkit
cd motion-segmentation-toolkit
pip install -r requirements.txt
python fetch_data.py
python main.py eval
python main.py demo
```

## Files

| File | Purpose |
|---|---|
| `flow.py` | pyramidal Lucas-Kanade and forward-backward check |
| `segmentation.py` | six methods, IoU and Dice |
| `main.py` | evaluation and demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

[Balloon dataset](https://github.com/matterport/Mask_RCNN/releases/tag/v2.1) outlines (validation set) and OpenCV's `vtest.avi`. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Every method gets the same hint, a box 15% larger than the object. None of them finds objects alone.
- Balloons are round and colourful, which flatters colour methods and the ellipse.

<!-- reflection -->

## What I learned

Otsu looked fine by eye until I saw that a plain ellipse scored higher, so now I want a dumb baseline in every table. GrabCut was the most accurate but also by far the slowest.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
