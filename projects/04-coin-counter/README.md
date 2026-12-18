# Egyptian Coin Counter

Counts Egyptian coins in one photo and adds up their value. A bank card lying beside the coins gives the scale and corrects the camera tilt, HoughCircles finds the coins, and diameter decides the denomination, with rim and centre colour as a tie-breaker.

![demo](demo.gif)

## Result

99.8% of coins classified right and 98.3% of totals exact on 60 rendered scenes · mean diameter error 0.39 mm · 24/24 coins found in a real photo

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/egyptian-coin-counter
cd egyptian-coin-counter
pip install -r requirements.txt
python main.py eval
python main.py count my_photo.jpg
```

## Files

| File | Purpose |
|---|---|
| `coins.py` | card, table plane, circles, denomination |
| `scenes.py` | renders test photos with known answers |
| `main.py` | command line and evaluation |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Scenes are rendered with the diameters in `coins.py`. The real photo is scikit-image's `coins()`, which shows non-Egyptian coins, so it tests detection only. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Not yet tested on photos of real Egyptian coins.
- Coin sizes changed between issues: measure yours and edit `COINS`.
- The colour check made no difference at these sizes, which are 2 mm apart.

<!-- reflection -->

## What I learned

Pixels mean nothing in millimetres until something of known size is in the photo, so the bank card does most of the work. The colour check I expected to help made no difference, because the sizes were already far enough apart.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
