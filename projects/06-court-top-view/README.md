# Court Lines to Tactical Top View

Finds the lines of a basketball court in one photo from the stands, matches them to the FIBA template without any clicks, and warps the view into a top-down tactical board. Marked players land on the board in metres.

![demo](demo.gif)

## Result

93.3% of 30 rendered views registered · 2.85 px mean reprojection error · players placed within 7 cm on average

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/court-top-view
cd court-top-view
pip install -r requirements.txt
python main.py eval
python main.py view my_photo.jpg --points 640,400 700,380
```

## Files

| File | Purpose |
|---|---|
| `court.py` | template, line detection, registration |
| `scenes.py` | renders test views with known camera pose |
| `main.py` | command line and tactical board |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Rendered views with players hiding parts of the lines. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Not yet tested on a real court photo.
- Expects white lines on a darker floor, with both touchlines and two cross lines in view.
- A court with lines for several sports needs a colour filter first.

<!-- reflection -->

## What I learned

My first score only checked that the template landed on white paint, so the whole court collapsed onto one line and still scored well. Also counting how much of the paint was explained fixed it.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
