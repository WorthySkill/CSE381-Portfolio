# Bubble-Sheet Exam Grader

Grades multiple-choice sheets from phone photos. Prints its own A4 template with corner markers, rectifies the photo, measures ink in every bubble, scores against a key and reports item analysis. Double or unclear marks are sent to a person instead of being guessed.

![demo](demo.gif)

## Result

98.79% of 1161 answers read right on 30 simulated photos, 0 wrong without a flag · double marks flagged 39/39

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/bubble-sheet-grader
cd bubble-sheet-grader
pip install -r requirements.txt
python main.py template
python main.py eval
python main.py grade photos/ --key key.txt
```

## Files

| File | Purpose |
|---|---|
| `sheet.py` | layout shared by template and grader |
| `grader.py` | rectify, read, flag, item analysis |
| `simulate.py` | fills and photographs virtual sheets |
| `main.py` | command line, CSV reports |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Sheets are filled and photographed virtually, with tilt, uneven light, a hard shadow, blur and noise. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Real pens, erasures and creased paper still need a test with printed sheets.
- 14 clean answers were also flagged, which costs a teacher a glance, not a student a mark.

<!-- reflection -->

## What I learned

It is better for the grader to say it is not sure than to give a wrong mark quietly. Flagging a few clean answers costs the teacher a quick look, but a silent mistake costs the student.
<!-- /reflection -->

## Built with

Python · OpenCV (ArUco) · NumPy. CSE381 Computer Vision, MSA University.
