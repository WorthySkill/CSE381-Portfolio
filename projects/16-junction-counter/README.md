# Junction Vehicle Counter and Classifier

Counts vehicles that cross a line in fixed-camera video and labels each as car, bus, truck or motorcycle. MOG2 background subtraction, tracking, a line-crossing test, a MobileNetV2 classifier trained on elevated street views, and a rough speed estimate.

![demo](demo.gif)

## Result

5/5 vehicles counted in the sample clip, 4 of 5 typed right · classifier 83.9% on 1,055 test crops

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/junction-vehicle-counter
cd junction-vehicle-counter
pip install -r requirements.txt
python main.py count sample.avi
python main.py eval
python fetch_data.py
python main.py train
```

## Files

| File | Purpose |
|---|---|
| `counter.py` | detection, tracking, line crossing, speed |
| `classifier.py` | VisDrone crops and training |
| `net.py` | frozen backbone and head |
| `main.py` | command line, evaluation, demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Classifier: [VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset), vans counted as cars. Clip: [simple_vehicle_counting](https://github.com/andrewssobral/simple_vehicle_counting). Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Five cars is a tiny test. Film a real junction and count it by hand.
- Buses are weak (F1 0.374), often confused with trucks.
- Speeds assume a typical car is 4.3 m long. Measure four road points for real values.
- Cars that touch in the image are counted as one.

<!-- reflection -->

## What I learned

Counting worked on a short, simple clip, but telling a bus from a truck was much harder. Five cars is too small a test, so a real junction with vehicles overlapping is the next step.
<!-- /reflection -->

## Built with

Python · PyTorch · timm · OpenCV. CSE381 Computer Vision, MSA University.
