# Chest X-ray Screening Classifier

Sorts frontal chest X-rays into normal or abnormal with frozen MobileNetV2 features, and reports it carefully: patients never appear in both train and test, results come with a confidence interval, are split by finding, and a shortcut probe checks for cheating.

![demo](demo.gif)

## Result

AUC 0.901 (95% CI 0.864 to 0.933) on 284 unseen X-rays · recall 0.778, precision 0.86, specificity 0.841

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/chest-xray-screening
cd chest-xray-screening
pip install -r requirements.txt
python fetch_data.py
python main.py train
python main.py demo
```

## Files

| File | Purpose |
|---|---|
| `net.py` | frozen backbone, head, occlusion map |
| `main.py` | training and evaluation |
| `split.csv` | patient-grouped split |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

1,125 X-rays collected by [Ozturk et al. 2020](https://github.com/muhammedtalo/COVID-19). Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- **Student project. Not a medical device and not for diagnosis.**
- COVID images come from other hospitals than the normal ones, so their higher recall (0.938 against 0.738 for pneumonia) may partly be source differences.
- Image corners alone, with almost no lung, reach AUC 0.687 for pneumonia, so some of the score is a shortcut.

<!-- reflection -->

## What I learned

Image corners with almost no lung could still partly predict the label, so some of the score comes from how the images were taken. It made me more careful about trusting a high AUC in medical data.
<!-- /reflection -->

## Built with

Python · PyTorch · timm · OpenCV. CSE381 Computer Vision, MSA University.
