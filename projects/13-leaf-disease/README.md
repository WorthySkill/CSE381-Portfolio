# Tomato Leaf-Disease Classifier

Classifies tomato leaves into nine diseases or healthy. Compares a classical baseline (colour histogram, LBP texture, kNN) with transfer learning (frozen MobileNetV2 and a new head), then asks which one survives a phone-like photo.

![demo](demo.gif)

## Result

Lab photos: CNN 91.1%, kNN 90.8% · same photos with simulated outdoor light: CNN 75.3%, kNN 24.1%

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/leaf-disease-classifier
cd leaf-disease-classifier
pip install -r requirements.txt
python fetch_data.py
python main.py train
python main.py predict my_leaf.jpg
python app.py
```

## Files

| File | Purpose |
|---|---|
| `classical.py` | features and kNN in NumPy |
| `net.py` | frozen backbone, head, occlusion map |
| `main.py` | training and evaluation |
| `app.py` | web demo for Hugging Face Spaces |
| `split.csv` | the exact photos used |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

3,000 photos in 10 classes from [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), 2,250 for training and 750 for testing. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- On lab photos the CNN gains almost nothing, because the plain backgrounds make colour alone enough. Its value shows when the light changes.
- PlantVillage holds several photos of some leaves, so a random split may be slightly optimistic.
- The field test is simulated. Local leaves would be the real test.
- Not a substitute for an agronomist.

<!-- reflection -->

## What I learned

On clean lab photos the simple method and the CNN were almost equal, so I nearly concluded the CNN was not worth it. Changing the light showed the real difference, and that a good test score can hide a fragile model.
<!-- /reflection -->

## Built with

Python · PyTorch · timm · OpenCV · Gradio. CSE381 Computer Vision, MSA University.
