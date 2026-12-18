# CSE381 Computer Vision Portfolio

Mahmoud Hegazy, MSA University. This repository holds all of my CSE381 work in one place: the four portfolio milestones and 18 projects from the capstone catalog. Every folder stands on its own, with its code, demo, results and limits.

![Panorama stitcher](projects/03-panorama-stitcher/demo.gif)

## Milestones

| | Folder | Measured result |
|---|---|---|
| 1 | [Classical Vision Toolkit](milestones/1-classical-vision-toolkit) | Ratio test at 0.75 lifts match precision from 30% to 86% · from-scratch Harris repeats 88.3% of corners after a 20° rotation, OpenCV 88.7% |
| 2 | [Camera and Image Pipeline](milestones/2-camera-image-pipeline) | RMS reprojection error 0.409 px, 0.311 px on photos left out of the calibration · panorama RANSAC inliers 2662/3058 · demosaic 33.44 dB against 27.66 dB for bilinear |
| 3 | [Deep Vision: CNN and Transfer Learning](milestones/3-deep-vision) | CIFAR-10: CNN 83.0% against 54.9% for the MLP, with 6 times fewer parameters · Flowers: 96.5% by training only 21,777 weights |
| 4 | [Motion and Segmentation Toolkit](milestones/4-motion-segmentation) | GrabCut reaches 0.91 mean IoU on 30 objects; Otsu (0.55) loses to a plain ellipse (0.785) · from-scratch Lucas-Kanade: 0.098 px median error, same as OpenCV |

## Projects

| | Folder | Measured result |
|---|---|---|
| 1 | [Document and ID Scanner](projects/01-document-scanner) | Page found in 100% of 60 rendered test photos, mean corner error 1.94 px (1200 px photos) · 6/6 real photos |
| 2 | [Explainable Lane Detector](projects/02-lane-detector) | Both lanes detected in 100% of 521 frames, day and simulated night · smoothing cuts jitter from 2.55 to 0.57 px per frame |
| 3 | [N-Image Panorama Stitcher](projects/03-panorama-stitcher) | RANSAC inliers 2673/3070 (87.1%) · 6 shuffled photos put in the right order · final panorama 3037x639 px |
| 4 | [Egyptian Coin Counter](projects/04-coin-counter) | 99.8% of coins classified right and 98.3% of totals exact on 60 rendered scenes · mean diameter error 0.39 mm · 24/24 coins found in a real photo |
| 5 | [Bubble-Sheet Exam Grader](projects/05-bubble-sheet-grader) | 98.79% of 1161 answers read right on 30 simulated photos, 0 wrong without a flag · double marks flagged 39/39 |
| 6 | [Court Lines to Tactical Top View](projects/06-court-top-view) | 93.3% of 30 rendered views registered · 2.85 px mean reprojection error · players placed within 7 cm on average |
| 7 | [Smart Parking Occupancy Counter](projects/07-smart-parking) | 91.4% accuracy on 3132 bay readings from three unseen days · edge density alone: 94.7% · always guessing occupied: 75.1% |
| 8 | [Photogrammetric Fruit Sizer](projects/08-fruit-sizer) | Mean size error 1.2 mm over 135 fruits, against 11.65 mm if the fruit is treated as flat · calibration RMS 0.041 px |
| 9 | [Pilgrim ID and Luggage-Tag Rectifier](projects/09-tag-rectifier) | OCR character accuracy: 31.1% on the raw photo, 45.6% after rectification, 45.7% with CLAHE, 96.9% with relighting |
| 10 | [HDR Fusion for Harsh Light](projects/10-hdr-fusion) | Usable pixels 81.3% in the best single photo, 98.5% after merging · 18.4 stops of range · ghost error cut from 2.414 to 0.548 |
| 11 | [Build Your Own ISP](projects/11-build-your-own-isp) | Edge-aware demosaic beats bilinear by 3.2 to 5.8 dB PSNR on three test images |
| 12 | [AR Museum and Campus Guide](projects/12-ar-exhibit-guide) | Markers detected in 100% of views over 90 rendered frames · median rotation error 0.45° · mean reprojection error 0.096 px · 6/6 markers in a real photo |
| 13 | [Tomato Leaf-Disease Classifier](projects/13-leaf-disease) | Lab photos: CNN 91.1%, kNN 90.8% · same photos with simulated outdoor light: CNN 75.3%, kNN 24.1% |
| 14 | [Arabic Handwritten Letter and Word Reader](projects/14-arabic-ocr) | Letters: CNN 93.8% against 90.0% for HOG + kNN on 3,360 test letters · words: 79.2% raw, 96.5% with a dictionary |
| 15 | [Deepfake Frame Detector (pipeline)](projects/15-deepfake-detector) | **No detection result yet.** The pipeline runs end to end on the 22 public sample crops from 5 source videos, far too few to measure anything (it scores 40.9% there, no better than chance) |
| 16 | [Junction Vehicle Counter and Classifier](projects/16-junction-counter) | 5/5 vehicles counted in the sample clip, 4 of 5 typed right · classifier 83.9% on 1,055 test crops |
| 17 | [Crowd Density Estimator](projects/17-crowd-density) | Mean error 9.7 people per image on 548 test images (mean 25.5 people) · edge-density baseline 16.08 · always guessing the mean 16.31 |
| 18 | [Chest X-ray Screening Classifier](projects/18-chest-xray-screening) | AUC 0.901 (95% CI 0.864 to 0.933) on 284 unseen X-rays · recall 0.778, precision 0.86, specificity 0.841 |

## How to run

Needs Python 3.12 or newer. Each folder has its own README with the exact commands. For example:

```bash
git clone https://github.com/WorthySkill/CSE381-Portfolio
cd CSE381-Portfolio/milestones/1-classical-vision-toolkit
pip install -r requirements.txt
python main.py eval
```

The numbers above come from each folder's `results.json`, which its own code writes. Several projects were measured on rendered or simulated images. Each README says where that is the case.

The projects are also published one by one on [my profile](https://github.com/WorthySkill?tab=repositories).

## License

MIT. Datasets belong to their authors.
