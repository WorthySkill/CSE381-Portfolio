# Build Your Own ISP

A small web app that shows how a camera turns sensor data into a photo. Step through raw mosaic, black level, demosaic, white balance, colour matrix and gamma with a slider, on a real RAW file or on your own upload.

![demo](demo.gif)

## Result

Edge-aware demosaic beats bilinear by 3.2 to 5.8 dB PSNR on three test images

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/build-your-own-isp
cd build-your-own-isp
pip install -r requirements.txt
python app.py
python main.py eval
python main.py raw my_photo.dng
```

## Files

| File | Purpose |
|---|---|
| `isp.py` | the pipeline, one function per stage |
| `app.py` | Gradio app |
| `main.py` | evaluation, RAW files, demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

A crop of a Nikon RAW file shot by NASA from the space station (iss042e297200), with the camera's own JPEG for comparison. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Colour differs from the camera's JPEG by a mean ΔE of 10.2: the maker's tone curve and noise reduction are not copied.
- An uploaded photo is turned into a simulated sensor mosaic, because a JPEG holds no RAW data.

<!-- reflection -->

## What I learned

The raw image looks dark and green, and it only starts to look like a photo after white balance and gamma. Small choices add up too, since following edges in the demosaic was clearly better than plain averaging.
<!-- /reflection -->

## Built with

Python · Gradio · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
