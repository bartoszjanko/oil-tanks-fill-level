# Floating-Roof Tank Detection and Fill Level Estimation

This is a project of a pipeline that detects floating-roof tanks and estimates their fill level based on their shadows. The detection uses a YOLO26n model trained on a dedicated dataset. There are 3 shadow segmentation methods implemented, listed below:

- Wang 2019: T. Wang, Y. Li, S. Yu, Y. Liu, *Estimating the Volume of Oil Tanks Based on High-Resolution Remote Sensing Images*, Remote Sensing 11(7), 793, 2019. [doi:10.3390/rs11070793](https://doi.org/10.3390/rs11070793)
- Heyer: shadow extraction from K. Heyer, [Oil-Tank-Volume-Estimation](https://github.com/kheyer/Oil-Tank-Volume-Estimation)
- YOLO26n-seg: trained on the same dataset, with labelled inner and outer tank shadows.

## Getting started

**Colab:** click the badge below and run all cells. The first cell clones the repository and installs the missing packages.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bartoszjanko/oil-tanks-fill-level/blob/main/demo.ipynb)

**Locally** (requires Python 3.13):

```bash
git clone https://github.com/bartoszjanko/oil-tanks-fill-level.git
cd oil-tanks-fill-level
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook demo.ipynb
```

## Main functions

- `show_detections` (`src/viz.py`): detects tanks in an image and draws their boxes with confidence scores.
- `show_segmentation` (`src/viz.py`): segments inner and outer shadows with YOLO26n-seg and draws the masks.
- `run_pipeline` (`src/pipeline.py`): runs detection and fill level estimation on one image with the chosen method.
- `summarize` (`src/evaluation.py`): summarizes pipeline results in a table, one row per method.
- `tank_table` (`src/evaluation.py`): per-tank table with fill level, shadow areas and the reason a tank was skipped.
- `upscale` (`src/interpolation.py`): upscales an image with OpenCV interpolation (nearest, bilinear, bicubic, Lanczos).

More details on each are in [demo.ipynb](demo.ipynb).

## Training data and GSD

Both models were trained on the [Oil Storage Tanks](https://www.kaggle.com/datasets/towardsentropy/oil-storage-tanks) dataset (K. Heyer): 100 Google Earth images of 4800×4800 px, split into 512×512 px tiles. Only the `Floating Head Tank` class was used. For the segmentation model, tank crops were cut with `make_crop` (`src/fill_level.py`) and the inner and outer shadows were annotated in CVAT.

The dataset does not state the pixel size (GSD), only the viewpoint altitude, so it was estimated: a distance between two points was measured in metres in Google Earth and in pixels in QGIS (`GSD = d / p`), on six images, and checked by georeferencing two of them in QGIS (Google and ESRI basemaps).

| Viewpoint altitude | Estimated GSD |
|---|---|
| 2000 m | 0.48 m |
| 3000 m | 0.72 m |

The models therefore work best on imagery of about 0.5–0.7 m/px. Lower-resolution imagery (larger GSD) can first be upscaled with the `upscale` function. What matters is the tank size in pixels: the median tank box in the training data is about 63×63 px, so the factor should bring the tanks close to that size. On the Sentinel-2 image of Gdańsk (10 m) the tanks are about 7–8 px wide, so it is upscaled 7× (see [demo.ipynb](demo.ipynb)).

## Project structure

```
├── demo.ipynb            usage example
├── requirements.txt
├── images/               sample images of Gdańsk: Google Earth and Sentinel-2 (both 4 April 2025)
├── models/
│   ├── 26n/best.pt       YOLO26n tank detection weights
│   └── 26n-seg/best.pt   YOLO26n-seg shadow segmentation weights
└── src/
    ├── detection.py      tank detection
    ├── segmentation.py   shadow segmentation (Wang 2019, Heyer, YOLO26n-seg)
    ├── fill_level.py     tank crops, shadow roles and fill level
    ├── pipeline.py       full pipeline for one image
    ├── evaluation.py     result tables
    ├── interpolation.py  image upscaling
    └── viz.py            visualization
```

## License

This project is licensed under the [GNU AGPL-3.0](LICENSE), the same license as [Ultralytics](https://github.com/ultralytics/ultralytics), which was used to train the models in `models/`.
