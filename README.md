# Floating-Roof Tank Detection and Fill Level Estimation

This is a project of a pipeline that detects floating-roof tanks and estimates their fill level based on their shadows. The detection uses a YOLO26n model trained on a dedicated dataset. There are 3 shadow segmentation methods implemented, listed below:

- Wang 2019: T. Wang, Y. Li, S. Yu, Y. Liu, *Estimating the Volume of Oil Tanks Based on High-Resolution Remote Sensing Images*, Remote Sensing 11(7), 793, 2019. [doi:10.3390/rs11070793](https://doi.org/10.3390/rs11070793)
- Heyer: shadow extraction from K. Heyer, [Oil-Tank-Volume-Estimation](https://www.kaggle.com/code/towardsentropy/oil-tank-volume-estimation)
- YOLO26n-seg: trained on the same dataset, with labelled inner and outer tank shadows.

The fill level is computed from the areas of the two shadows: the inner shadow, cast by the tank wall onto the floating roof, and the outer shadow, cast by the tank onto the ground:

$$\text{fill level} = 1 - \frac{S_{inner}}{S_{outer}}$$

The lower the roof, the larger the inner shadow, so an empty tank has a fill level close to 0 and a full tank close to 1.

## Pipeline

Each detected tank is cropped, its inner and outer shadows are segmented, and the fill level is computed from their areas. The pipeline is shown below. Any of the three segmentation methods can be used.

![Pipeline](images/pipeline.png)

## Demo

**Colab:** click the badge below and run all cells. The first cell clones the repository and installs the missing packages.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bartoszjanko/oil-tanks-fill-level/blob/main/demo.ipynb)

**Locally** (requires Python 3.13):

```bash
git clone https://github.com/bartoszjanko/oil-tanks-fill-level.git
cd oil-tanks-fill-level
python3.13 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook demo.ipynb
```

## Main functions

- `show_detections`: detects tanks in an image and draws their boxes with confidence scores.
- `show_segmentation`: segments inner and outer shadows with YOLO26n-seg and draws the masks.
- `run_pipeline`: runs detection and fill level estimation on one image with the chosen method.
- `summarize`: summarizes pipeline results in a table, one row per method.
- `tank_table`: per-tank table with fill level, shadow areas and the reason a tank was skipped.
- `upscale`: upscales an image with OpenCV interpolation (nearest, bilinear, bicubic, Lanczos).

More details on each are in [demo.ipynb](demo.ipynb).

## Training data and GSD

Both models were trained on the [Oil Storage Tanks](https://www.kaggle.com/datasets/towardsentropy/oil-storage-tanks) dataset (K. Heyer): 100 Google Earth images of 4800×4800 px, split into 512×512 px tiles. Only the `Floating Head Tank` class was used. For the segmentation model, tank crops were cut with `make_crop` (`src/fill_level.py`) and the inner and outer shadows were annotated in CVAT.

The dataset does not state the pixel size (GSD), only the viewpoint altitude, so it was estimated: a distance between two points was measured in metres in Google Earth and in pixels in QGIS (`GSD = d / p`), on six images, and checked by georeferencing two of them in QGIS (Google and ESRI basemaps).

| Viewpoint altitude | Estimated GSD |
|---|---|
| 2000 m | 0.48 m |
| 3000 m | 0.72 m |

The models therefore work best on imagery of about 0.5–0.7 m/px. Lower-resolution imagery (larger GSD) can first be upscaled with the `upscale` function. The GSD ratio (e.g. 10 m / 0.48 m ≈ 21× for Sentinel-2) restores the resolution of the training data, but a smaller factor is often enough: see the Sentinel-2 examples in [demo.ipynb](demo.ipynb). Upscaling does not add detail that is missing in the original image.

## Project structure

```
├── demo.ipynb            usage example
├── requirements.txt
├── images/               sample images: Gdańsk (Google Earth and Sentinel-2, both 4 April 2025),
│                         Cushing (16_large.jpg from Oil Storage Tanks and Sentinel-2)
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

Sentinel-2 images contain modified Copernicus Sentinel data (2025, 2026).

## License

This project is licensed under the [GNU AGPL-3.0](LICENSE), the same license as [Ultralytics](https://github.com/ultralytics/ultralytics), which was used to train the models in `models/`.
