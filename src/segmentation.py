"""Tank shadow segmentation: the T. Wang et al. (2019) method, Heyer's method and the YOLO26n-seg model."""
import cv2
import numpy as np
from skimage import color, filters, segmentation, morphology, measure


def proc_tank_wang2019(tank_crop):
    """
    Shadow segmentation with the T. Wang et al. (2019) method.

    Ratio image (H+1)/(V+1), Otsu thresholding, removal of blobs with area below the mean,
    3x3 closing and labelling.
    Returns a blob map (0 = background, 1..N = blob numbers) and a dict of intermediate images.
    """
    # float32, because in uint8 the sum V + 1 overflows to 0 for V = 255
    hsv = cv2.cvtColor(np.ascontiguousarray(tank_crop), cv2.COLOR_RGB2HSV).astype(np.float32)
    H, V = hsv[:, :, 0], hsv[:, :, 2]
    ratio_hsv = (H + 1) / (V + 1)  # shadows have low V, hence a high ratio

    # Otsu thresholding in OpenCV requires an 8-bit image
    ratio_8bit = cv2.normalize(ratio_hsv, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, thresh = cv2.threshold(ratio_8bit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    _, components, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]  # row 0 is the background

    kept = np.zeros_like(thresh)
    if len(areas):
        keep = 1 + np.flatnonzero(areas >= areas.mean())  # index in areas -> blob number
        kept[np.isin(components, keep)] = 255

    closed = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # relabel, because closing can merge nearby blobs
    label_image = measure.label(closed > 0)

    debug = {"H channel": H, "V channel": V,
             "ratio image\n$(H+1)/(V+1)$": ratio_hsv,
             "after Otsu thresholding": thresh > 0,
             "after removing components\nwith area below the mean": kept > 0,
             "after $3\\times3$ closing": closed > 0,
             "after labelling": label_image}
    return label_image, debug


# allowed change in blob coverage before and after morphology; a larger change means a blob
# created by the Hessian filter
MAX_COVERAGE_DIFF = 0.06

# threshold weights from Heyer's notebook: threshold = 0.6 * t_min + 0.4 * t_mean
T_MIN_WEIGHT = 0.6
T_MEAN_WEIGHT = 0.4


def proc_tank_heyer(tank_crop):
    """
    Shadow segmentation with the method from Heyer's notebook (Kaggle).

    Ratio image -(L+b)/(V+1), thresholding weighted between the minimum and mean thresholds,
    Hessian filter, removal of blobs touching the crop border, closing, area closing and labelling.
    Returns a blob map (0 = background, 1..N = blob numbers) and a dict of intermediate images.
    """
    V = color.rgb2hsv(tank_crop)[:, :, 2]
    lab = color.rgb2lab(tank_crop)
    L, b = lab[:, :, 0], lab[:, :, 2]
    ratio_hsv_lab = -(L + b) / (V + 1)

    t_min  = filters.threshold_minimum(ratio_hsv_lab)
    t_mean = filters.threshold_mean(ratio_hsv_lab)
    tank_thresh = ratio_hsv_lab > (T_MIN_WEIGHT * t_min + T_MEAN_WEIGHT * t_mean)

    label_1 = filters.hessian(tank_thresh)
    label_2 = segmentation.clear_border(label_1)
    label_3 = morphology.closing(label_2)
    label_4 = morphology.area_closing(label_3)
    label_image = measure.label(label_4)
    before = label_image.copy()  # copy for display, the loop below modifies label_image

    # the Hessian filter creates blobs in empty areas; they are recognised by the share of white
    # pixels in the bounding rectangle changing by MAX_COVERAGE_DIFF or more after morphology
    for region in measure.regionprops(label_image):
        y0, x0, y1, x1 = region.bbox
        if abs(tank_thresh[y0:y1, x0:x1].mean() - region.image.mean()) >= MAX_COVERAGE_DIFF:
            label_image[label_image == region.label] = 0

    debug = {"V channel": V, "L channel": L, "b channel": b,
             "ratio image\n$-(L+b)/(V+1)$": ratio_hsv_lab,
             "threshold $t_{\\min}$": ratio_hsv_lab > t_min,
             "threshold $t_{\\mathrm{mean}}$": ratio_hsv_lab > t_mean,
             "after thresholding\n$0.6\\,t_{\\min}+0.4\\,t_{\\mathrm{mean}}$": tank_thresh,
             "after Hessian filter": label_1,
             "after removing blobs\nat the crop border": label_2,
             "after closing": label_3,
             "after area closing": label_4,
             "after labelling": before,
             "after removing\nHessian filter artefacts": label_image}

    return label_image, debug


YOLO_IMGSZ = 320  # input size as in training
YOLO_CONF = 0.516  # maximum F1 on the validation set
INNER, OUTER = 0, 1  # class ids as in dataset.yaml


def proc_tank_yolo(tank_crop, bbox_relative, model, conf=YOLO_CONF):
    """
    Shadow segmentation with the YOLO26n-seg model.

    The model also marks shadows of neighbouring tanks, so for each class the mask whose box
    overlaps the tank box the most is selected.
    Returns the inner and outer shadow masks in crop coordinates (empty if missing)
    and the prediction result.
    """
    bgr = np.ascontiguousarray(tank_crop[..., ::-1])  # Ultralytics treats numpy arrays as BGR
    res = model.predict(bgr, imgsz=YOLO_IMGSZ, conf=conf, retina_masks=True, verbose=False)[0]

    empty = np.zeros(tank_crop.shape[:2], dtype=bool)
    if res.masks is None:
        return empty, empty, res

    masks   = res.masks.data.cpu().numpy() > 0.5
    classes = res.boxes.cls.cpu().numpy().astype(int)
    x1, y1, x2, y2 = res.boxes.xyxy.cpu().numpy().T

    # overlap of each mask box with the tank box
    ty1, tx1, ty2, tx2 = bbox_relative
    overlap = (np.clip(np.minimum(x2, tx2) - np.maximum(x1, tx1), 0, None) *
               np.clip(np.minimum(y2, ty2) - np.maximum(y1, ty1), 0, None))

    def pick(cls):
        idx = np.flatnonzero((classes == cls) & (overlap > 0))
        return masks[idx[overlap[idx].argmax()]] if len(idx) else empty

    return pick(INNER), pick(OUTER), res
