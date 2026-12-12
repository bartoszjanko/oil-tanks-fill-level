"""Tank cropping, blob filters, shadow role assignment and fill level computation."""
import numpy as np
from skimage import measure

from src.segmentation import proc_tank_wang2019, proc_tank_heyer, proc_tank_yolo

FACTOR_X = 0.5  # crop margin to the sides as a fraction of the box width
FACTOR_Y = 0.6  # crop margin up and down as a fraction of the box height


def check_bb(bbox, shape):
    """
    Check whether the crop with the shadow margin fits in the image; returns True or False.

    The margin is computed the same way as in make_crop (FACTOR_X, FACTOR_Y). Heyer's notebook
    only rejected boxes lying within 2 px of the edge, so a tank e.g. 20 px from the edge
    passed the test while its crop and shadow were cut off.
    """
    h, w = shape[:2]
    y_min, x_min, y_max, x_max = bbox

    margin_x = int((x_max - x_min) * FACTOR_X)
    margin_y = int((y_max - y_min) * FACTOR_Y)

    return (x_min - margin_x >= 0 and
            x_max + margin_x <= w and
            y_min - margin_y >= 0 and
            y_max + margin_y <= h)


def make_crop(image, bbox, factor_x=FACTOR_X, factor_y=FACTOR_Y):
    """
    Crop a tank from the image together with the surroundings where its shadow lies.

    The detection box is extended by factor_x of its width to the sides and factor_y of its
    height up and down; the crop is clipped to the image bounds.
    Returns the crop and the tank box in crop coordinates [y_min, x_min, y_max, x_max].
    """
    y_min, x_min, y_max, x_max = bbox

    # how many pixels to add on each side
    margin_x = int((x_max - x_min) * factor_x)
    margin_y = int((y_max - y_min) * factor_y)

    # crop bounds, clipped to the image size
    cy_min = max(y_min - margin_y, 0)
    cy_max = min(y_max + margin_y, image.shape[0])
    cx_min = max(x_min - margin_x, 0)
    cx_max = min(x_max + margin_x, image.shape[1])

    # distance of the tank from the top and left edge of the crop; after clipping to the image
    # it can be smaller than the margin
    margin_y_true = y_min - cy_min
    margin_x_true = x_min - cx_min

    bbox_relative = [margin_y_true,
                     margin_x_true,
                     (y_max - y_min) + margin_y_true,
                     (x_max - x_min) + margin_x_true]

    crop = image[cy_min:cy_max, cx_min:cx_max]
    return crop, bbox_relative


def intersection(bb1, bb2):
    """Intersection area of two rectangles [y_min, x_min, y_max, x_max] in pixels."""
    y_min1, x_min1, y_max1, x_max1 = bb1
    y_min2, x_min2, y_max2, x_max2 = bb2

    x_left   = max(x_min1, x_min2)
    x_right  = min(x_max1, x_max2)
    y_top    = max(y_min1, y_min2)
    y_bottom = min(y_max1, y_max2)

    area = max(0, x_right - x_left + 1) * max(0, y_bottom - y_top + 1)
    return area


# blob filter thresholds as a fraction of the tank box area, so they work at any resolution;
# Heyer's notebook used fixed values: 300 and 25 px, tuned for the Kaggle images, where a typical
# tank box has an area of 4032 px (median of 3879 annotated tanks in labels.json)
MIN_INTERSECTION_FRAC = 0.074  # 300 / 4032
MIN_AREA_FRAC         = 0.0062  # 25 / 4032


class TankSkipped(Exception):
    """
    Tank skipped because its shadows could not be found; the message goes to tank["reason"].

    A separate class distinguishes an expected skip from an unexpected error, which is handled
    by a separate except Exception block in estimate_fill_levels.
    """


def assign_roles(label_image, bbox_relative):
    """
    Blob filters and shadow role assignment for the classical methods.

    A blob is kept when its bounding rectangle overlaps the tank box by more than
    MIN_INTERSECTION_FRAC of the box area and its area exceeds MIN_AREA_FRAC of the box area.
    Of the remaining blobs, the largest is the outer shadow and the second largest the inner one.
    Returns the inner and outer shadow masks.
    """
    tank_area = ((bbox_relative[2] - bbox_relative[0]) *
                 (bbox_relative[3] - bbox_relative[1]))
    regions_all = measure.regionprops(label_image)
    regions = [r for r in regions_all
               if intersection(bbox_relative, r.bbox) > MIN_INTERSECTION_FRAC * tank_area
               and r.area > MIN_AREA_FRAC * tank_area]

    if not regions:
        if not regions_all:
            raise TankSkipped('no blobs after segmentation')
        raise TankSkipped('all blobs rejected by the filters')

    regions.sort(key=lambda r: r.area, reverse=True)
    outer = label_image == regions[0].label
    inner = (label_image == regions[1].label) if len(regions) > 1 else np.zeros_like(outer)
    return inner, outer


def compute_fill(inner, outer):
    """
    Fill level 1 - S_inner / S_outer, shared by all methods.

    Without an outer shadow the tank is skipped, without an inner shadow the fill level is 1,
    and an inner shadow larger than the outer one gives 0.
    """
    if not outer.any():
        raise TankSkipped('no outer shadow')
    return float(max(0.0, 1 - inner.sum() / outer.sum()))


# the classical methods return blobs without roles, YOLO26n-seg returns masks with shadow classes
CLASSICAL = {
    "heyer":    proc_tank_heyer,
    "wang2019": proc_tank_wang2019,
}
METHODS = [*CLASSICAL, "yolo_seg"]
DEFAULT_METHOD = "heyer"


def estimate_fill_levels(image, boxes, scores, method=DEFAULT_METHOD, seg_model=None):
    """
    Estimate the fill level for each detection box.

    Box rejection, cropping and the fill formula are shared; the methods differ only in how
    the shadow masks are found. seg_model (YOLO26n-seg) is required for method="yolo_seg".
    Returns a list of tank dicts; skipped tanks have fill=None and the cause in "reason".
    """
    if method == "yolo_seg" and seg_model is None:
        raise ValueError('method="yolo_seg" requires seg_model')

    # build the list of all tanks
    tanks = []
    for i, b in enumerate(boxes):
        tank = {"tank_id": i, "method": method, "box": b,
                "score": float(scores[i]),
                "fill": None, "reason": None}
        tanks.append(tank)

        if not check_bb(b, image.shape):
            tank["reason"] = "crop with margin extends beyond the image"
            continue

        crop, rel = make_crop(image, b)
        cy_min, cx_min = b[0] - rel[0], b[1] - rel[1]  # top-left corner of the crop in image coordinates
        tank.update(crop=crop, bbox_relative=rel,
                    crop_box=[cy_min, cx_min, cy_min + crop.shape[0], cx_min + crop.shape[1]])

        try:
            if method == "yolo_seg":
                # shadow roles come from the mask classes, so no role assignment is needed
                inner, outer, res = proc_tank_yolo(crop, rel, seg_model)
                tank["debug"] = {"YOLO26n-seg masks": res.plot(boxes=False)[..., ::-1]}
            else:
                label_image, tank["debug"] = CLASSICAL[method](crop)
                inner, outer = assign_roles(label_image, rel)
            tank.update(inner=inner, outer=outer)
            tank['fill'] = compute_fill(inner, outer)
        except TankSkipped as e:
            tank["reason"] = str(e)
        except Exception as e:
            # a code error does not stop the loop; the tank is skipped with the cause in "reason"
            tank["reason"] = f"error: {type(e).__name__}: {e}"
            print(f'Error (tank {i}): {type(e).__name__}: {e}')
    return tanks
