"""Tank detection with the YOLO26n model on a full-resolution image."""
import math

import numpy as np
from PIL import Image


SCORE_THRESHOLD = 0.768  # confidence threshold: maximum F1 on the validation set
MAX_BOXES = 300  # maximum number of detections per image (Ultralytics default)
STRIDE = 32  # the network input size must be a multiple of this value
PAD_VALUE = 114  # grey padding colour, same as the Ultralytics default (LetterBox)


def detect(det_model, img_path, imgsz=None, conf=SCORE_THRESHOLD, max_det=MAX_BOXES):
    """
    Detect tanks in a single image.

    When imgsz is None, the image is fed to the network at full resolution, padded with grey
    pixels on the right and bottom to a multiple of STRIDE; otherwise Ultralytics resizes it
    to imgsz.
    Returns the RGB image, boxes [ymin, xmin, ymax, xmax] and their confidence scores.
    """
    image = np.array(Image.open(img_path).convert('RGB'))
    h, w = image.shape[:2]
    net_input = image
    if imgsz is None:
        # without padding Ultralytics would resize the image itself, e.g. from 822 to 832 px
        H = math.ceil(h / STRIDE) * STRIDE
        W = math.ceil(w / STRIDE) * STRIDE
        if (H, W) != (h, w):
            print(f"original: {w}x{h}, network input: {W}x{H}, "
                  f"padding: {W - w} px right, {H - h} px bottom")
        net_input = np.full((H, W, 3), PAD_VALUE, dtype=np.uint8)
        net_input[:h, :w] = image
        imgsz = max(H, W)

    res = det_model.predict(np.ascontiguousarray(net_input[..., ::-1]),
                        imgsz=imgsz, conf=conf,
                        max_det=max_det, verbose=False)[0]
    xyxy = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()

    # the network sees the padded image, so a box near the edge can extend past the original
    # scene; clip box coordinates: x1, x2 to 0..w and y1, y2 to 0..h
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)

    boxes = [[int(y1), int(x1), int(y2), int(x2)]
             for x1, y1, x2, y2 in xyxy]
    return image, boxes, scores
