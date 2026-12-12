"""Visualization of detections, segmentation and pipeline results."""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics.utils.plotting import Annotator

from src.detection import detect
from src.segmentation import proc_tank_yolo, YOLO_CONF


# colours from the viridis palette, consistent with the other panels drawn by imshow
PURPLE = (68, 1, 84)  # viridis(0): background
GREEN = (94, 201, 98)  # viridis(0.75): outer shadow
YELLOW = (253, 231, 37)  # viridis(1): inner shadow


def draw_boxes(image, boxes, labels, save_path=None):
    """
    Draw boxes [ymin, xmin, ymax, xmax] with labels on the image and display the result.

    If save_path is given, the image is saved to that file.
    """
    w = image.shape[1]
    # line width and font size proportional to the image width
    annotator = Annotator(image, line_width=max(1, w // 900), font_size=max(10, w // 105), pil=True)
    for (y0, x0, y1, x1), label in zip(boxes, labels):
        annotator.box_label([x0, y0, x1, y1], label, color=(255, 0, 0))
    annotated = annotator.result()

    if save_path is not None:
        Image.fromarray(annotated).save(save_path)
    plt.figure(figsize=(12, 12), dpi=150)
    plt.imshow(annotated)
    plt.axis("off")
    plt.show()


def show_tank(result, tank_id, save_path=None, title=True):
    """
    Display the tank crop, the intermediate images of the method and the selected shadows.

    If save_path is given, the figure is saved to that file.
    """
    tank = result["tanks"][tank_id]
    if "crop" not in tank:
        print(f"tank {tank_id}: {tank['reason']}")
        return

    panels = [("crop", tank["crop"]), *tank.get("debug", {}).items()]
    if "inner" in tank:
        roles = np.full((*tank["inner"].shape, 3), PURPLE, dtype=np.uint8)
        roles[tank["outer"]] = GREEN
        roles[tank["inner"]] = YELLOW
        n = int(tank["inner"].any()) + int(tank["outer"].any())
        panels.append((f"after role assignment (n={n})\ninner yellow, outer green", roles))

    cols = min(4, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.4 * rows),
                             squeeze=False, layout='constrained')
    for ax in axes.flat:  # including empty grid cells
        ax.axis('off')
    for ax, (name, img) in zip(axes.flat, panels):
        ax.imshow(img, interpolation='nearest')
        ax.set_title(name)
    if title:
        fill = 'N/A' if tank['fill'] is None else f"{tank['fill']:.2f}"
        reason = f" ({tank['reason']})" if tank['reason'] else ""
        fig.suptitle(f"tank {tank_id}, method: {tank['method']}, fill level {fill}{reason}")
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def show_detections(det_model, img_path, save_path=None, **detect_args):
    """
    Run detection on a single image and display the boxes with confidence scores.

    If save_path is given, the image is saved to that file. Returns the boxes and scores.
    """
    image, boxes, scores = detect(det_model, img_path, **detect_args)
    print(f"{img_path.name}: {len(boxes)} detections")
    draw_boxes(image, boxes, [f"{score:.2f}" for score in scores], save_path)
    return boxes, scores


def show_segmentation(seg_model, img_path, save_path=None, conf=YOLO_CONF):
    """
    Segment shadows with YOLO26n-seg on the whole image and display the masks with class and confidence.

    If save_path is given, the image is saved to that file. Returns the prediction result.
    """
    crop = np.array(Image.open(img_path).convert("RGB"))
    h, w = crop.shape[:2]
    _, _, res = proc_tank_yolo(crop, (0, 0, h, w), seg_model, conf)
    n = 0 if res.masks is None else len(res.masks)
    print(f"{img_path.name}: {n} masks")

    annotated = res.plot()[..., ::-1]  # plot() returns BGR
    if save_path is not None:
        Image.fromarray(annotated).save(save_path)
    plt.figure(figsize=(8, 8))
    plt.imshow(annotated)
    plt.axis("off")
    plt.show()
    return res


def show_scene(result, save_path=None):
    """
    Display the scene with the box, number and fill level of each tank.

    If save_path is given, the image is saved to that file.
    """
    boxes, labels = [], []
    for t in result["tanks"]:
        fill = "N/A" if t["fill"] is None else f'{t["fill"]:.2f}'
        boxes.append(t["box"])
        labels.append(f'{t["tank_id"]}: {fill}')
    draw_boxes(result["image"], boxes, labels, save_path)
