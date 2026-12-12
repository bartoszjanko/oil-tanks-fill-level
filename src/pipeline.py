"""Full pipeline: detection and fill level estimation for a single image."""
from src.detection import detect
from src.fill_level import estimate_fill_levels, DEFAULT_METHOD


def run_pipeline(det_model, img_path, method=DEFAULT_METHOD, seg_model=None, **detect_args):
    """
    Detection and fill level estimation for a single image.

    img_path is a Path; detect_args (imgsz, conf, max_det) are passed to detect.
    Returns a dict with the keys path, image and tanks (a list of tank dicts).
    """
    image, boxes, scores = detect(det_model, img_path, **detect_args)
    tanks = estimate_fill_levels(image, boxes, scores, method, seg_model)
    done = sum(t["fill"] is not None for t in tanks)
    print(f"{img_path.name} [{method}]: {len(boxes)} detections, {done} tanks computed")
    return {"path": img_path, "image": image, "tanks": tanks}
