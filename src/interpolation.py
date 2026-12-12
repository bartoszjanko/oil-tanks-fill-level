"""Image upscaling with OpenCV interpolation methods."""
import cv2
import numpy as np
from PIL import Image

# method names used in the project -> OpenCV interpolation constants
INTERPOLATIONS = {'nearest': cv2.INTER_NEAREST, 'bilinear': cv2.INTER_LINEAR,
                  'bicubic': cv2.INTER_CUBIC, 'lanczos': cv2.INTER_LANCZOS4}


def upscale(path, scale, method, out_dir):
    """
    Upscale an image scale times with the given method (an INTERPOLATIONS key) and save it as PNG.

    If the output file already exists, it is not recomputed. Returns the path to the file.
    """
    out = out_dir / f'{path.stem}_{method}_x{scale}.png'
    if not out.exists():
        image = np.array(Image.open(path).convert('RGB'))
        Image.fromarray(cv2.resize(image, None, fx=scale, fy=scale,
                                   interpolation=INTERPOLATIONS[method])).save(out)
    return out
