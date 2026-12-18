
from pathlib import Path

import cv2
import numpy as np


def load_image(path, grayscale=False):
    """
    Load an image from disk.

    Args:
        path: Image file path.
        grayscale: Load as grayscale when True.

    Returns:
        Loaded image as a NumPy array.
    """

    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or Path.")

    if not str(path).strip():
        raise ValueError("Image path cannot be empty.")

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR

    image = cv2.imread(str(path), flag)

    if image is None:
        raise ValueError(f"Could not load image: {path}")

    return image


def save_image(path, image):
    """
    Save a NumPy image to disk.

    Returns:
        Path of the saved image.
    """

    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or Path.")

    if not str(path).strip():
        raise ValueError("Image path cannot be empty.")

    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Cannot save an empty image.")

    if image.dtype != np.uint8:
        raise TypeError("Expected a uint8 image.")

    if image.ndim not in (2, 3):
        raise ValueError("Expected a grayscale or color image.")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise ValueError(f"Could not save image: {path}")

    return output_path
