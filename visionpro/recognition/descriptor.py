
import cv2
import numpy as np


def descriptor(image, nfeatures=1000):
    """
    Detect ORB keypoints and calculate binary descriptors.
    """

    if image is None:
        raise ValueError("Input image is empty.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if image.dtype != np.uint8:
        raise TypeError("Expected uint8 image.")

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    elif image.ndim == 2:
        gray = image.copy()

    else:
        raise ValueError("Expected a grayscale or BGR image.")

    if not isinstance(nfeatures, int):
        raise TypeError("nfeatures must be an integer.")

    if nfeatures < 1:
        raise ValueError("nfeatures must be positive.")

    orb = cv2.ORB_create(nfeatures=nfeatures)

    detected_keypoints, descriptors = orb.detectAndCompute(
        gray,
        None
    )

    return detected_keypoints, descriptors
