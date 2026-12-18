
import cv2
import numpy as np

from .feature_match import detect_and_match
from .homography import compute_homography
from .blend import simple_blend


def stitch_images(img1, img2, nfeatures=2000):
    """
    Stitch two overlapping BGR or grayscale images into a panorama.
    """

    for image in (img1, img2):
        if image is None:
            raise ValueError("Input image is empty.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 images.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 3 and image.shape[2] != 3:
            raise ValueError("Expected BGR or grayscale images.")

        if image.ndim not in (2, 3):
            raise ValueError("Expected BGR or grayscale images.")

    if img1.ndim != img2.ndim:
        raise ValueError("Both images must have the same number of channels.")

    if img1.ndim == 3 and img1.shape[2] != img2.shape[2]:
        raise ValueError("Both images must have the same number of channels.")

    if not isinstance(nfeatures, int) or isinstance(nfeatures, bool):
        raise TypeError("nfeatures must be an integer.")

    if nfeatures <= 0:
        raise ValueError("nfeatures must be positive.")

    # Convert grayscale inputs to BGR for consistent output.
    image1 = (
        cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
        if img1.ndim == 2 else img1.copy()
    )

    image2 = (
        cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
        if img2.ndim == 2 else img2.copy()
    )

    kp1, kp2, matches = detect_and_match(
        image1,
        image2,
        nfeatures=nfeatures
    )

    if len(matches) < 4:
        raise ValueError("Not enough reliable feature matches.")

    homography = compute_homography(
        kp1,
        kp2,
        matches
    )

    if homography is None:
        raise ValueError("Homography could not be computed.")

    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    corners1 = np.float32([
        [0, 0],
        [w1, 0],
        [w1, h1],
        [0, h1]
    ]).reshape(-1, 1, 2)

    corners2 = np.float32([
        [0, 0],
        [w2, 0],
        [w2, h2],
        [0, h2]
    ]).reshape(-1, 1, 2)

    transformed_corners2 = cv2.perspectiveTransform(
        corners2,
        homography
    )

    all_corners = np.concatenate(
        (corners1, transformed_corners2),
        axis=0
    )

    if not np.all(np.isfinite(all_corners)):
        raise ValueError("Invalid panorama boundaries.")

    x_min, y_min = np.floor(
        all_corners.min(axis=0).ravel()
    ).astype(int)

    x_max, y_max = np.ceil(
        all_corners.max(axis=0).ravel()
    ).astype(int)

    width = x_max - x_min
    height = y_max - y_min

    if width <= 0 or height <= 0:
        raise ValueError("Invalid panorama dimensions.")

    if width * height > 100_000_000:
        raise ValueError("Panorama dimensions are too large.")

    translation = np.array([
        [1, 0, -x_min],
        [0, 1, -y_min],
        [0, 0, 1]
    ], dtype=np.float64)

    translated_homography = translation @ homography

    warped_image2 = cv2.warpPerspective(
        image2,
        translated_homography,
        (width, height)
    )

    warped_image1 = cv2.warpPerspective(
        image1,
        translation,
        (width, height)
    )

    panorama = simple_blend(
        warped_image1,
        warped_image2
    )

    return panorama
