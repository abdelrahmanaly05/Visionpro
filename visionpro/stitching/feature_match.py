
import cv2
import numpy as np


def detect_and_match(img1, img2, nfeatures=2000, ratio=0.75):
    """
    Detect ORB features and match descriptors between two images.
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

        if image.ndim == 3:
            if image.shape[2] != 3:
                raise ValueError("Expected BGR or grayscale images.")
        elif image.ndim != 2:
            raise ValueError("Expected BGR or grayscale images.")

    if not isinstance(nfeatures, int) or isinstance(nfeatures, bool):
        raise TypeError("nfeatures must be an integer.")

    if nfeatures <= 0:
        raise ValueError("nfeatures must be positive.")

    if not isinstance(ratio, (int, float)) or isinstance(ratio, bool):
        raise TypeError("ratio must be numeric.")

    if not np.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1.")

    gray1 = (
        cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        if img1.ndim == 3 else img1
    )

    gray2 = (
        cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        if img2.ndim == 3 else img2
    )

    orb = cv2.ORB_create(nfeatures=nfeatures)

    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return kp1, kp2, []

    if len(des1) < 2 or len(des2) < 2:
        return kp1, kp2, []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    candidates = bf.knnMatch(des1, des2, k=2)

    good_matches = []

    for pair in candidates:
        if len(pair) == 2:
            first, second = pair

            if first.distance < ratio * second.distance:
                good_matches.append(first)

    good_matches.sort(key=lambda match: match.distance)

    return kp1, kp2, good_matches
