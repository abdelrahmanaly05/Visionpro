
import cv2
import numpy as np


def matcher(desc1, desc2, ratio=0.75):
    """
    Match ORB descriptors using the KNN ratio test.
    """

    if desc1 is None or desc2 is None:
        return []

    if not isinstance(desc1, np.ndarray) or not isinstance(desc2, np.ndarray):
        raise TypeError("Descriptors must be NumPy arrays.")

    if desc1.dtype != np.uint8 or desc2.dtype != np.uint8:
        raise TypeError("ORB descriptors must have uint8 dtype.")

    if desc1.ndim != 2 or desc2.ndim != 2:
        raise ValueError("Descriptors must be two-dimensional.")

    if desc1.shape[1] != desc2.shape[1]:
        raise ValueError("Descriptor dimensions must match.")

    if not isinstance(ratio, (int, float)):
        raise TypeError("ratio must be numeric.")

    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1.")

    if len(desc1) < 2 or len(desc2) < 2:
        return []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    candidates = bf.knnMatch(desc1, desc2, k=2)

    good_matches = []

    for pair in candidates:
        if len(pair) < 2:
            continue

        best, second = pair

        if best.distance < ratio * second.distance:
            good_matches.append(best)

    return sorted(good_matches, key=lambda match: match.distance)
