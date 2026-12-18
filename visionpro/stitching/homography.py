
import cv2
import numpy as np


def compute_homography(
    kp1,
    kp2,
    matches,
    max_matches=100,
    reprojection_threshold=5.0
):
    """
    Compute a homography mapping image 2 coordinates to image 1.
    """

    if matches is None or len(matches) < 4:
        return None

    if not isinstance(max_matches, int) or isinstance(max_matches, bool):
        raise TypeError("max_matches must be an integer.")

    if max_matches < 4:
        raise ValueError("max_matches must be at least 4.")

    if not np.isfinite(reprojection_threshold) or reprojection_threshold <= 0:
        raise ValueError("reprojection_threshold must be positive.")

    selected_matches = matches[:max_matches]

    if len(selected_matches) < 4:
        return None

    pts1 = np.float32([
        kp1[m.queryIdx].pt for m in selected_matches
    ]).reshape(-1, 1, 2)

    pts2 = np.float32([
        kp2[m.trainIdx].pt for m in selected_matches
    ]).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        pts2,
        pts1,
        cv2.RANSAC,
        float(reprojection_threshold)
    )

    if homography is None or mask is None:
        return None

    if not np.all(np.isfinite(homography)):
        return None

    if np.count_nonzero(mask) < 4:
        return None

    return homography
