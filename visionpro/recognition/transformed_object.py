
import cv2
import numpy as np

from visionpro.recognition.descriptor import descriptor
from visionpro.recognition.matcher import matcher


def transformed_object(
    img1,
    img2,
    threshold=15,
    ratio=0.75,
    reprojection_threshold=5.0
):
    """
    Detect whether an object in img1 is present in img2.

    Uses ORB descriptors, KNN matching, and RANSAC
    homography verification.
    """

    if img1 is None or img2 is None:
        raise ValueError("Input images cannot be empty.")

    if not isinstance(img1, np.ndarray) or not isinstance(img2, np.ndarray):
        raise TypeError("Inputs must be NumPy arrays.")

    for image in (img1, img2):
        if image.dtype != np.uint8:
            raise TypeError("Expected uint8 images.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 3 and image.shape[2] == 3:
            continue

        if image.ndim == 2:
            continue

        raise ValueError("Expected grayscale or BGR images.")

    if not isinstance(threshold, int):
        raise TypeError("threshold must be an integer.")

    if threshold < 4:
        raise ValueError("threshold must be at least 4.")

    if not isinstance(reprojection_threshold, (int, float)):
        raise TypeError("reprojection_threshold must be numeric.")

    if not np.isfinite(reprojection_threshold) or reprojection_threshold <= 0:
        raise ValueError("reprojection_threshold must be positive.")

    # Step 1: Extract keypoints and descriptors.
    kp1, desc1 = descriptor(img1)
    kp2, desc2 = descriptor(img2)

    if desc1 is None or desc2 is None:
        return "Object Not Found"

    # Step 2: Find good feature matches.
    matches = matcher(desc1, desc2, ratio=ratio)

    if len(matches) < 4:
        return "Object Not Found"

    # Step 3: Extract matching keypoint coordinates.
    points1 = np.float32([
        kp1[match.queryIdx].pt for match in matches
    ]).reshape(-1, 1, 2)

    points2 = np.float32([
        kp2[match.trainIdx].pt for match in matches
    ]).reshape(-1, 1, 2)

    # Step 4: Verify geometric consistency using RANSAC.
    homography, inlier_mask = cv2.findHomography(
        points1,
        points2,
        cv2.RANSAC,
        reprojection_threshold
    )

    if homography is None or inlier_mask is None:
        return "Object Not Found"

    inlier_count = int(inlier_mask.sum())

    # Step 5: Decide based on geometrically verified matches.
    if inlier_count >= threshold:
        return "Object Found"

    return "Object Not Found"
