
import cv2
import numpy as np


class DepthMapGenerator:
    """
    Converts disparity values into visual and inverse-depth maps.

    These maps represent relative depth, not calibrated distances
    in meters.
    """

    @staticmethod
    def _validate_disparity(disparity):

        if disparity is None:
            raise ValueError("Disparity map is empty.")

        if not isinstance(disparity, np.ndarray):
            raise TypeError("Disparity must be a NumPy array.")

        if disparity.ndim != 2:
            raise ValueError("Disparity must be a 2D array.")

        if disparity.size == 0:
            raise ValueError("Disparity map is empty.")

        if not np.issubdtype(disparity.dtype, np.number):
            raise TypeError("Disparity must contain numeric values.")

        if not np.all(np.isfinite(disparity)):
            raise ValueError("Disparity contains invalid numeric values.")

    @staticmethod
    def _normalize_valid_values(values):

        normalized = np.zeros(values.shape, dtype=np.uint8)

        if values.size == 0:
            return normalized

        low = np.percentile(values, 2)
        high = np.percentile(values, 98)

        if high <= low:
            normalized[values > 0] = 255
            return normalized

        scaled = (values - low) / (high - low)
        scaled = np.clip(scaled, 0, 1)

        normalized = (scaled * 255).astype(np.uint8)

        return normalized

    def to_depth_map(self, disparity):
        """
        Create a colorized relative-depth visualization.
        """

        self._validate_disparity(disparity)

        valid_mask = disparity > 0

        if not np.any(valid_mask):
            return np.zeros(
                (*disparity.shape, 3),
                dtype=np.uint8
            )

        valid_values = disparity[valid_mask]

        normalized = np.zeros(
            disparity.shape,
            dtype=np.uint8
        )

        normalized[valid_mask] = self._normalize_valid_values(
            valid_values
        )

        depth_map = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET
        )

        # Display invalid regions in black.
        depth_map[~valid_mask] = 0

        return depth_map

    def inverse_depth(self, disparity):
        """
        Generate a normalized inverse-disparity map.

        Larger disparity generally means a closer object.
        """

        self._validate_disparity(disparity)

        valid_mask = disparity > 0

        inverse = np.zeros(
            disparity.shape,
            dtype=np.float32
        )

        inverse[valid_mask] = 1.0 / disparity[valid_mask]

        result = np.zeros(
            disparity.shape,
            dtype=np.uint8
        )

        if np.any(valid_mask):
            valid_values = inverse[valid_mask]

            result[valid_mask] = self._normalize_valid_values(
                valid_values
            )

        return result
