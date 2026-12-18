
import cv2
import numpy as np
import unittest

from visionpro.auto_enhancement.auto_enhance import AutoEnhancer


class TestAutoEnhancer(unittest.TestCase):

    def test_quality_report(self):
        image = np.full(
            (100, 100, 3),
            255,
            dtype=np.uint8
        )

        result = AutoEnhancer.enhance(image)

        self.assertIn("quality", result)
        self.assertEqual(
            result["quality"]["quality_status"],
            "WARNING"
        )
        self.assertIn(
            "Potential overexposure",
            result["quality"]["warnings"]
        )


if __name__ == "__main__":
    unittest.main()
