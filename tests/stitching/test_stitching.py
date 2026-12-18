
import unittest
import cv2
import numpy as np

from visionpro.stitching import (
    detect_and_match,
    simple_blend,
    stitch_images,
    speed_stitch_images
)


class TestStitching(unittest.TestCase):

    def setUp(self):
        # Create a larger image with many distinctive features.
        rng = np.random.default_rng(42)

        self.scene = rng.integers(
            0, 256,
            (350, 600, 3),
            dtype=np.uint8
        )

        for _ in range(50):
            x = int(rng.integers(10, 590))
            y = int(rng.integers(10, 340))
            color = tuple(
                int(v) for v in rng.integers(0, 256, 3)
            )

            cv2.circle(
                self.scene,
                (x, y),
                5,
                color,
                -1
            )

        self.img1 = self.scene[:, :400].copy()
        self.img2 = self.scene[:, 200:].copy()

    def test_feature_matching(self):
        kp1, kp2, matches = detect_and_match(
            self.img1,
            self.img2
        )

        self.assertGreater(len(kp1), 0)
        self.assertGreater(len(kp2), 0)
        self.assertGreaterEqual(len(matches), 4)

    def test_simple_blend(self):
        image1 = np.full((100, 150, 3), 100, dtype=np.uint8)
        image2 = np.full((100, 150, 3), 200, dtype=np.uint8)

        result = simple_blend(image1, image2)

        self.assertEqual(result.shape, image1.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 100))
        self.assertTrue(np.all(result <= 200))

    def test_panorama_stitching(self):
        result = stitch_images(self.img1, self.img2)

        self.assertEqual(result.ndim, 3)
        self.assertEqual(result.shape[2], 3)
        self.assertEqual(result.dtype, np.uint8)

        # The panorama should be wider than either input image.
        self.assertGreater(result.shape[1], self.img1.shape[1])

    def test_speed_stitching(self):
        result = speed_stitch_images(self.img1, self.img2)

        self.assertEqual(result.ndim, 3)
        self.assertEqual(result.shape[2], 3)
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            stitch_images(None, self.img2)

    def test_unrelated_images(self):
        blank1 = np.zeros((200, 200, 3), dtype=np.uint8)
        blank2 = np.zeros((200, 200, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            stitch_images(blank1, blank2)


if __name__ == "__main__":
    unittest.main()
