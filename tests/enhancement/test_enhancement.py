
import unittest
import numpy as np
import cv2

from visionpro.enhancement.hdr import HDR
from visionpro.enhancement.selective_object import SelectiveObjectEnhancer


class TestEnhancement(unittest.TestCase):

    def setUp(self):
        self.image = np.full((200, 300, 3), 255, dtype=np.uint8)

        cv2.rectangle(
            self.image,
            (80, 50),
            (220, 150),
            (0, 0, 255),
            -1
        )

    # HDR tests

    def test_hdr_requires_two_images(self):
        with self.assertRaises(ValueError):
            HDR(["one_image.jpg"])

    def test_hdr_fusion(self):
        hdr = HDR(["image1", "image2"])

        hdr.images = [
            np.full((200, 300, 3), 80, dtype=np.uint8),
            np.full((200, 300, 3), 180, dtype=np.uint8)
        ]

        result = hdr.fuse()

        self.assertEqual(result.shape, (200, 300, 3))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_hdr_tone_mapping(self):
        image = np.full(
            (200, 300, 3),
            0.5,
            dtype=np.float32
        )

        result = HDR.tone_map(image)

        self.assertEqual(result.shape, (200, 300, 3))
        self.assertEqual(result.dtype, np.uint8)

    # Selective object tests

    def test_red_object_detection(self):
        mask = SelectiveObjectEnhancer.create_mask(
            self.image,
            "red"
        )

        self.assertEqual(mask.shape, (200, 300))
        self.assertGreater(cv2.countNonZero(mask), 0)

    def test_object_extraction(self):
        extracted, mask = SelectiveObjectEnhancer.extract_object(
            self.image,
            "red"
        )

        self.assertEqual(extracted.shape, self.image.shape)
        self.assertEqual(mask.shape, self.image.shape[:2])

    def test_selective_enhancement(self):
        result = SelectiveObjectEnhancer.enhance(
            self.image,
            "red"
        )

        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_color(self):
        with self.assertRaises(ValueError):
            SelectiveObjectEnhancer.create_mask(
                self.image,
                "purple"
            )

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            SelectiveObjectEnhancer.create_mask(None)


if __name__ == "__main__":
    unittest.main()
