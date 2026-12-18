
import unittest
import cv2
import numpy as np

from visionpro.recognition.keypoints import keypoints
from visionpro.recognition.descriptor import descriptor
from visionpro.recognition.matcher import matcher
from visionpro.recognition.transformed_object import transformed_object


class TestRecognition(unittest.TestCase):

    def setUp(self):
        # Create a synthetic image with distinctive features.
        self.image = np.zeros((400, 400), dtype=np.uint8)

        cv2.rectangle(
            self.image,
            (100, 100),
            (300, 300),
            255,
            4
        )

        cv2.circle(
            self.image,
            (200, 200),
            70,
            255,
            4
        )

        cv2.line(
            self.image,
            (100, 200),
            (300, 200),
            255,
            3
        )

        cv2.line(
            self.image,
            (200, 100),
            (200, 300),
            255,
            3
        )

    def test_keypoint_detection(self):
        result = keypoints(self.image)

        self.assertGreater(len(result), 0)

    def test_descriptor_extraction(self):
        kp, desc = descriptor(self.image)

        self.assertGreater(len(kp), 0)
        self.assertIsNotNone(desc)
        self.assertEqual(desc.shape[1], 32)

    def test_descriptor_matching(self):
        _, desc = descriptor(self.image)

        matches = matcher(desc, desc)

        self.assertGreater(len(matches), 0)

    def test_transformed_object_found(self):
        matrix = np.float32([
            [1, 0, 20],
            [0, 1, 15]
        ])

        shifted = cv2.warpAffine(
            self.image,
            matrix,
            (400, 400)
        )

        result = transformed_object(
            self.image,
            shifted
        )

        self.assertEqual(result, "Object Found")

    def test_unrelated_object_not_found(self):
        unrelated = np.zeros((400, 400), dtype=np.uint8)

        cv2.circle(
            unrelated,
            (200, 200),
            100,
            255,
            5
        )

        cv2.line(
            unrelated,
            (50, 50),
            (350, 350),
            255,
            5
        )

        cv2.line(
            unrelated,
            (350, 50),
            (50, 350),
            255,
            5
        )

        result = transformed_object(
            self.image,
            unrelated
        )

        self.assertEqual(result, "Object Not Found")

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            transformed_object(None, self.image)


if __name__ == "__main__":
    unittest.main()
