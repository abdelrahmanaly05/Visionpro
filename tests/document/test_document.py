
import unittest
import numpy as np

from visionpro.document.shadow_removal import ShadowRemover
from visionpro.document.denoise import DocumentDenoiser
from visionpro.document.binarization import DocumentBinarizer
from visionpro.document.clean_document import DocumentCleaner


class TestDocumentProcessing(unittest.TestCase):

    def setUp(self):
        # Create a simple synthetic document.
        self.image = np.full((200, 300), 240, dtype=np.uint8)
        self.image[50:150, 80:220] = 30

    def test_shadow_removal(self):
        result = ShadowRemover.remove(self.image)

        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_denoising(self):
        result = DocumentDenoiser.remove(self.image)

        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_otsu_binarization(self):
        result = DocumentBinarizer.otsu(self.image)

        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(set(np.unique(result)).issubset({0, 255}))

    def test_adaptive_binarization(self):
        result = DocumentBinarizer.adaptive(self.image)

        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(set(np.unique(result)).issubset({0, 255}))

    def test_complete_adaptive_pipeline(self):
        result = DocumentCleaner.process(
            self.image,
            method="adaptive"
        )

        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(set(np.unique(result)).issubset({0, 255}))

    def test_complete_otsu_pipeline(self):
        result = DocumentCleaner.process(
            self.image,
            method="otsu"
        )

        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_invalid_binarization_method(self):
        with self.assertRaises(ValueError):
            DocumentCleaner.process(
                self.image,
                method="invalid"
            )


if __name__ == "__main__":
    unittest.main()
