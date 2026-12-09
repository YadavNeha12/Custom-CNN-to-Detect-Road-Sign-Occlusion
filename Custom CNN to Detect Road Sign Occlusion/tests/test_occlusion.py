import random
import unittest

import numpy as np
from PIL import Image

from roadsign.occlusion import MIN_COVERAGE, apply_random_occlusion


def grey_image(size=32):
    return Image.new("RGB", (size, size), (128, 128, 128))


class OcclusionTests(unittest.TestCase):
    def test_keeps_size_and_mode(self):
        result, _ = apply_random_occlusion(grey_image(), random.Random(1))
        self.assertEqual(result.size, (32, 32))
        self.assertEqual(result.mode, "RGB")

    def test_covers_at_least_minimum_area(self):
        for seed in range(200):
            _, coverage = apply_random_occlusion(grey_image(), random.Random(seed))
            self.assertGreaterEqual(coverage, MIN_COVERAGE, f"seed {seed}")
            self.assertLessEqual(coverage, 1.0)

    def test_image_actually_changes(self):
        original = grey_image()
        result, _ = apply_random_occlusion(original, random.Random(3))
        self.assertTrue(np.any(np.asarray(original) != np.asarray(result)))

    def test_same_seed_gives_same_result(self):
        a, _ = apply_random_occlusion(grey_image(), random.Random(7))
        b, _ = apply_random_occlusion(grey_image(), random.Random(7))
        self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))


if __name__ == "__main__":
    unittest.main()
