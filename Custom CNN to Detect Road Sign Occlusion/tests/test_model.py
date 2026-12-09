import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class ModelTests(unittest.TestCase):
    def test_output_shapes(self):
        import torch
        from roadsign.model import OcclusionAwareCNN

        model = OcclusionAwareCNN(num_classes=43).eval()
        sign_logits, occ_logit = model(torch.randn(4, 3, 32, 32))
        self.assertEqual(tuple(sign_logits.shape), (4, 43))
        self.assertEqual(tuple(occ_logit.shape), (4,))


if __name__ == "__main__":
    unittest.main()
