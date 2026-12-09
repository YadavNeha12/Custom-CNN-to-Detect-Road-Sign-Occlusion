import unittest

from roadsign.metrics import occlusion_report, sign_accuracy, threshold_sweep


class MetricsTests(unittest.TestCase):
    def test_known_confusion_counts(self):
        report = occlusion_report([0.9, 0.2, 0.8, 0.1], [1, 1, 0, 0], threshold=0.5)
        self.assertEqual((report["tp"], report["fp"], report["fn"], report["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(report["precision"], 0.5)
        self.assertAlmostEqual(report["recall"], 0.5)

    def test_no_positive_predictions_does_not_crash(self):
        report = occlusion_report([0.1, 0.2], [1, 0])
        self.assertEqual(report["precision"], 0.0)
        self.assertEqual(report["recall"], 0.0)

    def test_lower_threshold_never_lowers_recall(self):
        probs, truth = [0.9, 0.4, 0.35, 0.2, 0.6], [1, 1, 1, 0, 0]
        recalls = [r["recall"] for r in threshold_sweep(probs, truth, (0.7, 0.5, 0.3))]
        self.assertEqual(recalls, sorted(recalls))

    def test_sign_accuracy_with_mask(self):
        self.assertAlmostEqual(sign_accuracy([1, 2, 3], [1, 2, 0]), 2 / 3)
        self.assertAlmostEqual(sign_accuracy([1, 2, 3], [1, 2, 0], mask=[1, 1, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
