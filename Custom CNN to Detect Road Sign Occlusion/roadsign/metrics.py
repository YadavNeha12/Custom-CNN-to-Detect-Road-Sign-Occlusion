"""Evaluation metrics, written with NumPy only so they are easy to test."""
import numpy as np


def _safe_divide(numerator, denominator):
    return float(numerator) / denominator if denominator else 0.0


def occlusion_report(occ_prob, occ_true, threshold=0.5):
    """Precision, recall, F1 and the confusion counts for occlusion detection.

    Precision: of the signs flagged as occluded, how many really were?
    Recall:    of the really occluded signs, how many did we catch?
    """
    predicted = np.asarray(occ_prob) >= threshold
    actual = np.asarray(occ_true).astype(bool)
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    return {
        "threshold": threshold,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": _safe_divide(2 * precision * recall, precision + recall),
        "accuracy": _safe_divide(tp + tn, tp + fp + fn + tn),
    }


def threshold_sweep(occ_prob, occ_true, thresholds=(0.3, 0.5, 0.7)):
    """Same report at several thresholds: lower threshold = higher recall."""
    return [occlusion_report(occ_prob, occ_true, t) for t in thresholds]


def sign_accuracy(sign_pred, sign_true, mask=None):
    """Classification accuracy, optionally only on rows where mask is True."""
    sign_pred, sign_true = np.asarray(sign_pred), np.asarray(sign_true)
    if mask is not None:
        mask = np.asarray(mask).astype(bool)
        sign_pred, sign_true = sign_pred[mask], sign_true[mask]
    return _safe_divide(np.sum(sign_pred == sign_true), len(sign_true))
