"""Evaluate a trained model on the official GTSRB test set (with synthetic occlusion).

Example:  python evaluate.py --checkpoint model.pt
"""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from roadsign.dataset import build_datasets
from roadsign.engine import predict
from roadsign.metrics import sign_accuracy, threshold_sweep
from roadsign.model import OcclusionAwareCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the occlusion-aware sign classifier")
    parser.add_argument("--checkpoint", default="model.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--occlusion-prob", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results", default="results.json")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_ds = build_datasets(
        args.data_dir, args.occlusion_prob, seed=args.seed, max_samples=args.max_samples)
    loader = DataLoader(test_ds, args.batch_size, num_workers=args.workers)

    model = OcclusionAwareCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model_state"])
    out = predict(model, loader, device)

    occluded = out["occ_true"].astype(bool)
    results = {
        "sign_accuracy_all": sign_accuracy(out["sign_pred"], out["sign_true"]),
        "sign_accuracy_clean": sign_accuracy(out["sign_pred"], out["sign_true"], ~occluded),
        "sign_accuracy_occluded": sign_accuracy(out["sign_pred"], out["sign_true"], occluded),
        "occlusion_by_threshold": threshold_sweep(out["occ_prob"], out["occ_true"]),
    }

    print(f"Test images: {len(occluded)} ({occluded.sum()} occluded)")
    print(f"Sign accuracy  all: {results['sign_accuracy_all']:.3f} | "
          f"clean: {results['sign_accuracy_clean']:.3f} | "
          f"occluded: {results['sign_accuracy_occluded']:.3f}")
    print("\nOcclusion detection (lower threshold = catches more, but more false alarms)")
    print(f"{'thresh':>6} {'precision':>10} {'recall':>8} {'f1':>6}   TP    FP    FN    TN")
    for r in results["occlusion_by_threshold"]:
        print(f"{r['threshold']:>6} {r['precision']:>10.3f} {r['recall']:>8.3f} {r['f1']:>6.3f}  "
              f"{r['tp']:>4} {r['fp']:>5} {r['fn']:>5} {r['tn']:>5}")

    with open(args.results, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"\nSaved results to {args.results}")


if __name__ == "__main__":
    main()
