"""Train the dual-head CNN.

Example:  python train.py --epochs 10
Quick test on a small subset:  python train.py --epochs 2 --max-samples 1000
"""
import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from roadsign.dataset import build_datasets
from roadsign.engine import predict
from roadsign.metrics import occlusion_report, sign_accuracy
from roadsign.model import OcclusionAwareCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Train an occlusion-aware sign classifier")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--occlusion-prob", type=float, default=0.5)
    parser.add_argument("--occlusion-weight", type=float, default=1.0,
                        help="how much the occlusion loss counts compared to the sign loss")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="model.pt")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds, val_ds, _ = build_datasets(
        args.data_dir, args.occlusion_prob, seed=args.seed, max_samples=args.max_samples)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, args.batch_size, num_workers=args.workers)

    model = OcclusionAwareCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    sign_loss_fn = nn.CrossEntropyLoss()
    occlusion_loss_fn = nn.BCEWithLogitsLoss()

    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for images, signs, occluded in train_loader:
            images, signs, occluded = images.to(device), signs.to(device), occluded.to(device)
            sign_logits, occ_logits = model(images)
            # Multi-task learning: one combined loss trains both heads together.
            loss = (sign_loss_fn(sign_logits, signs)
                    + args.occlusion_weight * occlusion_loss_fn(occ_logits, occluded))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            seen += images.size(0)
        scheduler.step()

        val = predict(model, val_loader, device)
        accuracy = sign_accuracy(val["sign_pred"], val["sign_true"])
        occlusion = occlusion_report(val["occ_prob"], val["occ_true"])
        print(f"Epoch {epoch}/{args.epochs} | train loss {total_loss / seen:.4f} | "
              f"val sign acc {accuracy:.3f} | occlusion precision {occlusion['precision']:.3f} "
              f"recall {occlusion['recall']:.3f}")

        score = (accuracy + occlusion["f1"]) / 2  # keep the checkpoint good at both tasks
        if score > best_score:
            best_score = score
            torch.save({"model_state": model.state_dict()}, args.output)
            print(f"  saved best model to {args.output}")


if __name__ == "__main__":
    main()
