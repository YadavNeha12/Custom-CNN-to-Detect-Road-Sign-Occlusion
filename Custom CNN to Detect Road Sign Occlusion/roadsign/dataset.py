"""GTSRB with synthetic occlusion and two labels per image."""
import random

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import GTSRB

from .occlusion import apply_random_occlusion

NUM_CLASSES = 43
IMAGE_SIZE = 32


class OccludedGTSRB(Dataset):
    """Returns (image, sign_label, occluded_label).

    Each image is occluded with probability `occlusion_prob`.
    - Training: random every time, so the model sees new occluders each epoch.
    - Validation/test: deterministic per image, so metrics are reproducible.
    """

    def __init__(self, base, indices, occlusion_prob=0.5, deterministic=False,
                 seed=0, image_size=IMAGE_SIZE):
        self.base = base
        self.indices = indices
        self.occlusion_prob = occlusion_prob
        self.deterministic = deterministic
        self.seed = seed
        self.image_size = image_size
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        base_index = self.indices[position]
        image, sign_label = self.base[base_index]
        image = image.convert("RGB").resize((self.image_size, self.image_size))

        rng = random.Random(self.seed * 1_000_003 + base_index) if self.deterministic \
            else random.Random()
        occluded = rng.random() < self.occlusion_prob
        if occluded:
            image, _ = apply_random_occlusion(image, rng)

        return self.to_tensor(image), sign_label, torch.tensor(float(occluded))


def build_datasets(data_dir, occlusion_prob=0.5, val_fraction=0.2, seed=0, max_samples=None):
    """Create train / validation / test datasets (downloads GTSRB on first use)."""
    full_train = GTSRB(root=data_dir, split="train", download=True)
    test = GTSRB(root=data_dir, split="test", download=True)

    indices = list(range(len(full_train)))
    random.Random(seed).shuffle(indices)
    test_indices = list(range(len(test)))
    if max_samples:  # small subset for quick experiments
        indices, test_indices = indices[:max_samples], test_indices[:max_samples]

    n_val = int(len(indices) * val_fraction)
    train_ds = OccludedGTSRB(full_train, indices[n_val:], occlusion_prob, deterministic=False)
    val_ds = OccludedGTSRB(full_train, indices[:n_val], occlusion_prob, True, seed)
    test_ds = OccludedGTSRB(test, test_indices, occlusion_prob, True, seed + 1)
    return train_ds, val_ds, test_ds
