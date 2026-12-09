"""Save a picture of clean vs occluded training images (useful for your report).

Example:  python preview_occlusions.py
"""
import random

from PIL import Image
from torchvision.datasets import GTSRB

from roadsign.dataset import IMAGE_SIZE
from roadsign.occlusion import apply_random_occlusion

COUNT, SCALE = 8, 4  # 8 signs, enlarged 4x so they are easy to see


def main(data_dir="data", output="occlusion_examples.png"):
    base = GTSRB(root=data_dir, split="train", download=True)
    rng = random.Random(0)
    sheet = Image.new("RGB", (COUNT * IMAGE_SIZE, 2 * IMAGE_SIZE), "white")
    for column, index in enumerate(rng.sample(range(len(base)), COUNT)):
        clean = base[index][0].convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        occluded, _ = apply_random_occlusion(clean, rng)
        sheet.paste(clean, (column * IMAGE_SIZE, 0))                 # top row: clean
        sheet.paste(occluded, (column * IMAGE_SIZE, IMAGE_SIZE))     # bottom row: occluded
    sheet.resize((sheet.width * SCALE, sheet.height * SCALE), Image.NEAREST).save(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
