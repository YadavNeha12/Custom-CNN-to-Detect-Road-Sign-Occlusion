# Occlusion-Aware Road Sign CNN

A PyTorch CNN that looks at a traffic sign and answers two questions at once:
1. **Which sign is it?** (43 GTSRB classes)
2. **Is it occluded?** (yes/no, e.g. leaves, mud, graffiti)

## Setup
    pip install -r requirements.txt

## Run
    python preview_occlusions.py                 # picture of clean vs occluded signs
    python train.py --epochs 10                  # downloads GTSRB on first run
    python evaluate.py --checkpoint model.pt     # precision / recall report
    python -m unittest -v                        # tests

Quick check that everything works (a few minutes on CPU):

    python train.py --epochs 2 --max-samples 1000
    python evaluate.py --max-samples 1000

## How it works
- `roadsign/occlusion.py`: draws synthetic leaves, mud and graffiti. An image is labelled
  "occluded" only if at least 10% of it is covered.
- `roadsign/dataset.py`: GTSRB + occlusion on 50% of images. Training occlusion is random each
  epoch; validation and test occlusion is fixed per image so results are reproducible.
- `roadsign/model.py`: shared convolutional backbone, then two heads (sign logits, occlusion logit).
- `train.py`: loss = CrossEntropy(sign) + BCE(occlusion), so both tasks train together.
- `roadsign/metrics.py`: precision, recall, F1, confusion counts, threshold sweep.

## Design notes
- No horizontal flips: they would turn "turn left" into "turn right".
- Recall matters most for safety (a missed occlusion is the dangerous error), so
  `evaluate.py` reports results at thresholds 0.3 / 0.5 / 0.7.
- Training images are split randomly into train/validation, and GTSRB contains several
  photos of each physical sign. Validation scores are therefore slightly optimistic; the
  official test split is the number to report.
