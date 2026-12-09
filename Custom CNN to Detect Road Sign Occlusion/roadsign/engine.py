"""Run a model over a data loader and collect predictions as NumPy arrays."""
import torch


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    sign_pred, sign_true, occ_prob, occ_true = [], [], [], []
    for images, signs, occluded in loader:
        sign_logits, occ_logits = model(images.to(device))
        sign_pred.append(sign_logits.argmax(dim=1).cpu())
        occ_prob.append(torch.sigmoid(occ_logits).cpu())
        sign_true.append(signs)
        occ_true.append(occluded)
    return {
        "sign_pred": torch.cat(sign_pred).numpy(),
        "sign_true": torch.cat(sign_true).numpy(),
        "occ_prob": torch.cat(occ_prob).numpy(),
        "occ_true": torch.cat(occ_true).numpy(),
    }
