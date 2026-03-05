import torch

def dice_score(logits, targets):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum()

    return (2. * intersection + 1e-5) / (union + 1e-5)