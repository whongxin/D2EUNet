from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        smooth = 1e-5
        prob = torch.sigmoid(logits)
        num = target.size(0)
        prob = prob.view(num, -1)
        target = target.view(num, -1)
        intersection = prob * target
        dice = (2.0 * intersection.sum(1) + smooth) / (
            prob.sum(1) + target.sum(1) + smooth
        )
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice

def uncertainty(evidence: torch.Tensor, num_classes: int = 2):
    S = torch.sum(evidence + 1.0, dim=1, keepdim=True)
    b = evidence / S
    u = num_classes / S
    return u, b, S

def evidential_loss(
    evidence: torch.Tensor,
    target: torch.Tensor,
    beta: float = 0.5,
    num_classes: int = 2,
) -> torch.Tensor:
    u, b, _ = uncertainty(evidence, num_classes)
    p_fg = b[:, 1:2, :, :] + u / num_classes
    pred_label = (p_fg > 0.5).float()

    target = target.float()
    correct_mask = (pred_label == target).float()
    wrong_mask = 1.0 - correct_mask

    eps = 1e-6
    term_correct = -beta * (p_fg * torch.log(1.0 - u + eps) * correct_mask).mean()
    term_wrong = -(1.0 - beta) * (
        (1.0 - p_fg) * torch.log(u + eps) * wrong_mask
    ).mean()
    return term_correct + term_wrong
