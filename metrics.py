from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

try:
    from medpy.metric.binary import asd as _medpy_asd
    from medpy.metric.binary import hd95 as _medpy_hd95

    _HAS_MEDPY = True
except Exception:
    _HAS_MEDPY = False


def _confusion(pred_bin: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float, float]:
    pred = pred_bin.reshape(-1).astype(bool)
    gt = gt.reshape(-1).astype(bool)
    tp = float(np.count_nonzero(pred & gt))
    fp = float(np.count_nonzero(pred & ~gt))
    fn = float(np.count_nonzero(~pred & gt))
    tn = float(np.count_nonzero(~pred & ~gt))
    return tn, fp, fn, tp

def dice_iou_from_confusion(tn, fp, fn, tp, eps: float = 1e-8):
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    return 100.0 * dice, 100.0 * iou

def binary_iou(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-5) -> float:
    pred = np.asarray(pred_bin) > 0.5
    gt = np.asarray(gt_bin) > 0.5
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float((inter + eps) / (union + eps))

def _surface_distances(result: np.ndarray, reference: np.ndarray, spacing) -> np.ndarray:
    from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

    result = np.asarray(result, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    footprint = generate_binary_structure(result.ndim, 1)
    result_border = result ^ binary_erosion(result, structure=footprint, iterations=1)
    reference_border = reference ^ binary_erosion(reference, structure=footprint, iterations=1)
    dt = distance_transform_edt(~reference_border, sampling=spacing)
    return dt[result_border]

def hd95(result: np.ndarray, reference: np.ndarray, spacing=(1.0, 1.0)) -> float:
    if _HAS_MEDPY:
        return float(_medpy_hd95(result, reference, voxelspacing=spacing))
    hd1 = _surface_distances(reference, result, spacing)
    hd2 = _surface_distances(result, reference, spacing)
    return float(np.percentile(np.hstack((hd1, hd2)), 95))

def asd(result: np.ndarray, reference: np.ndarray, spacing=(1.0, 1.0)) -> float:
    if _HAS_MEDPY:
        return float(_medpy_asd(result, reference, voxelspacing=spacing))
    hd1 = _surface_distances(reference, result, spacing)
    hd2 = _surface_distances(result, reference, spacing)
    return float(np.mean(np.hstack((hd1, hd2))))

average_surface_distance = asd

def roc_auc_score(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int(np.count_nonzero(y_true == 1))
    n_neg = int(y_true.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    uniq, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    del uniq
    cum = np.cumsum(counts)
    start = cum - counts + 1
    avg_rank = (start + cum - 1) / 2.0
    ranks = avg_rank[inv]
    rank_sum_pos = float(ranks[y_true == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

def compute_metrics(
    preds_bin: Sequence[np.ndarray],
    preds_prob: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    spacing: Tuple[float, float] = (1.0, 1.0),
    include_per_image: bool = False,
) -> Dict[str, float]:
    if not (len(preds_bin) == len(preds_prob) == len(gts)):
        raise ValueError("preds_bin, preds_prob and gts must have the same length")

    pred_flat = np.concatenate([np.asarray(p).reshape(-1) for p in preds_bin])
    prob_flat = np.concatenate([np.asarray(p).reshape(-1) for p in preds_prob])
    gt_flat = np.concatenate([np.asarray(g).reshape(-1) for g in gts])
    tn, fp, fn, tp = _confusion(pred_flat, gt_flat)
    dice, iou = dice_iou_from_confusion(tn, fp, fn, tp)
    acc = 100.0 * (tp + tn) / max(tp + tn + fp + fn, 1.0)
    precision = 100.0 * tp / max(tp + fp, 1e-8)
    recall = 100.0 * tp / max(tp + fn, 1e-8)
    specificity = 100.0 * tn / max(tn + fp, 1e-8)

    per_dice, per_iou, per_hd95, per_asd = [], [], [], []
    for p_bin, gt in zip(preds_bin, gts):
        p2 = np.squeeze(np.asarray(p_bin))
        g2 = np.squeeze(np.asarray(gt))
        tn_i, fp_i, fn_i, tp_i = _confusion(p2, g2)
        d_i, i_i = dice_iou_from_confusion(tn_i, fp_i, fn_i, tp_i)
        per_dice.append(d_i)
        per_iou.append(i_i)
        if p2.sum() == 0 or g2.sum() == 0:
            per_hd95.append(np.nan)
            per_asd.append(np.nan)
            continue
        try:
            per_hd95.append(hd95(p2, g2, spacing=spacing))
            per_asd.append(asd(p2, g2, spacing=spacing))
        except Exception:
            per_hd95.append(np.nan)
            per_asd.append(np.nan)

    result = {
        "n_images": len(gts),
        "ACC": acc,
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "AUC": 100.0 * roc_auc_score(gt_flat, prob_flat),
        "HD95": float(np.nanmean(per_hd95)) if not np.all(np.isnan(per_hd95)) else float("nan"),
        "ASD": float(np.nanmean(per_asd)) if not np.all(np.isnan(per_asd)) else float("nan"),
        "Dice_per_image": float(np.mean(per_dice)),
        "IoU_per_image": float(np.mean(per_iou)),
        "HD95_skipped": int(np.isnan(per_hd95).sum()),
        "ASD_skipped": int(np.isnan(per_asd).sum()),
    }
    if include_per_image:
        result["per_image"] = {
            "Dice": per_dice,
            "IoU": per_iou,
            "HD95": per_hd95,
            "ASD": per_asd,
        }
    return result

def iou_score(output, target):
    import torch

    smooth = 1e-5
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5

    intersection = (output_ & target_).sum()
    union = (output_ | target_).sum()
    iou = (intersection + smooth) / (union + smooth)
    dice = (2 * iou) / (iou + 1)

    out_t = torch.tensor(output_)
    gt_t = torch.tensor(target_)
    se = _legacy_ratio(out_t, gt_t, "tp")
    pc = _legacy_ratio(out_t, gt_t, "precision")
    sp = _legacy_ratio(out_t, gt_t, "specificity")
    acc = float(torch.sum(out_t == gt_t)) / float(out_t.numel())
    f1 = 2 * se * pc / (se + pc + 1e-6)
    return iou, dice, se, pc, f1, sp, acc

def _legacy_ratio(pred, gt, kind):
    import torch

    if kind == "tp":
        num = ((pred == 1).byte() + (gt == 1).byte()) == 2
        den = num | (((pred == 0).byte() + (gt == 1).byte()) == 2)
    elif kind == "precision":
        num = ((pred == 1).byte() + (gt == 1).byte()) == 2
        den = num | (((pred == 1).byte() + (gt == 0).byte()) == 2)
    else:
        num = ((pred == 0).byte() + (gt == 0).byte()) == 2
        den = num | (((pred == 1).byte() + (gt == 0).byte()) == 2)
    return float(torch.sum(num)) / (float(torch.sum(den)) + 1e-6)

def dice_coef(output, target):
    import torch

    smooth = 1e-5
    output = torch.sigmoid(output).view(-1).data.cpu().numpy()
    target = target.view(-1).data.cpu().numpy()
    intersection = (output * target).sum()
    return (2.0 * intersection + smooth) / (output.sum() + target.sum() + smooth)
