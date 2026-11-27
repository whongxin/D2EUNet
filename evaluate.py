from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import DATASETS, build_dataset
from metrics import compute_metrics
from model import D2EUNet

def load_model(ckpt_path: str, device: torch.device, num_classes: int = 2) -> D2EUNet:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    weights = state.get("model", state) if isinstance(state, dict) else state
    model = D2EUNet(img_ch=3, output_ch=1, num_classes=num_classes)
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            f"checkpoint {ckpt_path} does not match this architecture: {error}"
        ) from error
    model.to(device).eval()
    return model

@torch.no_grad()
def predict_loader(model, loader, device) -> Tuple[list, list, list]:
    preds_bin, preds_prob, gts = [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        seg, _ = model.val(image)
        prob = torch.sigmoid(seg).cpu().numpy()
        preds_bin.append((prob > 0.5).astype(np.float32))
        preds_prob.append(prob)
        gts.append(batch["label"].cpu().numpy())
    return preds_bin, preds_prob, gts

def format_table(metrics: Dict[str, float]) -> str:
    rows = [
        ("Dice (aggregate, %)", f"{metrics['Dice']:.2f}"),
        ("IoU  (aggregate, %)", f"{metrics['IoU']:.2f}"),
        ("HD95 (px)", f"{metrics['HD95']:.2f}"),
        ("ASD  (px)", f"{metrics['ASD']:.2f}"),
        ("Dice (per image, %)", f"{metrics['Dice_per_image']:.2f}"),
        ("IoU  (per image, %)", f"{metrics['IoU_per_image']:.2f}"),
        ("AUC  (%)", f"{metrics['AUC']:.2f}"),
        ("ACC  (%)", f"{metrics['ACC']:.2f}"),
        ("Precision (%)", f"{metrics['Precision']:.2f}"),
        ("Recall (%)", f"{metrics['Recall']:.2f}"),
        ("Specificity (%)", f"{metrics['Specificity']:.2f}"),
        ("images", str(metrics["n_images"])),
        ("HD95 skipped", str(metrics["HD95_skipped"])),
    ]
    width = max(len(name) for name, _ in rows)
    return "\n".join(f"  {name.ljust(width)} : {value}" for name, value in rows)

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate D2EUNet on a held-out split.")
    # CHANGE ME: your own trained checkpoint
    parser.add_argument("--ckpt", default='E:/Users/whx/pycharm/workplace/DGAUNet-change/D2EUNet/runs/isic2018_20261124-201031/best.pth')
    # ddti / isic2018 / gcps
    parser.add_argument("--dataset", choices=DATASETS, default="isic2018")
    # CHANGE ME: your own dataset folder
    parser.add_argument("--data-root", default='E:/Users/whx/data/ISIC-2018')
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--splits-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow-partial", action="store_true",
                        help="skip samples without an image/mask pair instead of failing "
                             "(metrics then describe a subset of the split)")
    parser.add_argument("--out-dir", default=None,
                        help="defaults to the checkpoint's directory")
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out_dir, exist_ok=True)

    dataset = build_dataset(args.dataset, args.data_root, args.split, img_size=args.img_size,
                            seed=args.seed, split_file=args.split_file,
                            cache_dir=args.splits_dir, strict=not args.allow_partial)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers)

    model = load_model(args.ckpt, device, num_classes=args.num_classes)
    preds_bin, preds_prob, gts = predict_loader(model, loader, device)

    metrics = compute_metrics(preds_bin, preds_prob, gts, include_per_image=True)
    per_image = metrics.pop("per_image")
    metrics["dataset"] = args.dataset
    metrics["split"] = args.split
    metrics["checkpoint"] = os.path.abspath(args.ckpt)

    print(f"[{args.dataset}/{args.split}] {metrics['n_images']} images")
    print(format_table(metrics))

    json_path = os.path.join(out_dir, f"metrics_{args.dataset}_{args.split}.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)

    csv_path = os.path.join(out_dir, f"per_image_{args.dataset}_{args.split}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "Dice", "IoU", "HD95", "ASD"])
        for image_id, dice, iou, hd95_value, asd_value in zip(
            dataset.ids, per_image["Dice"], per_image["IoU"],
            per_image["HD95"], per_image["ASD"],
        ):
            writer.writerow([image_id, f"{dice:.4f}", f"{iou:.4f}",
                             "" if np.isnan(hd95_value) else f"{hd95_value:.4f}",
                             "" if np.isnan(asd_value) else f"{asd_value:.4f}"])

    print(f"\n  metrics saved to {json_path}")
    print(f"  per-image saved to {csv_path}")

if __name__ == "__main__":
    main()
