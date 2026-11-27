from __future__ import annotations

import argparse
import os
from typing import List

import cv2
import numpy as np
import torch

from evaluate import load_model
from losses import uncertainty

IMAGE_SUFFIXES = (".png", ".PNG", ".jpg", ".JPG", ".jpeg", ".bmp", ".tif", ".tiff")

def collect_inputs(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        files = sorted(
            os.path.join(path, name)
            for name in os.listdir(path)
            if os.path.splitext(name)[1] in IMAGE_SUFFIXES
        )
        if not files:
            raise FileNotFoundError(f"no images found in {path}")
        return files
    raise FileNotFoundError(f"input not found: {path}")

def load_image(path: str, img_size: int):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    original = rgb.astype(np.uint8)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    array = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(0)
    return tensor, original

def save_colormap(array: np.ndarray, path: str) -> None:
    scaled = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(scaled, cv2.COLORMAP_JET))

def main() -> None:
    parser = argparse.ArgumentParser(description="D2EUNet inference.")
    # CHANGE ME: your own trained checkpoint
    parser.add_argument("--ckpt", default='E:/Users/whx/pycharm/workplace/DGAUNet-change/D2EUNet/runs/ddti_20261124-141534/best.pth')
    # CHANGE ME: an image file or a folder of images
    parser.add_argument("--input", default='E:/Users/whx/data/DDTI/p_image')
    parser.add_argument("--out-dir", default="predictions")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overlay", action="store_true", help="also write mask overlays")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.ckpt, device, num_classes=args.num_classes)
    num_classes = model.decoder.num_classes
    os.makedirs(args.out_dir, exist_ok=True)

    files = collect_inputs(args.input)
    print(f"[predict] {len(files)} image(s), saving to {args.out_dir}")

    for path in files:
        image_id = os.path.splitext(os.path.basename(path))[0]
        tensor, original = load_image(path, args.img_size)
        tensor = tensor.to(device)
        height, width = original.shape[:2]

        with torch.no_grad():
            seg, evidence = model.val(tensor)
            prob = torch.sigmoid(seg)[0, 0].cpu().numpy()
            evidence_np = evidence[0].cpu().numpy()
            uncertainty_map = uncertainty(evidence, num_classes)[0][0, 0].cpu().numpy()

        prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
        uncertainty_map = cv2.resize(uncertainty_map, (width, height),
                                     interpolation=cv2.INTER_LINEAR)
        mask = (prob > args.threshold).astype(np.uint8) * 255

        cv2.imwrite(os.path.join(args.out_dir, f"{image_id}_mask.png"), mask)
        cv2.imwrite(os.path.join(args.out_dir, f"{image_id}_prob.png"),
                    (prob * 255.0).clip(0, 255).astype(np.uint8))
        save_colormap(uncertainty_map, os.path.join(args.out_dir, f"{image_id}_uncertainty.png"))
        np.savez_compressed(
            os.path.join(args.out_dir, f"{image_id}.npz"),
            prob=prob.astype(np.float32),
            uncertainty=uncertainty_map.astype(np.float32),
            evidence=evidence_np.astype(np.float32),
        )

        if args.overlay:
            overlay = original.astype(np.float32).copy()
            overlay[mask > 0] = 0.5 * overlay[mask > 0] + 0.5 * np.array([255, 0, 0])
            cv2.imwrite(os.path.join(args.out_dir, f"{image_id}_overlay.png"),
                        cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

        print(f"  {image_id}: mean prob {prob.mean():.4f}, mean uncertainty "
              f"{uncertainty_map.mean():.4f}, foreground {float(mask.mean() / 255.0):.4f}")

    print("[predict] done.")

if __name__ == "__main__":
    main()
