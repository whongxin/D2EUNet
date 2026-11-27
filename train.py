from __future__ import annotations

import argparse
import os
import random
import time
from typing import Dict

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from data import DATASETS, build_dataset
from losses import BCEDiceLoss, evidential_loss
from metrics import binary_iou, compute_metrics
from model import D2EUNet

def seed_everything(seed: int = 41) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)

def _fmt_time(seconds) -> str:
    seconds = int(max(seconds, 0))
    if seconds >= 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds}s"

class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train D2EUNet.")
    # ddti / isic2018 / gcps
    parser.add_argument("--dataset", choices=DATASETS, default="isic2018")
    # CHANGE ME: point this to your own dataset folder before running,
    # e.g. 'E:/data/DDTI' or 'E:/data/ISIC-2018'
    parser.add_argument("--data-root", default='E:/Users/whx/data/ISIC-2018')
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--poly-power", type=float, default=0.9)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--beta0", type=float, default=0.5)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default=None,
                        help="run directory; defaults to runs/<dataset>_<timestamp>")
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--split-file", default=None,
                        help="explicit JSON split, overrides the dataset protocol")
    parser.add_argument("--splits-dir", default=None,
                        help="where the resolved split JSON lives (default: ./splits)")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="limit optimizer steps per epoch (0 = no limit, for smoke tests)")
    parser.add_argument("--no-progress", action="store_true",
                        help="do not draw the in-place progress bar")
    return parser.parse_args()

def train_one_epoch(model, loader, optimizers, criterion, epoch, args, device):
    model.train()
    meter: Dict[str, AverageMeter] = {
        key: AverageMeter()
        for key in ("loss_left", "loss_right", "loss_seg_l", "loss_evi_l",
                    "loss_evi_r", "loss_guide", "iou_left")
    }
    beta = float(args.beta0 * np.exp(-(np.log(args.beta0) / args.epochs) * epoch))
    max_iterations = len(loader) * args.epochs
    iter_num = epoch * len(loader)
    opt_seg, opt_lab = optimizers
    total = min(len(loader), args.max_steps) if args.max_steps else len(loader)
    epoch_start = time.time()
    last_tick = 0.0

    for step, batch in enumerate(loader):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)

        right_input = torch.cat([image, torch.zeros_like(label)], dim=1)
        r_seg, r_evi, r_feat = model.get_R_out(right_input)
        loss_seg_r = criterion(r_seg, label)
        loss_evi_r = evidential_loss(r_evi, label, beta=beta, num_classes=args.num_classes)
        loss_right = loss_seg_r + loss_evi_r
        opt_lab.zero_grad(set_to_none=True)
        loss_right.backward()
        opt_lab.step()

        l_seg, l_evi, l_feat = model.get_L_out(image)
        loss_seg_l = criterion(l_seg, label)
        loss_evi_l = evidential_loss(l_evi, label, beta=beta, num_classes=args.num_classes)
        if l_feat.shape != r_feat.shape:
            raise RuntimeError(
                f"bottleneck feature mismatch: left {tuple(l_feat.shape)} vs "
                f"right {tuple(r_feat.shape)}"
            )
        loss_guide = torch.nn.functional.mse_loss(
            l_feat, r_feat.detach(), reduction="none").mean()
        loss_left = args.alpha * (loss_seg_l + loss_evi_l) + (1 - args.alpha) * loss_guide

        opt_seg.zero_grad(set_to_none=True)
        loss_left.backward()
        opt_seg.step()

        lr_now = args.lr * (1.0 - iter_num / max_iterations) ** args.poly_power
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = lr_now
        iter_num += 1

        with torch.no_grad():
            l_bin = (torch.sigmoid(l_seg) > 0.5).float().cpu().numpy()
            iou_left = binary_iou(l_bin, label.cpu().numpy())

        batch_size = image.size(0)
        meter["loss_left"].update(loss_left.item(), batch_size)
        meter["loss_right"].update(loss_right.item(), batch_size)
        meter["loss_seg_l"].update(loss_seg_l.item(), batch_size)
        meter["loss_evi_l"].update(loss_evi_l.item(), batch_size)
        meter["loss_evi_r"].update(loss_evi_r.item(), batch_size)
        meter["loss_guide"].update(loss_guide.item(), batch_size)
        meter["iou_left"].update(iou_left, batch_size)

        done = step + 1
        now = time.time()
        if not args.no_progress and (now - last_tick > 0.2 or done == total):
            last_tick = now
            filled = 20 * done // total
            bar = "=" * filled + " " * (20 - filled)
            spent = now - epoch_start
            remaining = spent / done * (total - done)
            print(f"\repoch {epoch + 1}/{args.epochs} [{bar}] {100 * done // total:3d}%"
                  f"  remaining {_fmt_time(remaining)}", end="", flush=True)

        if args.max_steps and (step + 1) >= args.max_steps:
            break

    return meter, beta

@torch.no_grad()
def validate(model, loader, device, spacing=(1.0, 1.0)) -> Dict[str, float]:
    model.eval()
    preds_bin, preds_prob, gts = [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].cpu().numpy()
        seg, _ = model.val(image)
        prob = torch.sigmoid(seg).cpu().numpy()
        preds_bin.append((prob > 0.5).astype(np.float32))
        preds_prob.append(prob)
        gts.append(label)
    return compute_metrics(preds_bin, preds_prob, gts, spacing=spacing)

def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    exp_name = args.exp_name or f"{args.dataset}_{stamp}"
    out_dir = args.out_dir or os.path.join("runs", exp_name)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "best.pth")

    train_set = build_dataset(args.dataset, args.data_root, "train", img_size=args.img_size,
                              seed=args.seed, split_file=args.split_file,
                              cache_dir=args.splits_dir)
    val_set = build_dataset(args.dataset, args.data_root, "val", img_size=args.img_size,
                            seed=args.seed, split_file=args.split_file,
                            cache_dir=args.splits_dir)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=(device.type == "cuda"),
                              drop_last=False)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.workers)
    print(f"[data] {args.dataset}: train {len(train_set)} | val {len(val_set)}")

    model = D2EUNet(img_ch=3, output_ch=1, num_classes=args.num_classes).to(device)
    left_params = (sum(p.numel() for p in model.encoder.parameters())
                   + sum(p.numel() for p in model.decoder.parameters()))
    print(f"[train] parameters: total {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M | "
          f"encoder {sum(p.numel() for p in model.encoder.parameters()) / 1e6:.2f} M | "
          f"encoder_label {sum(p.numel() for p in model.encoder_label.parameters()) / 1e6:.2f} M | "
          f"decoder {sum(p.numel() for p in model.decoder.parameters()) / 1e6:.2f} M | "
          f"inference {left_params / 1e6:.2f} M")

    criterion = BCEDiceLoss().to(device)
    optimizers = (
        optim.SGD(list(model.encoder.parameters()) + list(model.decoder.parameters()),
                  lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay),
        optim.SGD(model.encoder_label.parameters(),
                  lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay),
    )

    start_epoch = 0
    best_iou = -1.0
    best_dice = 0.0
    best_epoch = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        for optimizer, key in zip(optimizers, ("optimizer_seg", "optimizer_label")):
            if key in state and state[key] is not None:
                optimizer.load_state_dict(state[key])
        start_epoch = int(state.get("epoch", -1)) + 1
        best_iou = float(state.get("best_iou", 0.0))
        best_dice = float(state.get("best_dice", 0.0))
        best_epoch = int(state.get("best_epoch", start_epoch))
        print(f"[train] resumed from {args.resume} at epoch {start_epoch} "
              f"(best IoU {best_iou:.2f})")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        meter, beta = train_one_epoch(model, train_loader, optimizers, criterion,
                                      epoch, args, device)
        if not args.no_progress:
            print("\r" + " " * 72 + "\r", end="")
        val = validate(model, val_loader, device)
        elapsed = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs}  Dice {val['Dice']:.2f}  "
              f"IoU {val['IoU']:.2f}  ({elapsed:.0f}s)")

        if val["IoU"] > best_iou:
            best_iou = val["IoU"]
            best_dice = val["Dice"]
            best_epoch = epoch + 1
            torch.save({
                "model": model.state_dict(),
                "optimizer_seg": optimizers[0].state_dict(),
                "optimizer_label": optimizers[1].state_dict(),
                "epoch": epoch,
                "best_iou": best_iou,
                "best_dice": best_dice,
                "best_epoch": best_epoch,
                "args": vars(args),
            }, ckpt_path)

    print(f"best epoch {best_epoch}  Dice {best_dice:.2f}  IoU {best_iou:.2f}")
    print(f"weights {ckpt_path}")

if __name__ == "__main__":
    main()
