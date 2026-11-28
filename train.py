import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import SegmentationArrays
from models import SwinTinyUPerNet


def dice_iou(logits, target):
    pred = (torch.sigmoid(logits) >= 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    pred_pixels = pred.sum(dim=(1, 2, 3))
    target_pixels = target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + 1e-6) / (pred_pixels + target_pixels + 1e-6)
    iou = (intersection + 1e-6) / (pred_pixels + target_pixels - intersection + 1e-6)
    return dice, iou


def loss_fn(logits, target):
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denom = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice_loss = 1 - ((2 * intersection + 1) / (denom + 1)).mean()
    return 0.4 * F.binary_cross_entropy_with_logits(logits, target) + 0.6 * dice_loss


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(3, dtype=np.float64)
    count = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, masks)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            dice, iou = dice_iou(logits, masks)
        batch = images.shape[0]
        totals += [loss.item() * batch, dice.sum().item(), iou.sum().item()]
        count += batch
    if count == 0:
        raise ValueError("The dataset is empty")
    return totals / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-images", "train-masks", "val-images", "val-masks"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--output", required=True, help="Destination .pth file")
    parser.add_argument("--swin-pretrained", default=None, help="Optional compatible Swin-Tiny checkpoint")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs, batch-size and image-size must be positive (image-size >= 32)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data = SegmentationArrays(args.train_images, args.train_masks, args.image_size)
    val_data = SegmentationArrays(args.val_images, args.val_masks, args.image_size)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model = SwinTinyUPerNet(pretrained_path=args.swin_pretrained, cnn_fuse_stages=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_dice, stale_epochs = float("-inf"), 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_dice, _ = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_dice, val_iou = run_epoch(model, val_loader, device)
        print(f"epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f} "
              f"train_dice={train_dice:.4f}  val_loss={val_loss:.4f} "
              f"val_dice={val_dice:.4f}  val_iou={val_iou:.4f}", flush=True)
        if val_dice > best_dice:
            best_dice, stale_epochs = val_dice, 0
            torch.save(model.state_dict(), output)
            print(f"saved {output}", flush=True)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("early stopping", flush=True)
                break


if __name__ == "__main__":
    main()
