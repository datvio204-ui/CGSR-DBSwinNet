import argparse

import torch
from torch.utils.data import DataLoader

from data import SegmentationArrays
from models import SwinTinyUPerNet
from train import dice_iou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="Input images .npy")
    parser.add_argument("--masks", required=True, help="Binary masks .npy")
    parser.add_argument("--checkpoint", required=True, help="Model state_dict .pth")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SegmentationArrays(args.images, args.masks, args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model = SwinTinyUPerNet(pretrained_path=None, cnn_fuse_stages=4).to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    total_dice = total_iou = 0.0
    count = 0
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            dice, iou = dice_iou(logits, masks.to(device))
            total_dice += dice.sum().item()
            total_iou += iou.sum().item()
            count += images.shape[0]
    if count == 0:
        raise ValueError("The dataset is empty")
    print(f"images={count}  Dice={100 * total_dice / count:.2f}%  IoU={100 * total_iou / count:.2f}%")


if __name__ == "__main__":
    main()
