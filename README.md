# CGSR-DBSwinNet — model code

This repository contains the **model architecture** for CGSR-DBSwinNet, a dual-branch Swin--CNN network for skin lesion segmentation, plus generic training and testing scripts. The encoder combines hierarchical Swin features with CNN features at four stages. The decoder contains context-guided skip refinement with spatial--channel recalibration and an ASPP-MSA bottleneck.

## Contents

- `models/encoder.py`: Swin encoder, CNN branch, and fusion blocks.
- `models/model.py`: skip refinement, bottleneck, decoder, and complete network.
- `data.py`: loader for prepared image and binary-mask NumPy arrays.
- `train.py`: generic training script.
- `test.py`: generic checkpoint evaluation script.
- `requirements.txt`: Python dependencies needed for the model and scripts.

This release does not include the exact paper-specific experimental pipeline, dataset splits, datasets, or trained checkpoints. The example below runs with randomly initialized weights and **does not reproduce the paper's segmentation results**. The generic train and test scripts can be used with your own prepared arrays; their default settings are not the paper's exact protocol.

## Install

Create a Python environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

The architecture export was checked locally with Python 3.12, PyTorch 2.11.0, timm 0.9.2, and NumPy 2.4.4. Install a PyTorch build suitable for your machine.

## Instantiate the model

Run from the repository root:

```python
import torch
from models import SwinTinyUPerNet

model = SwinTinyUPerNet(
    num_classes=1,
    pretrained_path=None,
    use_cnn_branch=True,
    cnn_fuse_stages=4,
).eval()

with torch.no_grad():
    x = torch.randn(1, 3, 224, 224)
    logits = model(x)
print(logits.shape)  # torch.Size([1, 1, 224, 224])
```

`logits` contains one unnormalized segmentation logit per pixel. No segmentation quality is expected before training. If you supply a compatible Swin-Tiny pretrained checkpoint through `pretrained_path`, that initializes the encoder only; it is not a trained CGSR-DBSwinNet segmentation checkpoint.

## Train and test on prepared arrays

Provide separate NumPy files for images (`N,H,W,3` or `N,3,H,W`) and binary masks (`N,H,W`). Images are converted to `[0,1]` if their values exceed 1; masks are binarized at zero. Both are resized to the requested image size. Prepare your own train, validation, and test files before running the commands below.

```bash
python train.py \
  --train-images /path/to/train_images.npy --train-masks /path/to/train_masks.npy \
  --val-images /path/to/val_images.npy --val-masks /path/to/val_masks.npy \
  --output /path/to/checkpoint.pth

python test.py \
  --images /path/to/test_images.npy --masks /path/to/test_masks.npy \
  --checkpoint /path/to/checkpoint.pth
```

`train.py` uses BCE and Dice loss, prints validation scores for each epoch, and saves the checkpoint with the best validation Dice. `test.py` reports the mean per-image Dice and IoU at a 0.5 probability threshold. These scripts are standalone examples and do not claim to regenerate the published tables.

## Source

These files were extracted from the project's F4 notebook architecture and `CustomSwinEncoder_CNN.py`, with the machine-specific default checkpoint path removed. The Swin encoder implementation is adapted from the Swin Transformer design. If you use this architecture in research, please cite the associated CGSR-DBSwinNet paper and the original Swin Transformer work.
