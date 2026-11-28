import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class SegmentationArrays(Dataset):
    """Images: N,H,W,3 or N,3,H,W. Masks: N,H,W or N,H,W,1."""

    def __init__(self, images_path, masks_path, image_size=224):
        self.images = np.load(images_path, mmap_mode="r", allow_pickle=False)
        self.masks = np.load(masks_path, mmap_mode="r", allow_pickle=False)
        if len(self.images) != len(self.masks):
            raise ValueError("Image and mask arrays must have the same length")
        self.image_size = image_size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = np.array(self.images[index], dtype=np.float32, copy=True)
        mask = np.array(self.masks[index], dtype=np.float32, copy=True)

        if image.ndim != 3:
            raise ValueError(f"Expected a 3D RGB image, got {image.shape}")
        if image.shape[-1] == 3:
            image = np.moveaxis(image, -1, 0)
        elif image.shape[0] != 3:
            raise ValueError(f"Expected three image channels, got {image.shape}")
        image = torch.from_numpy(np.ascontiguousarray(image))
        if image.max() > 1:
            image = image / 255.0

        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[..., 0]
        elif mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim != 2:
            raise ValueError(f"Expected a 2D binary mask, got {mask.shape}")
        mask = torch.from_numpy(np.ascontiguousarray(mask))[None]
        mask = (mask > 0).float()

        size = (self.image_size, self.image_size)
        image = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
        mask = F.interpolate(mask[None], size=size, mode="nearest")[0]
        return image, mask
