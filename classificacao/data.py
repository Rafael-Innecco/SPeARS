"""PA-100K dataset, augmentation, and DataLoader construction."""

import math

import cv2 as cv
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset

from pa100k.util import load_pa100k

# Worker→main tensor IPC via file_descriptor fails on Python 3.14 + PyTorch 2.11
# (forkserver start method): _new_shared_fd_cpu hits EINVAL on ftruncate. Use
# file_system instead.
mp.set_sharing_strategy("file_system")


def get_image_crops(image):
    crop_size = image.shape[2]
    crop_spacing = (image.shape[1] - crop_size) // 2
    return [
        image[:, s * crop_spacing:(s * crop_spacing + crop_size), :]
        for s in range(3)
    ]


class PA100KDataset(Dataset):
    def __init__(self, dataset, augment=False, transform=None, seed=42):
        self.dataset = dataset.reset_index(drop=True)
        self.augment = augment
        self.transform = transform
        # Per-instance generator so flips are deterministic regardless of global RNG state.
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        row = self.dataset.iloc[idx]

        arr = np.frombuffer(row["image"]["bytes"], dtype=np.uint8)
        image = cv.imdecode(arr, cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        label = int(row["AgeOver60"])
        crops = get_image_crops(image)

        if self.augment:
            if torch.rand(1, generator=self.rng).item() > 0.5:
                image = torch.flip(image, dims=[2])
            crop_idx = math.floor(torch.rand(1, generator=self.rng).item() * 3)
            image = get_image_crops(image)[crop_idx]
            if self.transform is not None:
                image = self.transform(image)
            return image, label

        if self.transform is not None:
            crops = [self.transform(crop) for crop in crops]
        return np.array(crops), label


def make_splits(data_root, seed):
    """Load PA-100K's original train/val/test splits as-is (class-imbalanced).

    `seed` is accepted for signature parity with the loaders but unused — the
    splits come straight from the dataset, so there's nothing random to seed.
    """
    splits = load_pa100k(data_root)
    return (
        splits["train"].reset_index(drop=True),
        splits["val"].reset_index(drop=True),
        splits["test"].reset_index(drop=True),
    )


def class_weights(train_df, num_classes):
    """Inverse-frequency weights for a weighted CrossEntropyLoss.

    weight[c] = N / (num_classes * count[c]), so rarer classes get up-weighted
    and the weights average to 1.
    """
    counts = train_df["AgeOver60"].value_counts()
    total = len(train_df)
    weights = [total / (num_classes * counts.get(c, 1)) for c in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def make_loaders(train_df, val_df, test_df, transform, batch_size, num_workers, seed):
    train_dataset = PA100KDataset(train_df, augment=True, transform=transform, seed=seed)
    val_dataset = PA100KDataset(val_df, augment=False, transform=transform, seed=seed)
    test_dataset = PA100KDataset(test_df, augment=False, transform=transform, seed=seed)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
