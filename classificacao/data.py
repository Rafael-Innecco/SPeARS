"""PA-100K dataset, augmentation, and DataLoader construction."""

import cv2 as cv
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms.v2 as v2

from pa100k.util import load_pa100k

# Worker→main tensor IPC via file_descriptor fails on Python 3.14 + PyTorch 2.11
# (forkserver start method): _new_shared_fd_cpu hits EINVAL on ftruncate. Use
# file_system instead.
mp.set_sharing_strategy("file_system")


def make_augment(num_ops, magnitude):
    """Train-time augmentation for uint8 (C, H, W) images."""
    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandAugment(num_ops=num_ops, magnitude=magnitude),
    ])


class PA100KDataset(Dataset):
    def __init__(self, dataset, augment=None, transform=None):
        self.dataset = dataset.reset_index(drop=True)
        self.augment = augment
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        row = self.dataset.iloc[idx]

        arr = np.frombuffer(row["image"]["bytes"], dtype=np.uint8)
        image = cv.imdecode(arr, cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1)

        label = int(row["AgeOver60"])

        if self.augment is not None:
            image = self.augment(image)

        image = image.float() / 255.0

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def make_splits(data_root):
    """The original PA-100K train/val/test splits, with every sample kept."""
    splits = load_pa100k(data_root)

    dfs = []
    for s in ("train", "val", "test"):
        df = splits[s]
        labels = df["AgeOver60"].to_numpy().astype(int)
        counts = np.bincount(labels, minlength=2)
        print(f"{s}: {counts[0]} neg | {counts[1]} pos")
        dfs.append(df)

    return tuple(dfs)


def stratified_sample(df, frac, seed):
    """Subsample df while keeping its AgeOver60 positive rate intact."""
    return (
        df.groupby("AgeOver60", group_keys=False)
        .sample(frac=frac, random_state=seed)
        .reset_index(drop=True)
    )


def make_class_balanced_sampler(df, seed):
    """Oversample AgeOver60 so each draw is class-balanced in expectation."""
    labels = df["AgeOver60"].to_numpy().astype(int)
    counts = np.bincount(labels, minlength=2)
    weights = torch.as_tensor((1.0 / counts)[labels], dtype=torch.double)
    return WeightedRandomSampler(
        weights, num_samples=len(labels), replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def make_loaders(train_df, val_df, test_df, transform, batch_size, num_workers, seed,
                 num_ops, magnitude):
    train_dataset = PA100KDataset(
        train_df, augment=make_augment(num_ops, magnitude), transform=transform,
    )
    val_dataset = PA100KDataset(val_df, transform=transform)
    test_dataset = PA100KDataset(test_df, transform=transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, num_workers=num_workers,
        sampler=make_class_balanced_sampler(train_df, seed),
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
