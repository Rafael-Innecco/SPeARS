"""PA-100K dataset, augmentation, and DataLoader construction."""

import cv2 as cv
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from pa100k.util import load_pa100k

# Worker→main tensor IPC via file_descriptor fails on Python 3.14 + PyTorch 2.11
# (forkserver start method): _new_shared_fd_cpu hits EINVAL on ftruncate. Use
# file_system instead.
mp.set_sharing_strategy("file_system")

MAX_ROTATION = 4.0  # degrees; random rotation is in [-MAX_ROTATION, +MAX_ROTATION]
PCA_STD = 0.1       # std of the Gaussian scaling the PCA color shift (AlexNet uses 0.1)


def compute_pca_color(df, max_images=500, px_per_image=2000, seed=42):
    """AlexNet 'fancy PCA': eigen-decompose the 3x3 RGB covariance over the train
    set. Returns (eigvals, eigvecs) as float tensors on the [0, 1] pixel scale,
    with eigvecs holding the eigenvectors as columns."""
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(df), size=min(max_images, len(df)), replace=False)
    pixels = []
    for i in idxs:
        arr = np.frombuffer(df.iloc[i]["image"]["bytes"], dtype=np.uint8)
        img = cv.cvtColor(cv.imdecode(arr, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
        flat = img.reshape(-1, 3).astype(np.float32) / 255.0
        sel = rng.choice(flat.shape[0], size=min(px_per_image, flat.shape[0]), replace=False)
        pixels.append(flat[sel])
    pixels = np.concatenate(pixels, axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(pixels, rowvar=False))
    return (
        torch.tensor(eigvals, dtype=torch.float32),
        torch.tensor(eigvecs, dtype=torch.float32),
    )


class PA100KDataset(Dataset):
    def __init__(self, dataset, augment=False, transform=None, seed=42,
                 pca_eigvals=None, pca_eigvecs=None):
        self.dataset = dataset.reset_index(drop=True)
        self.augment = augment
        self.transform = transform
        self.pca_eigvals = pca_eigvals
        self.pca_eigvecs = pca_eigvecs
        # Per-instance generator so augmentations are deterministic regardless of global RNG state.
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.dataset)

    def _augment(self, image):
        # Horizontal flip.
        if torch.rand(1, generator=self.rng).item() > 0.5:
            image = torch.flip(image, dims=[2])

        # Random rotation in [-MAX_ROTATION, +MAX_ROTATION] degrees.
        angle = (torch.rand(1, generator=self.rng).item() * 2 - 1) * MAX_ROTATION
        image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)

        # AlexNet PCA color shift: one alpha per principal component, redrawn each
        # time the image is used; add sum_i eigvec_i * (alpha_i * eigval_i) per channel.
        if self.pca_eigvals is not None:
            alpha = torch.randn(3, generator=self.rng) * PCA_STD
            delta = self.pca_eigvecs @ (alpha * self.pca_eigvals)
            image = (image + delta[:, None, None]).clamp(0.0, 1.0)

        return image

    def __getitem__(self, idx):
        row = self.dataset.iloc[idx]

        arr = np.frombuffer(row["image"]["bytes"], dtype=np.uint8)
        image = cv.imdecode(arr, cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        label = torch.tensor([int(row["AgeOver60"]), int(row["Female"])])

        # Augmentations run on the [0, 1] image; the transform then resizes to
        # 256x128 and normalizes (same for train and eval).
        if self.augment:
            image = self._augment(image)

        if self.transform is not None:
            image = self.transform(image)
        return image, label


def make_splits(data_root, seed):
    """Re-split PA-100K with equal AgeOver60 0/1 counts, preserving the original split ratios."""
    splits = load_pa100k(data_root)
    return splits["train"], splits["val"], splits["test"]


def sanity_subset(train_df, seed, frac=0.001, min_positives=20):
    subset = train_df.sample(frac=frac, random_state=seed)
    missing = min_positives - int(subset["AgeOver60"].sum())
    if missing > 0:
        positives = train_df[train_df["AgeOver60"] == 1]
        remaining = positives[~positives.index.isin(subset.index)]
        if len(remaining):
            subset = pd.concat(
                [subset, remaining.sample(n=min(missing, len(remaining)), random_state=seed)]
            )
    return subset.reset_index(drop=True)


def make_age_sampler(train_df, seed):
    age = train_df["AgeOver60"].values.astype(int)
    n_pos = int((age == 1).sum())
    n_neg = len(age) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    weights = np.where(age == 1, 1.0 / n_pos, 1.0 / n_neg)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(age),
        replacement=True,
        generator=generator,
    )


def make_loaders(train_df, val_df, test_df, transform, batch_size, num_workers, seed,
                 balance_age=True):
    # PCA color stats come from the train split only, computed once up front.
    pca_eigvals, pca_eigvecs = compute_pca_color(train_df, seed=seed)
    train_dataset = PA100KDataset(
        train_df, augment=True, transform=transform, seed=seed,
        pca_eigvals=pca_eigvals, pca_eigvecs=pca_eigvecs,
    )
    val_dataset = PA100KDataset(val_df, augment=False, transform=transform, seed=seed)
    test_dataset = PA100KDataset(test_df, augment=False, transform=transform, seed=seed)

    sampler = make_age_sampler(train_df, seed) if balance_age else None
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, num_workers=num_workers,
        sampler=sampler, shuffle=(sampler is None),
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
