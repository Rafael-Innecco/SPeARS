"""PA-100K dataset, augmentation, and DataLoader construction."""

import cv2 as cv
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset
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

        label = int(row["AgeOver60"])

        # Augmentations run on the [0, 1] image; the transform then resizes to
        # 256x128 and normalizes (same for train and eval).
        if self.augment:
            image = self._augment(image)

        if self.transform is not None:
            image = self.transform(image)
        return image, label
    
    def get_random_positive(self,label):
        # To get random positive, we can't find one in the batch
        pos_idx = np.where(self.dataset["AgeOver60"] == label)[0]
        idx = torch.randint(0,len(pos_idx),(1,)).item()
        idx = pos_idx[idx]
        row = self.dataset.iloc[idx]
        arr = np.frombuffer(row["image"]["bytes"], dtype=np.uint8)
        image = cv.imdecode(arr, cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if self.transform is not None:
            image = self.transform(image)
        return image

    def get_random_negative(self,label):
        # For random negative if there are no hard negatives in the batch
        neg_idx = np.where(self.dataset["AgeOver60"] != label)[0]
        idx = torch.randint(0,len(neg_idx),(1,)).item()
        idx = neg_idx[idx]
        row = self.dataset.iloc[idx]
        arr = np.frombuffer(row["image"]["bytes"], dtype=np.uint8)
        image = cv.imdecode(arr, cv.IMREAD_COLOR)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if self.transform is not None:
            image = self.transform(image)
        return image


def make_balanced_splits(data_root, seed):
    """Re-split PA-100K with equal AgeOver60 0/1 counts, preserving the original split ratios."""
    splits = load_pa100k(data_root)
    train_set, val_set, test_set = splits["train"], splits["val"], splits["test"]

    all_splits = pd.concat([train_set, val_set, test_set], ignore_index=True)
    over60 = all_splits[all_splits["AgeOver60"] == 1]
    under60 = all_splits[all_splits["AgeOver60"] == 0].sample(
        n=len(over60), random_state=seed
    )

    balanced = pd.concat([over60, under60], ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=seed).reset_index(drop=True)

    train_frac = len(train_set) / len(all_splits)
    val_frac = len(val_set) / len(all_splits)
    n = len(balanced)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))

    return (
        balanced.iloc[:n_train].reset_index(drop=True),
        balanced.iloc[n_train:n_train + n_val].reset_index(drop=True),
        balanced.iloc[n_train + n_val:].reset_index(drop=True),
    )


def make_loaders(train_df, val_df, test_df, transform, batch_size, num_workers, seed):
    # PCA color stats come from the train split only, computed once up front.
    pca_eigvals, pca_eigvecs = compute_pca_color(train_df, seed=seed)
    train_dataset = PA100KDataset(
        train_df, augment=True, transform=transform, seed=seed,
        pca_eigvals=pca_eigvals, pca_eigvecs=pca_eigvecs,
    )
    val_dataset = PA100KDataset(val_df, augment=False, transform=transform, seed=seed)
    test_dataset = PA100KDataset(test_df, augment=False, transform=transform, seed=seed)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
