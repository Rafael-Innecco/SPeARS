"""Evaluate a saved encoder checkpoint on the val or test split.

Run from the classificacao/ directory:
    python eval_encoder.py --checkpoint checkpoints/model.pt
    python eval_encoder.py --checkpoint checkpoints/model.pt --device mps
"""


import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm

from data import make_balanced_splits, make_loaders
from model import build_model
from mobilevit import build_mobilevit_encoder

from sklearn.manifold import TSNE

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(explicit=None):
    """CUDA > Apple Silicon MPS > CPU, unless an explicit device is requested."""
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def build_tsne(embeddings, labels, device, out_file="tsne.png"):
    embs = torch.vstack(embeddings)
    labs = torch.cat(labels).flatten()
    tsne = TSNE(n_components=2, perplexity=20, random_state=66)

    print(embs.shape)
    print(labs.shape)

    tsne_visualization = tsne.fit_transform(embs)

    unique_labels = torch.unique(labs).cpu()
    classes = len(unique_labels)
    _labels = labs.cpu()
    color = iter(plt.cm.rainbow(np.linspace(0, 1, classes)))
    for l in unique_labels:
        c = next(color)
        plt.scatter(tsne_visualization[_labels == l.item(), 0], tsne_visualization[_labels == l.item(), 1], c=c)

    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.title('t-SNE Visualization')

    x_lim = plt.xlim()
    y_lim = plt.ylim()

    plt.savefig(out_file)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, choices=[None, "cuda", "mps", "cpu"])
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_hp = ckpt.get("hyperparams") or {}

    model, preprocess = build_mobilevit_encoder(device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"loaded {args.checkpoint} (arch={ckpt.get('arch')})")

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
    train_loader, val_loader, test_loader = make_loaders(
        train_df, val_df, test_df, preprocess,
        args.batch_size, args.num_workers, args.seed,
    )

    train_embeddings = []
    train_labels = []

    for images, labels in tqdm(train_loader):
        with torch.no_grad():
            train_embeddings.append(model(images.to(device)).cpu())
            train_labels.append(labels)

    val_embeddings = []
    val_labels = []
    for images, labels in tqdm(val_loader):
        with torch.no_grad():
            val_embeddings.append(model(images.to(device)).cpu())
            val_labels.append(labels)

    test_embeddings = []
    test_labels = []
    for images, labels in tqdm(test_loader):
        with torch.no_grad():
            test_embeddings.append(model(images.to(device)).cpu())
            test_labels.append(labels)
    
    build_tsne(train_embeddings, train_labels, device, out_file="train_tsne_eval.png")
    build_tsne(val_embeddings, val_labels, device, out_file="val_tsne_eval.png")
    build_tsne(test_embeddings, test_labels, device, out_file="test_tsne_eval.png")

if __name__ == "__main__":
    main()