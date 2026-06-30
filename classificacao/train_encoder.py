"""Train the PA-100K AgeOver60 classifier.

Run from the classificacao/ directory:
    python train.py
    python train.py --sanity                  # overfit on 1% to verify the pipeline
    python train.py --epochs 20 --lr 5e-4 --output checkpoints/run42.pt
    python train.py --device mps              # force Apple Silicon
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

def get_semihard_triplet_embeddings(batch,labels,model,dataset,device,margin):
    embeddings = model(batch.to(device))

    #Find the furthest positive for each sample
    triplets = torch.zeros(embeddings.shape[0],3,embeddings.shape[1]).to(device)

    for i in range(embeddings.shape[0]):
        label = labels[i].item()
        sample = embeddings[i]
        rel = embeddings[labels==label]
        pdist = 0
        max_d_positive = None
        triplets[i,0]=sample #the anchor
        #Look for a positive that is furthest from the anchor
        for positive in rel:
            d = torch.dist(sample,positive)
            if d > pdist:
                max_d_positive=positive
                pdist = d
        if max_d_positive is None:
            # find a random positive if no positive meeting the criteria is found
            im= dataset.get_random_positive(label)
            embed = model(im.unsqueeze(0).to(device))
            max_d_positive = embed
        if max_d_positive is None:
            raise ValueError("No positives found.")
        triplets[i,1]=max_d_positive #the positive

        #Find semi-hard negative for each sample
        rel = embeddings[labels!=label]
        rel_label = labels[labels!=label]
        n_dist = 10000
        min_d_margin = None
        min_d_negative = None
        for j,negative in enumerate(rel):
            d=torch.dist(sample,negative)
            if d<n_dist:
                if pdist<d<pdist+margin:
                    min_d_negative=negative 
                    n_dist = d
                    min_d_margin=margin
        n_dist = 1000
        if min_d_negative is None:
            #If no semi-hard negative is found,go for hard negative (closer than the positive)
            for j,negative in enumerate(rel):
                d=torch.dist(sample,negative)
                if d<n_dist:
                    min_d_negative=negative
                    n_dist = d
                    min_d_margin=margin
        if min_d_negative is None:
            #if no hard negatives are found get, like, any negative?
            im= dataset.get_random_negative(label)
            embed = model(im.unsqueeze(0).to(device))
            min_d_negative = embed
        if min_d_negative is None:
            raise ValueError("No negatives found.")
        triplets[i,2]=min_d_negative #the negative
    
    return triplets

def get_pairs_distances(model, loader, device):
    with torch.no_grad():
        for val_ims,val_labels in loader:
            embeddings = model(val_ims.to(device))
            sim = torch.cdist(embeddings,embeddings)
            sim = sim.mean()
        return sim

def train_one_epoch(loader, model, optimizer, margin, device):
    model.train(True)
    running_loss = 0.0
    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        triplets = get_semihard_triplet_embeddings(images, labels, model, loader.dataset, device=device, margin=margin)
        anchor, positive, negative = triplets[:,0],triplets[:,1],triplets[:,2]
        # Considers the diference in distance from anchor to positive and negative examples
        l2_diff = ((anchor-positive)**2).sum(dim=1) - ((anchor-negative)**2).sum(dim=1)
        triplet_loss = torch.maximum((l2_diff+margin).mean(), torch.tensor(0))
        triplet_loss.backward()
        optimizer.step()
        running_loss += triplet_loss.item()
    return running_loss


@torch.no_grad()
def collect_scores(loader, model, criterion, device):
    """Run the model over a loader without thresholding. Returns (probs, labels,
    loss) where probs[i] is the softmax probability of class 1 (AgeOver60)."""
    model.train(False)
    all_probs = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0
    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images).logits
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        total_samples += labels.size(0)
        all_probs.append(torch.softmax(outputs, dim=1)[:, 1].cpu())
        all_labels.append(labels.cpu())
    return (
        torch.cat(all_probs).numpy(),
        torch.cat(all_labels).numpy(),
        total_loss / total_samples,
    )


def metrics_from_scores(probs, labels, loss, threshold=0.5, positive_class=1):
    """Threshold class-1 probabilities into the same metric dict evaluate() returns."""
    preds = (probs >= threshold).astype(int)
    pos = labels == positive_class
    pred_pos = preds == positive_class
    tp = int((pred_pos & pos).sum())
    fp = int((pred_pos & ~pos).sum())
    fn = int((~pred_pos & pos).sum())
    tn = int((~pred_pos & ~pos).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "loss": loss,
        "acc": (preds == labels).mean().item(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": len(labels),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


@torch.no_grad()
def evaluate(loader, model, criterion, device, positive_class=1):
    """Validation. Returns a dict with loss, acc, and precision/recall/f1
    for `positive_class` (default AgeOver60 == 1)."""
    model.train(False)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    tp = fp = fn = tn = 0
    for images, labels in tqdm(loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images).logits
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        pos = (labels == positive_class)
        pred_pos = (preds == positive_class)
        tp += (pred_pos & pos).sum().item()
        fp += (pred_pos & ~pos).sum().item()
        fn += (~pred_pos & pos).sum().item()
        tn += (~pred_pos & ~pos).sum().item()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": total_samples,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def fmt_metrics(m, label):
    return (
        f"{label} loss {m['loss']:.4f} acc {m['acc']:.4f} "
        f"prec {m['precision']:.4f} rec {m['recall']:.4f} f1 {m['f1']:.4f}"
    )

def build_tsne(model, loader, device, out_file="tsne.png"):
    embs =[]
    labs = []
    for b,l in loader:
        with torch.no_grad():
            embs.append(model(b.to(device)).cpu())
            labs.append(l)

    embs = torch.vstack(embs)
    labs = torch.cat(labs).flatten()
    tsne = TSNE(n_components=2, perplexity=20, random_state=66)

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
    p.add_argument("--data-root", default="pa100k/")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None,
                   choices=[None, "cuda", "mps", "cpu"],
                   help="Force a device. Default: cuda > mps > cpu, auto-detected.")
    p.add_argument("--output", default="checkpoints/encoder_model.pt")
    p.add_argument("--resume", default=None,
                   help="Path to a saved checkpoint to use as starting weights.")
    p.add_argument("--sanity", action="store_true",
                   help="Overfit on 1%% of the train set to verify the pipeline.")
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}")

    train_df, val_df, test_df = make_balanced_splits(args.data_root, args.seed)
    print(f"splits: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    model, preprocess = build_mobilevit_encoder(device)

    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["state_dict"])
        print(f"resuming from {args.resume} (arch={resume_ckpt.get('arch')})")
    else:
        # initialize values
        model.mobilevit.from_pretrained("apple/mobilevitv2-1.0-imagenet1k-256")
        print("Initialzing from pretrained")

    if args.sanity:
        train_df = train_df.sample(frac=0.01, random_state=args.seed).reset_index(drop=True)
        print(f"sanity mode: overfitting on {len(train_df)} samples")

    train_loader, val_loader, test_loader = make_loaders(
        train_df, val_df, test_df, preprocess,
        args.batch_size, args.num_workers, args.seed,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    if resume_ckpt is not None and resume_ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        print("restored optimizer state")

    best_val_weights = model.state_dict()
    best_val_dst = 1000
    best_train_loss = 1000
    epochs_with_no_improvement = 0
    patience = 10
    margin = 0.3
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(train_loader, model, optimizer, margin, device)
        if args.sanity:
            print(f"epoch {epoch:02d} | train loss {train_loss:.4f}")
            continue
        val_dst = get_pairs_distances(model, val_loader, device)
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} | "
            f"val dst {val_dst:.4f} | "
            f" epochs_with_no_improvenet {epochs_with_no_improvement}"
        )
        if val_dst > best_val_dst:
            best_val_dst = val_dst
            best_val_weights = model.state_dict()
        
        if train_loss < best_train_loss:
            best_train_loss = train_loss
            epochs_with_no_improvement = 0
        else:
            epochs_with_no_improvement += 1

        if epochs_with_no_improvement >= patience:
            break

    build_tsne(model, test_loader, device, out_file="test_tsne.png")
    build_tsne(model, val_loader, device, out_file="val_tsne.png")
    build_tsne(model, train_loader, device, out_file="train_tsne.png")

    if args.sanity:
        return

    # test_m = evaluate(test_loader, model, criterion, device)
    # print(fmt_metrics(test_m, "test"))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "arch": "mobilevitv2",
        "hyperparams": vars(args),
        "metrics": {"best_val": best_val_dst },
    }, args.output)
    print(f"saved checkpoint -> {args.output}")


if __name__ == "__main__":
    main()
