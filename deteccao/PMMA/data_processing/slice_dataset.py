"""Build a tiled, recompressed YOLO training set from the PMMA frames.

PMMA frames are 2208x1242, so training a 1280x1280 detector on whole frames
downscales them by 0.58 and shrinks the median object to 38 px. This script
instead crops full-height, 1280-wide tiles at random horizontal offsets, which
keeps objects at native scale (median 64 px), and writes them as JPEG:

    yolo_tiled/
      images/train/<frame>_a<offset>.jpg
      labels/train/<frame>_a<offset>.txt

Two defaults are worth knowing about:

  * --crops-per-frame 2 draws *stratified* offsets, one from each half of the
    valid offset range. A single uniform crop covers the frame centre with
    probability 1.0 but the far edges with probability ~0.14 -- a 7:1 sampling
    bias. Stratifying two crops takes the badly-covered share from 6.3% of
    instances down to 2.6%.
  * --stride 2 keeps every other frame. extract_frames.py writes every frame in
    each range, so consecutive frames are near-duplicates; halving them and
    taking two crops each gives the same tile count as the original frame count
    with much less temporal redundancy.

Recompression is where the disk goes. The source store is ~119 GB of PNG; the
same tiles at JPEG q92 4:4:4 are ~8 GB at 43.5 dB PSNR, and decode 4.6x faster
(32 ms -> 7 ms), which matters because the dataloader is otherwise PNG-bound.

Only 'train' is tiled by default: val and test stay as whole frames so they
keep matching production and the SAHI evaluation.

Run from anywhere:  python data_processing/slice_dataset.py
"""
import argparse
import io
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from PIL import Image

import config

EXTS = (".png", ".jpg", ".jpeg", ".webp")


@dataclass(frozen=True)
class Options:
    """Per-frame settings, passed to worker processes (must stay picklable)."""

    images_out: str
    labels_out: str
    tile_w: int
    tile_h: int          # 0 means "full image height"
    crops: int
    min_visible: float
    fmt: str
    quality: int
    whole_frac: float
    seed: int
    dry_run: bool


def stratified_offsets(max_a, crops, rng):
    """Random x offsets in [0, max_a], one drawn from each equal-width stratum.

    Stratifying is what keeps coverage roughly uniform across the frame: with
    plain uniform draws the tiles pile up in the middle and the left/right
    extremes of the field of view are sampled several times less often.
    """
    if max_a <= 0:
        return [0]
    offsets = []
    for i in range(crops):
        lo = max_a * i / crops
        hi = max_a * (i + 1) / crops
        offsets.append(int(round(rng.uniform(lo, hi))))
    return offsets


def crop_labels(lines, img_w, img_h, x0, y0, tile_w, tile_h, min_visible):
    """Clip normalised YOLO boxes to a tile and renormalise them to it.

    A box is kept when at least `min_visible` of its area survives the crop.
    Below that the visible sliver is more misleading than useful as a target;
    above it, the clipped box is still a fair label for what the tile shows.
    """
    kept = []
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = parts[0]
        xc, yc, w, h = (float(v) for v in parts[1:5])
        bx0, bx1 = (xc - w / 2) * img_w, (xc + w / 2) * img_w
        by0, by1 = (yc - h / 2) * img_h, (yc + h / 2) * img_h

        ix0, ix1 = max(bx0, x0), min(bx1, x0 + tile_w)
        iy0, iy1 = max(by0, y0), min(by1, y0 + tile_h)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        area = (bx1 - bx0) * (by1 - by0)
        if area <= 0 or ((ix1 - ix0) * (iy1 - iy0)) / area < min_visible:
            continue

        kept.append(
            f"{cls} {((ix0 + ix1) / 2 - x0) / tile_w:.6f}"
            f" {((iy0 + iy1) / 2 - y0) / tile_h:.6f}"
            f" {(ix1 - ix0) / tile_w:.6f} {(iy1 - iy0) / tile_h:.6f}"
        )
    return kept


def encode(img, dst, opts):
    """Write `img` (or, when dry running, just size it) and return its bytes."""
    if opts.fmt == "jpeg":
        # subsampling=0 is 4:4:4. Crutches and canes are thin, low-contrast
        # structures and the default 4:2:0 halves chroma resolution across them.
        kwargs = dict(format="JPEG", quality=opts.quality, subsampling=0, optimize=True)
    else:
        kwargs = dict(format="WEBP", quality=opts.quality, method=6)

    if opts.dry_run:
        buf = io.BytesIO()
        img.save(buf, **kwargs)
        return buf.tell()
    img.save(dst, **kwargs)
    return os.path.getsize(dst)


def write_labels(path, lines, opts):
    if opts.dry_run:
        return
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
        if lines:
            fh.write("\n")


def process_frame(job):
    """Emit every tile for one source frame. Returns (tiles, boxes, empty, bytes)."""
    img_path, label_path, opts = job
    ext = ".jpg" if opts.fmt == "jpeg" else ".webp"
    stem = os.path.splitext(os.path.basename(img_path))[0]

    lines = []
    if os.path.exists(label_path):
        with open(label_path) as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]

    with Image.open(img_path) as src:
        img = src.convert("RGB")
    img_w, img_h = img.size

    tile_w = min(opts.tile_w, img_w)
    tile_h = min(opts.tile_h, img_h) if opts.tile_h else img_h

    # Offsets are derived from the frame name, not from iteration order, so a
    # rerun with a different --stride or worker count reproduces the same crops.
    rng = random.Random(f"{opts.seed}:{stem}")

    tiles = boxes = empty = nbytes = 0
    for x0 in stratified_offsets(img_w - tile_w, opts.crops, rng):
        labels = crop_labels(lines, img_w, img_h, x0, 0, tile_w, tile_h, opts.min_visible)
        name = f"{stem}_a{x0:04d}"
        nbytes += encode(img.crop((x0, 0, x0 + tile_w, tile_h)),
                         os.path.join(opts.images_out, name + ext), opts)
        write_labels(os.path.join(opts.labels_out, name + ".txt"), labels, opts)
        tiles += 1
        boxes += len(labels)
        empty += not labels

    # Optional whole-frame stream. Tiles show the scene at native scale, but
    # production and validation letterbox the whole frame, so a fraction of
    # downscaled whole frames keeps that regime represented. Normalised label
    # coordinates are scale-invariant, so they carry over untouched.
    if opts.whole_frac > 0 and rng.random() < opts.whole_frac:
        scale = opts.tile_w / max(img_w, img_h)
        small = img.resize((max(1, round(img_w * scale)), max(1, round(img_h * scale))),
                           Image.Resampling.LANCZOS) if scale < 1 else img
        name = f"{stem}_full"
        nbytes += encode(small, os.path.join(opts.images_out, name + ext), opts)
        write_labels(os.path.join(opts.labels_out, name + ".txt"), lines, opts)
        tiles += 1
        boxes += len(lines)
        empty += not lines

    img.close()
    return tiles, boxes, empty, nbytes


def build_jobs(split, opts, stride):
    """List (image, label, opts) jobs for one split, after temporal striding."""
    images_in = os.path.join(config.YOLO_IMAGES_DIR, split)
    labels_in = os.path.join(config.YOLO_LABELS_DIR, split)
    if not os.path.isdir(images_in):
        raise SystemExit(f"missing {images_in}; run convert_to_yolo.py first")

    # Frame names are zero-padded and sequential, so sorting is temporal order
    # and striding the sorted list thins each video uniformly.
    names = sorted(n for n in os.listdir(images_in) if n.lower().endswith(EXTS))
    names = names[::stride]
    return [
        (
            os.path.join(images_in, n),
            os.path.join(labels_in, os.path.splitext(n)[0] + ".txt"),
            opts,
        )
        for n in names
    ]


def run_split(split, args):
    images_out = os.path.join(config.YOLO_TILED_IMAGES_DIR, split)
    labels_out = os.path.join(config.YOLO_TILED_LABELS_DIR, split)
    if not args.dry_run:
        os.makedirs(images_out, exist_ok=True)
        os.makedirs(labels_out, exist_ok=True)

    opts = Options(
        images_out=images_out,
        labels_out=labels_out,
        tile_w=args.tile_w,
        tile_h=args.tile_h,
        crops=args.crops_per_frame,
        min_visible=args.min_visible,
        fmt=args.format,
        quality=args.quality,
        whole_frac=args.whole_frac,
        seed=args.seed,
        dry_run=args.dry_run,
    )

    jobs = build_jobs(split, opts, args.stride)
    if args.dry_run:
        # Encode a small sample and extrapolate rather than writing ~8 GB.
        sample = jobs[:: max(1, len(jobs) // args.dry_run_sample)][: args.dry_run_sample]
        results = [process_frame(j) for j in sample]
        per_frame_bytes = sum(r[3] for r in results) / max(1, len(results))
        per_frame_tiles = sum(r[0] for r in results) / max(1, len(results))
        print(
            f"[{split}] dry run: {len(jobs)} frames after stride {args.stride}"
            f" -> ~{len(jobs) * per_frame_tiles:.0f} tiles,"
            f" ~{len(jobs) * per_frame_bytes / 1e9:.1f} GB"
            f" ({args.format} q{args.quality}, sampled {len(sample)} frames)"
        )
        return

    tiles = boxes = empty = nbytes = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (t, b, e, n) in enumerate(pool.map(process_frame, jobs, chunksize=16), 1):
            tiles += t
            boxes += b
            empty += e
            nbytes += n
            if i % 500 == 0 or i == len(jobs):
                print(f"[{split}] {i}/{len(jobs)} frames -> {tiles} tiles", flush=True)

    print(
        f"[{split}] {len(jobs)} frames (stride {args.stride}) -> {tiles} tiles,"
        f" {boxes} boxes, {empty} empty ({empty / max(1, tiles):.1%}),"
        f" {nbytes / 1e9:.2f} GB -> {images_out}"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--splits", nargs="+", default=["train"],
                    choices=["train", "val", "test"],
                    help="default: train only; val/test stay whole frames for eval")
    ap.add_argument("--stride", type=int, default=2,
                    help="keep every Nth frame; PMMA frames are consecutive video "
                         "frames and heavily redundant (default 2)")
    ap.add_argument("--crops-per-frame", type=int, default=2,
                    help="stratified random offsets per frame (default 2)")
    ap.add_argument("--tile-w", type=int, default=1280)
    ap.add_argument("--tile-h", type=int, default=0, help="0 = full image height")
    ap.add_argument("--min-visible", type=float, default=0.3,
                    help="keep a clipped box if this fraction of its area survives")
    ap.add_argument("--format", default="jpeg", choices=["jpeg", "webp"])
    ap.add_argument("--quality", type=int, default=92,
                    help="92 is ~43.5 dB PSNR and still 2.5x denser than graz; "
                         "85 saves ~30%% of the disk")
    ap.add_argument("--whole-frac", type=float, default=0.0,
                    help="also emit this fraction of downscaled whole frames, to keep "
                         "the letterboxed production scale represented (try 0.25)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--dry-run", action="store_true",
                    help="report projected tile count and disk usage, write nothing")
    ap.add_argument("--dry-run-sample", type=int, default=16)
    args = ap.parse_args()

    if not args.dry_run:
        os.makedirs(config.YOLO_TILED_DIR, exist_ok=True)
    for split in args.splits:
        run_split(split, args)


if __name__ == "__main__":
    main()
