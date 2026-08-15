from pathlib import Path

import numpy as np
import cv2


IMGDIR = Path('val_imgs/images')
LABELDIR = Path('val_imgs/labels')
RESULTSDIR = Path('results')
CLASSES = ['person', 'wheelchair', 'rollator', 'crutch', 'cane']
CONF_THRES = 0.001
IOU_THRES = np.linspace(0.5, 0.95, 10)
CURVE_POINTS = 1000


def load_labels(labelfile, shape):
    h, w = shape
    if not labelfile.exists():
        return np.zeros((0, 5), dtype=np.float32)

    rows = []
    for line in labelfile.read_text().splitlines():
        if not line.strip():
            continue
        class_id, xc, yc, bw, bh = (float(v) for v in line.split()[:5])
        rows.append([
            (xc - bw / 2) * w, (yc - bh / 2) * h,
            (xc + bw / 2) * w, (yc + bh / 2) * h,
            class_id,
        ])

    if not rows:
        return np.zeros((0, 5), dtype=np.float32)

    return np.array(rows, dtype=np.float32)


def box_iou(a, b):
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = (rb - lt).clip(0).prod(axis=2)

    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-16)


def match_detections(dets, gts):
    tp = np.zeros((len(dets), len(IOU_THRES)), dtype=bool)
    if len(dets) == 0 or len(gts) == 0:
        return tp

    iou = box_iou(dets[:, :4], gts[:, :4])

    for ti, thres in enumerate(IOU_THRES):
        taken = np.zeros(len(gts), dtype=bool)
        for di in range(len(dets)):
            candidates = np.where(~taken & (iou[di] >= thres))[0]
            if len(candidates) == 0:
                continue
            best = candidates[iou[di, candidates].argmax()]
            taken[best] = True
            tp[di, ti] = True

    return tp


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)

    return np.trapezoid(np.interp(x, mrec, mpre), x)


def collect_stats():
    conf = {c: [] for c in range(len(CLASSES))}
    tps = {c: [] for c in range(len(CLASSES))}
    instances = np.zeros(len(CLASSES), dtype=int)
    images = np.zeros(len(CLASSES), dtype=int)
    n_images = 0

    for resfile in sorted(RESULTSDIR.glob('*.npy')):
        n_images += 1
        imgfile = next(IMGDIR.glob(f'{resfile.stem}.*'))
        shape = cv2.imread(str(imgfile)).shape[:2]
        gts = load_labels(LABELDIR / f'{resfile.stem}.txt', shape)

        dets = np.load(resfile).reshape(-1, 6)
        dets = dets[dets[:, 4] >= CONF_THRES]
        dets = dets[dets[:, 4].argsort()[::-1]]

        for c in range(len(CLASSES)):
            gts_c = gts[gts[:, 4] == c]
            dets_c = dets[dets[:, 5] == c]

            instances[c] += len(gts_c)
            images[c] += len(gts_c) > 0

            if len(dets_c) == 0:
                continue

            conf[c].append(dets_c[:, 4])
            tps[c].append(match_detections(dets_c, gts_c))

    return conf, tps, instances, images, n_images


def compute_curves(conf, tps, instances):
    px = np.linspace(0, 1, CURVE_POINTS)
    precision = np.zeros((len(CLASSES), CURVE_POINTS))
    recall = np.zeros((len(CLASSES), CURVE_POINTS))
    ap = np.zeros((len(CLASSES), len(IOU_THRES)))

    for c in range(len(CLASSES)):
        if instances[c] == 0 or not conf[c]:
            continue

        conf_c = np.concatenate(conf[c])
        tp_c = np.concatenate(tps[c])
        order = conf_c.argsort()[::-1]
        conf_c, tp_c = conf_c[order], tp_c[order]

        tpc = tp_c.cumsum(axis=0)
        fpc = (~tp_c).cumsum(axis=0)
        recall_curve = tpc / instances[c]
        precision_curve = tpc / (tpc + fpc + 1e-16)

        recall[c] = np.interp(-px, -conf_c, recall_curve[:, 0], left=0)
        precision[c] = np.interp(-px, -conf_c, precision_curve[:, 0], left=1)

        for ti in range(len(IOU_THRES)):
            ap[c, ti] = compute_ap(recall_curve[:, ti], precision_curve[:, ti])

    return precision, recall, ap


def best_f1_index(precision, recall, instances):
    present = instances > 0
    if not present.any():
        return 0

    f1 = 2 * precision * recall / (precision + recall + 1e-16)

    return f1[present].mean(axis=0).argmax()


def print_table(images, n_images, instances, precision, recall, ap):
    header = f"{'Class':>12}{'Images':>10}{'Instances':>11}{'Box(P':>11}{'R':>11}{'mAP50':>11}{'mAP50-95)':>11}"
    print(header)

    def row(name, n_img, n_inst, p, r, ap50, ap5095):
        print(f"{name:>12}{n_img:>10}{n_inst:>11}{p:>11.3f}{r:>11.3f}{ap50:>11.3f}{ap5095:>11.3f}")

    present = instances > 0
    for c, name in enumerate(CLASSES):
        row(name, images[c], instances[c], precision[c], recall[c],
            ap[c, 0], ap[c].mean())

    if present.any():
        row('all', n_images, instances.sum(),
            precision[present].mean(), recall[present].mean(),
            ap[present, 0].mean(), ap[present].mean())


if __name__ == '__main__':
    conf, tps, instances, images, n_images = collect_stats()
    precision, recall, ap = compute_curves(conf, tps, instances)
    i = best_f1_index(precision, recall, instances)

    print_table(images, n_images, instances, precision[:, i], recall[:, i], ap)
