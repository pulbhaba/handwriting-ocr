"""Train the character CNN.

Stage 1 - pre-train on rendered fonts:
    python train.py --data fonts --epochs 15 --out checkpoints/fonts.pt

Stage 2 - fine-tune on EMNIST handwriting, starting from the font model:
    python train.py --data emnist --init checkpoints/fonts.pt --epochs 5 --lr 1e-3 --out checkpoints/emnist.pt
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES, MERGE_MAP, NUM_CLASSES
from model import CharCNN


# ---------------------------------------------------------------- data
def load_fonts(path="data/fonts.npz"):
    d = np.load(path)
    X, y, v = d["X"], d["y"], d["is_val"]
    return (X[~v], y[~v]), (X[v], y[v])


def load_emnist(root="data"):
    from torchvision.datasets import EMNIST
    out = []
    for train in (True, False):
        ds = EMNIST(root, split="byclass", train=train, download=True)
        # EMNIST images are stored transposed; .transpose makes them upright.
        out.append((ds.data.transpose(1, 2).numpy(), ds.targets.numpy()))
    return out[0], out[1]


def batches(X, y, bs, shuffle):
    idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i: i + bs]
        xb = torch.from_numpy(X[j]).float().div_(255).unsqueeze(1)  # (N,1,28,28) in 0..1
        yield xb, torch.from_numpy(y[j]).long()


def augment(x, strength=1.0):
    """Random small rotation / scale / shear / shift for a whole batch at once.
    Makes the model robust to how people actually write (not perfectly centred or upright)."""
    n = x.shape[0]
    a = torch.empty(n).uniform_(-12, 12) * strength * math.pi / 180   # rotation
    s = torch.empty(n).uniform_(1 - 0.12 * strength, 1 + 0.12 * strength)  # scale
    sh = torch.empty(n).uniform_(-0.25, 0.25) * strength                # shear (slant)
    t = torch.empty(n, 2).uniform_(-0.1, 0.1) * strength                 # shift
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    theta = torch.stack([torch.stack([cos, -sin + sh, t[:, 0]], 1),
                         torch.stack([sin, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


# ---------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, X, y, bs=2048):
    model.eval()
    preds = []
    for xb, _ in batches(X, y, bs, shuffle=False):
        preds.append(model(xb).argmax(1).numpy())
    p = np.concatenate(preds)
    exact = (p == y).mean()
    merged = (MERGE_MAP[p] == MERGE_MAP[y]).mean()  # c/C, o/O, s/S ... counted as correct
    return exact, merged, p


def top_confusions(y, p, k=8):
    pairs = {}
    for a, b in zip(y[y != p], p[y != p]):
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:k]
    return ", ".join(f"{CLASSES[a]}->{CLASSES[b]} x{n}" for (a, b), n in top)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["fonts", "emnist"], required=True)
    ap.add_argument("--init", help="checkpoint to start from (e.g. the font model)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aug", type=float, default=1.0, help="augmentation strength, 0 = off")
    ap.add_argument("--max-train", type=int, default=0, help="random images per epoch (0 = all)")
    ap.add_argument("--max-val", type=int, default=0, help="validate on a fixed random subset (0 = all)")
    ap.add_argument("--out", default="checkpoints/model.pt")
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    (Xtr, ytr), (Xva, yva) = load_fonts() if args.data == "fonts" else load_emnist()
    if args.max_val and len(Xva) > args.max_val:
        keep = np.random.RandomState(1).choice(len(Xva), args.max_val, replace=False)
        Xva, yva = Xva[keep], yva[keep]
    per_epoch = min(args.max_train or len(Xtr), len(Xtr))
    print(f"{args.data}: {len(Xtr)} train / {len(Xva)} val images, {NUM_CLASSES} classes")

    model = CharCNN()
    print(f"model: {sum(p.numel() for p in model.parameters()):,} parameters")
    if args.init:
        model.load_state_dict(torch.load(args.init)["model"])
        ex, mg, _ = evaluate(model, Xva, yva)
        print(f"loaded {args.init}; accuracy BEFORE training on {args.data}: "
              f"{ex:.1%} exact, {mg:.1%} with look-alikes merged")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(per_epoch / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, correct, n = time.time(), 0.0, 0, 0
        sub = np.random.choice(len(Xtr), per_epoch, replace=False)  # fresh random slice each epoch
        for xb, yb in batches(Xtr[sub], ytr[sub], args.bs, shuffle=True):
            if args.aug:
                xb = augment(xb, args.aug)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)

        ex, mg, p = evaluate(model, Xva, yva)
        print(f"epoch {epoch:2d}/{args.epochs}  loss {total / n:.3f}  train {correct / n:.1%}  "
              f"val {ex:.1%} exact / {mg:.1%} merged  ({time.time() - t0:.0f}s)")
        if ex > best:
            best = ex
            torch.save({"model": model.state_dict(), "classes": CLASSES}, args.out)

    print(f"best val accuracy {best:.1%}, saved to {args.out}")
    print("most common mistakes (true->predicted):", top_confusions(yva, p))


if __name__ == "__main__":
    main()
