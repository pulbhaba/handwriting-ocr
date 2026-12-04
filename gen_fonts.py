"""Stage 1 data: render every character in every usable system font.

    python gen_fonts.py                       # uses all installed fonts
    python gen_fonts.py --font-dir ~/fonts    # add your own (e.g. Google handwriting fonts)

Output: data/fonts.npz with X (N,28,28 uint8), y (N,), font index per sample,
and a train/val split done BY FONT (val fonts are never seen during training).
"""
import argparse
import glob
import hashlib
import os
import random
import subprocess

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from common import CLASSES, to_emnist_frame

RENDER = 64  # render big, then shrink to 28x28 (gives smooth edges)


def find_fonts(extra_dirs):
    out = subprocess.run(["fc-list", ":lang=en", "--format", "%{file}\n"],
                         capture_output=True, text=True).stdout.split()
    for d in extra_dirs:
        for ext in ("ttf", "otf", "TTF", "OTF"):
            out += glob.glob(os.path.join(os.path.expanduser(d), "**", f"*.{ext}"), recursive=True)
    return sorted({p for p in out if p.lower().endswith((".ttf", ".otf"))})


def has_all_glyphs(path):
    try:
        cmap = TTFont(path, lazy=True).getBestCmap() or {}
    except Exception:
        return False
    return all(ord(c) in cmap for c in CLASSES)


def render(font, ch, stroke=0, rot=0.0, shear=0.0):
    canvas = Image.new("L", (RENDER * 2, RENDER * 2), 0)
    ImageDraw.Draw(canvas).text((RENDER // 2, RENDER // 4), ch, fill=255, font=font,
                                stroke_width=stroke, stroke_fill=255)
    if shear:  # slant, like italic handwriting
        canvas = canvas.transform(canvas.size, Image.AFFINE, (1, shear, -shear * RENDER, 0, 1, 0),
                                  resample=Image.BILINEAR)
    if rot:
        canvas = canvas.rotate(rot, resample=Image.BILINEAR)
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", action="append", default=[])
    ap.add_argument("--max-fonts", type=int, default=0, help="use only N fonts (0 = all)")
    ap.add_argument("--variants", type=int, default=6, help="random variants per char per font")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--out", default="data/fonts.npz")
    args = ap.parse_args()
    rng = random.Random(0)

    paths = [p for p in find_fonts(args.font_dir) if has_all_glyphs(p)]
    print(f"{len(paths)} fonts contain all 62 characters")

    # Many font files share identical Latin glyphs (e.g. Noto families). Drop duplicates
    # by fingerprinting a rendering of a few characters.
    fonts, seen = [], set()
    for p in paths:
        try:
            f = ImageFont.truetype(p, RENDER)
            fp = hashlib.md5(b"".join(render(f, c).tobytes() for c in "Rag5")).hexdigest()
        except Exception:
            continue
        ink = render(f, "A")
        if ink.max() == 0 or fp in seen:  # empty glyphs or duplicate
            continue
        seen.add(fp)
        fonts.append(p)
    print(f"{len(fonts)} unique fonts after removing duplicates")

    rng.shuffle(fonts)
    if args.max_fonts:
        fonts = fonts[: args.max_fonts]
    n_val = max(1, int(len(fonts) * args.val_frac))
    val_fonts = set(range(n_val))

    X, y, fid = [], [], []
    for i, p in enumerate(fonts):
        f = ImageFont.truetype(p, RENDER)
        for label, ch in enumerate(CLASSES):
            # variant 0 is the clean glyph; the rest are randomly bolded/slanted/rotated
            for v in range(args.variants):
                if v == 0:
                    img = render(f, ch)
                else:
                    img = render(f, ch, stroke=rng.choice([0, 0, 1, 2, 3]),
                                 rot=rng.uniform(-10, 10), shear=rng.uniform(-0.3, 0.3))
                img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2))))
                X.append(to_emnist_frame(img, box=rng.choice([22, 24, 24, 26])))
                y.append(label)
                fid.append(i)
        if (i + 1) % 20 == 0:
            print(f"  rendered {i + 1}/{len(fonts)} fonts")

    X, y, fid = np.stack(X), np.array(y, np.int64), np.array(fid)
    is_val = np.isin(fid, list(val_fonts))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y, font=fid, is_val=is_val, font_paths=np.array(fonts))
    print(f"saved {args.out}: {len(X)} images ({(~is_val).sum()} train / {is_val.sum()} val), "
          f"{len(fonts) - n_val} train fonts / {n_val} val fonts")


if __name__ == "__main__":
    main()
