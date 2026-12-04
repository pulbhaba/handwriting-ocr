"""Shared settings: class list, image size, and helpers used by every script."""
import numpy as np

# Same order as EMNIST "byclass" labels, so font labels and EMNIST labels match.
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
NUM_CLASSES = len(CLASSES)  # 62
IMG = 28  # images are 28x28, white character on black, like EMNIST

# Lowercase letters whose shape is the same as their capital (only size differs).
# On a single centred crop these are impossible to tell apart, so we also report
# accuracy with them merged (this is what EMNIST "balanced" does).
LOOKALIKE_LOWER = "cijklmopsuvwxyz"
MERGE_MAP = np.arange(NUM_CLASSES)
for ch in LOOKALIKE_LOWER:
    MERGE_MAP[CLASSES.index(ch)] = CLASSES.index(ch.upper())


def to_emnist_frame(img: np.ndarray, box: int = 24) -> np.ndarray:
    """Crop a grayscale glyph (uint8, white on black) to its ink, scale the longest
    side to `box` px keeping aspect ratio, and centre it in a 28x28 frame.
    This mimics how EMNIST was built."""
    from PIL import Image

    ys, xs = np.nonzero(img > 20)
    if len(xs) == 0:
        return np.zeros((IMG, IMG), np.uint8)
    crop = img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    s = box / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    crop = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.LANCZOS))
    out = np.zeros((IMG, IMG), np.uint8)
    y0, x0 = (IMG - nh) // 2, (IMG - nw) // 2
    out[y0: y0 + nh, x0: x0 + nw] = crop
    return out
