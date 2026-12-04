"""Recognise a single handwritten character in an image, using only the .onnx model.

    pip install onnxruntime pillow numpy
    python examples/predict.py char_cnn.onnx my_letter.png [more.png ...]

Works with a dark character on a light background (pen on paper, a drawing app)
or a light character on a dark background. One character per image.
"""
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

BOX, SIZE = 24, 28  # same framing the model was trained with (EMNIST style)


def preprocess(path):
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    # Make the character white on black: if most of the image is light, invert it.
    if np.median(g) > 127:
        g = 255 - g
    # Remove faint background (paper texture, shadows) relative to the brightest ink.
    g = np.clip((g - 0.25 * g.max()) / max(1e-6, 0.75 * g.max()), 0, 1) * 255
    ys, xs = np.nonzero(g > 30)
    if len(xs) == 0:
        raise ValueError(f"{path}: no character found")
    crop = g[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    # Scale the longest side to 24 px and centre in 28x28, exactly like the training data.
    h, w = crop.shape
    s = BOX / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    crop = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), Image.LANCZOS))
    img = np.zeros((SIZE, SIZE), np.float32)
    y0, x0 = (SIZE - nh) // 2, (SIZE - nw) // 2
    img[y0: y0 + nh, x0: x0 + nw] = crop
    img /= max(1.0, img.max())
    return img[None, None]  # (1,1,28,28)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sess = ort.InferenceSession(sys.argv[1])
    classes = sess.get_modelmeta().custom_metadata_map["classes"]
    for path in sys.argv[2:]:
        logits = sess.run(None, {"image": preprocess(path)})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = p.argsort()[::-1][:3]
        guesses = ", ".join(f"'{classes[i]}' {p[i]:.0%}" for i in top)
        print(f"{path}: {classes[top[0]]}   (top 3: {guesses})")


if __name__ == "__main__":
    main()
