# handwriting-ocr

A small convolutional neural network (CNN) that recognises a single handwritten character:
digits `0-9`, capitals `A-Z` and lowercase `a-z`.

## Why I built this

Everyone talks about training models, and I had wanted to try it myself for a while. I wanted to
find out two things: how simple it really is to train a neural network today, and how easy it is
to collect the data to train it on.

The short answer is that the code is simple and the data is easier to get than I expected. The
part that surprised me was the time. The model is tiny (about 600,000 parameters) and every image
is only 28×28 pixels. Even so, the handwriting training ran for more than half an hour on my
laptop's CPU. Training was the slow part, not writing the code.

If you want to learn how image classification works, this is one way to do it with CNNs, end to
end: generate data, train, measure, and use the model from another program.

## What it does

Training happens in two stages:

1. **Learn from fonts.** A script renders every character in a set of computer fonts, adds random
   slant, rotation, thickness and blur, and saves them as labelled 28×28 images. This gives
   thousands of training images in about 20 seconds, with no manual labelling.
2. **Learn from real handwriting.** The font-trained model is then fine-tuned on
   [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset), a public dataset of
   about 800,000 handwritten characters.

The trained model is exported to [ONNX](https://onnx.ai/), so it can run without PyTorch from
Python, C++ or other languages.

## Results

Measured on 20,000 EMNIST handwriting test images the model never saw during training:

| Model | Exact | Look-alikes merged |
|---|---|---|
| Fonts only (stage 1) | 46.3% | 54.6% |
| Fonts, then EMNIST (stage 2) | **86.0%** | **89.5%** |

"Look-alikes merged" counts pairs such as `o/O`, `s/S` and `w/W` as correct. On a single
character with no surrounding text, those pairs differ only in size, so even people can't tell
them apart. The most common mistakes are `O→0`, `l→1` and `I→1`. A program that uses the model
needs context (for example "this field is a phone number") to resolve them. For comparison,
published results on the same 62 classes are around 88–90%.

Training time on an Intel Core i7-8550U laptop CPU (4 cores, no GPU):

| Stage | Data | Time |
|---|---|---|
| Fonts | 12 fonts, 4,464 images, 20 epochs | ~6.5 min |
| EMNIST | 4 epochs × 100,000 images | ~33 min |

## Use the trained model

Download `char_cnn.onnx` from the
[Releases page](https://github.com/pulbhaba/handwriting-ocr/releases), then:

```bash
pip install onnxruntime pillow numpy
python examples/predict.py char_cnn.onnx my_letter.png
# my_letter.png: A   (top 3: 'A' 99%, 'H' 0%, '4' 0%)
```

The image should contain one character, dark on light (pen on paper) or light on dark.

To use it from your own code:

- **Input:** `image`, float32, shape `(N, 1, 28, 28)`. The character is white on black with
  values 0 to 1, the longest side scaled to 24 px and centred.
  `examples/predict.py` shows the full preprocessing.
- **Output:** `logits`, float32, shape `(N, 62)`. The class order is stored in the model's
  `classes` metadata: `0-9`, then `A-Z`, then `a-z`.

The release also includes `char_cnn.pt`, the PyTorch checkpoint. Use it to keep training from
where this model stopped, for example on samples of your own handwriting:

```bash
.venv/bin/python train.py --data emnist --init char_cnn.pt --epochs 2 --lr 5e-4 --out checkpoints/mine.pt
```

## Train it yourself

```bash
virtualenv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install fonttools onnx onnxscript onnxruntime

# 1. Render characters from fonts installed on your system (written to data/, not committed)
.venv/bin/python gen_fonts.py --max-fonts 12     # quick start; leave out --max-fonts to use all fonts

# 2. Train on fonts
.venv/bin/python train.py --data fonts --epochs 20 --out checkpoints/fonts.pt

# 3. Fine-tune on EMNIST (downloads ~560 MB into data/ on first run)
.venv/bin/python train.py --data emnist --init checkpoints/fonts.pt --epochs 4 --lr 1e-3 \
    --max-train 100000 --max-val 20000 --out checkpoints/emnist.pt

# 4. Export for use outside PyTorch
.venv/bin/python export_onnx.py checkpoints/emnist.pt char_cnn.onnx
```

`--max-train 100000` trains each epoch on a fresh random 100,000 of EMNIST's 698,000 training
images. A full pass takes about 55 minutes on a laptop CPU.

| File | Purpose |
|---|---|
| `gen_fonts.py` | Renders characters from fonts into labelled images; validation uses fonts never seen in training |
| `model.py` | The CNN: three convolution blocks and a small classifier |
| `train.py` | Training loop with augmentation, accuracy reporting and the most common mistakes |
| `export_onnx.py` | Exports a checkpoint to ONNX and checks the result matches PyTorch |
| `examples/predict.py` | Recognises characters in image files using only the ONNX model |

## Acknowledgements

### EMNIST

The handwriting data is EMNIST, which NIST derived from
[NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19).

> Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017).
> *EMNIST: an extension of MNIST to handwritten letters.*
> [arXiv:1702.05373](https://arxiv.org/abs/1702.05373)

### Fonts

The released model was pre-trained on characters rendered from these fonts. No font files or
rendered images are included in this repository or the release.

| Font | Licence |
|---|---|
| DejaVu Sans, DejaVu Serif Condensed Bold | [Bitstream Vera / DejaVu licence](https://dejavu-fonts.github.io/License.html) |
| GNU FreeFont: FreeMono, FreeMono Bold Oblique | [GPL-3.0 with font exception](https://www.gnu.org/software/freefont/license.html) |
| URW Base 35: Nimbus Sans, Nimbus Sans Bold Italic\*, C059 Bold, URW Gothic Demi Oblique | [AGPL-3.0 with font exception](https://github.com/ArtifexSoftware/urw-base35-fonts) |
| Noto Serif Bold Italic, Noto Serif Display | [SIL Open Font License 1.1](https://openfontlicense.org/) |
| Courier New Italic, Verdana Bold (Microsoft core fonts) | Microsoft core fonts EULA |

\* Used only to measure accuracy on an unseen font, not for training.

### Tools

[PyTorch](https://pytorch.org/), [ONNX Runtime](https://onnxruntime.ai/),
[Pillow](https://python-pillow.org/) and [fontTools](https://github.com/fonttools/fonttools).

## License

MIT, see [LICENSE](LICENSE). The licence covers the code and the trained model. EMNIST and the
fonts keep their own terms.
