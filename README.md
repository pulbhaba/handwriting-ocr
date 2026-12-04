# handwriting-ocr

Small CNN (~600k params) that recognises single characters `0-9 A-Z a-z` (62 classes).
Trained in two stages on CPU: first on rendered fonts, then fine-tuned on EMNIST handwriting.

## Setup

```bash
virtualenv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install fonttools matplotlib onnx onnxscript
```

## 1. Prepare font data (temporary, not committed)

```bash
.venv/bin/python gen_fonts.py --max-fonts 12        # quick: 12 fonts
.venv/bin/python gen_fonts.py                       # all usable system fonts (~150)
.venv/bin/python gen_fonts.py --font-dir ~/fonts    # add e.g. Google handwriting fonts
```

Writes `data/fonts.npz`. Validation fonts are held out completely, so val accuracy = accuracy on unseen fonts.

## 2. Pre-train on fonts

```bash
.venv/bin/python train.py --data fonts --epochs 20 --out checkpoints/fonts.pt
```

## 3. Fine-tune on EMNIST handwriting

```bash
.venv/bin/python train.py --data emnist --init checkpoints/fonts.pt --epochs 4 --lr 1e-3 \
    --max-train 100000 --max-val 20000 --out checkpoints/emnist.pt
```

EMNIST (~560 MB) downloads into `data/` on first run. `--max-train` trains each epoch on a
fresh random 100k slice; the full 698k takes ~55 min/epoch on a 4-core laptop CPU.

## Reading the output

- **exact**: prediction must match exactly.
- **merged**: look-alike pairs (`c/C o/O s/S v/V w/W x/X z/Z ...`) count as correct. On a single
  centred crop these differ only in size, so even humans can't tell them apart. Use
  context (word, line position) in the backend to resolve them.
- **most common mistakes** lists the top confusions, e.g. `I->l x6`.

`data/`, `checkpoints/`, `.venv/` are git-ignored.

## License

MIT, see [LICENSE](LICENSE).
