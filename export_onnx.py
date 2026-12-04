"""Export a trained checkpoint to ONNX so it can run without PyTorch
(onnxruntime in Python, ONNX Runtime / OpenVINO in C++).

    python export_onnx.py checkpoints/emnist.pt char_cnn.onnx

Model input : "image"  float32 (N,1,28,28), white character on black, values 0..1
Model output: "logits" float32 (N,62), class order = CLASSES in common.py
"""
import sys

import numpy as np
import torch

from common import CLASSES
from model import CharCNN


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/emnist.pt"
    dst = sys.argv[2] if len(sys.argv) > 2 else "char_cnn.onnx"

    model = CharCNN()
    model.load_state_dict(torch.load(src)["model"])
    model.eval()

    dummy = torch.rand(2, 1, 28, 28)
    torch.onnx.export(model, dummy, dst, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)

    # Embed the class list so users of the .onnx file don't need this repo.
    import onnx
    m = onnx.load(dst)
    m.metadata_props.add(key="classes", value=CLASSES)
    onnx.save(m, dst)

    # Check that ONNX Runtime gives the same answers as PyTorch.
    import onnxruntime as ort
    out = ort.InferenceSession(dst).run(None, {"image": dummy.numpy()})[0]
    diff = np.abs(out - model(dummy).detach().numpy()).max()
    print(f"exported {dst} (max difference vs PyTorch: {diff:.2e})")


if __name__ == "__main__":
    main()
