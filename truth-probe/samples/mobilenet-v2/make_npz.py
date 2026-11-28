"""Builds classifier inputs/references for the two MobileNet V2 test models in a LiteRT checkout.

  tf     litert/test/testdata/mobilenet_v2_1.0_224.tflite          NHWC [1,224,224,3], x/127.5-1, 1001 probabilities
  torch  litert/js/packages/core/testdata/torchvision_mobilenet_v2.tflite  NCHW [1,3,224,224], ImageNet mean/std, 1000 logits

For each model it writes, in the current folder:
  <m>_inputs.npz     6 images from the LiteRT repo's test data, preprocessed for that model
  <m>_reference.npz  the model's scores on a desktop LiteRT CPU (catches device errors, not conversion errors)
  <m>_labels2.npz / <m>_inputs2.npz  2 images with an unambiguous ImageNet class, to exercise --es reference
                     with class labels (accuracy)

The images are not redistributed here; run this against your own LiteRT checkout:
  pip install ai-edge-litert numpy        # macOS: uses `sips` to decode and resize
  python make_npz.py /path/to/LiteRT
"""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter

IMAGES = [  # (path in the LiteRT checkout, ImageNet class name or None)
    ("tflite/java/src/testdata/grace_hopper_224.jpg", "military uniform"),
    ("litert/js/demos/mobilenetv2/static/Welsh_Springer_Spaniel.jpg", "Welsh springer spaniel"),
    ("../LiteRT-LM/support/preprocessor/testdata/apple.png", None),
    ("tflite/experimental/acceleration/mini_benchmark/snow_4032_3024_3.jpg", None),
    ("tensor/examples/segmentation/image.jpeg", None),
    ("tflite/experimental/acceleration/mini_benchmark/data/faces_in_painting_320_320_3.jpeg", None),
]
MODELS = {
    "tf": ("litert/test/testdata/mobilenet_v2_1.0_224.tflite", "tflite/examples/ios/simple/data/labels.txt"),
    "torch": ("litert/js/packages/core/testdata/torchvision_mobilenet_v2.tflite",
              "litert/js/demos/mobilenetv2/static/imagenet_labels.txt"),
}


def load_rgb_224(path: str) -> np.ndarray:
    """Decodes and resizes (aspect not kept) to 224x224 with macOS sips, then reads the 24/32-bit BMP."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "x.bmp")
        subprocess.run(["sips", "-z", "224", "224", "-s", "format", "bmp", path, "--out", out],
                       check=True, capture_output=True)
        data = open(out, "rb").read()
    off, = struct.unpack_from("<I", data, 10)
    w, h = struct.unpack_from("<ii", data, 18)
    bpp, = struct.unpack_from("<H", data, 28)
    ch = bpp // 8
    row = (w * ch + 3) & ~3
    px = np.frombuffer(data, np.uint8, count=row * abs(h), offset=off).reshape(abs(h), row)[:, : w * ch]
    px = px.reshape(abs(h), w, ch)[:, :, [2, 1, 0]]  # BGR(A) -> RGB
    return px[::-1] if h > 0 else px  # bottom-up rows


def preprocess(kind: str, rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32)
    if kind == "tf":
        return (x / 127.5 - 1.0)[None]  # [1,224,224,3]
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    return ((x / 255.0 - mean) / std).transpose(2, 0, 1)[None]  # [1,3,224,224]


def main(root: str) -> None:
    rgbs = [load_rgb_224(os.path.join(root, p)) for p, _ in IMAGES]
    for kind, (model, labels_file) in MODELS.items():
        labels = [l.strip() for l in open(os.path.join(root, labels_file))]
        it = Interpreter(model_path=os.path.join(root, model))
        it.allocate_tensors()
        inp, out = it.get_input_details()[0], it.get_output_details()[0]
        key = "args_0" if kind == "torch" else inp["name"]  # signature input name, or tensor name
        out_key = "output_0" if kind == "torch" else out["name"]
        xs = np.concatenate([preprocess(kind, r) for r in rgbs])
        scores = []
        for x in xs:
            it.set_tensor(inp["index"], x[None])
            it.invoke()
            scores.append(it.get_tensor(out["index"])[0].copy())
        scores = np.stack(scores).astype(np.float32)
        np.savez(f"{kind}_inputs.npz", **{key: xs})
        np.savez(f"{kind}_reference.npz", **{out_key: scores})
        known = [i for i, (_, name) in enumerate(IMAGES) if name]
        np.savez(f"{kind}_inputs2.npz", **{key: xs[known]})
        np.savez(f"{kind}_labels2.npz", **{out_key: np.array([labels.index(IMAGES[i][1]) for i in known], np.int32)})
        for i, (p, _) in enumerate(IMAGES):
            top = int(scores[i].argmax())
            print(f"{kind}: {os.path.basename(p):40s} top-1 {top:4d} {labels[top]}")


if __name__ == "__main__":
    main(sys.argv[1])
