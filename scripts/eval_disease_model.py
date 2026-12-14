"""Measure the disease model on the bundled validation split.

Compares the .h5 and .onnx artifacts and both normalisations so a
preprocessing mismatch shows up as a large accuracy gap.

Usage:
    python scripts/eval_disease_model.py --per-class 20
"""

import argparse
import json
import os
import random

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
VAL = os.path.join(ROOT, "dataset", "disease_images_split", "val")


def load_batch(paths, scale):
    batch = []
    for path in paths:
        img = Image.open(path).convert("RGB").resize((224, 224), Image.LANCZOS)
        arr = np.asarray(img, dtype=np.float32)
        if scale == "pm1":
            batch.append(arr / 127.5 - 1.0)
        elif scale == "unit":
            batch.append(arr / 255.0)
        else:  # "raw": the exported graph does its own normalisation (0..255)
            batch.append(arr)
    return np.stack(batch).astype(np.float32)


def evaluate(predict, classes, per_class, scale, seed=0):
    rng = random.Random(seed)
    paths, labels = [], []
    for label, name in enumerate(classes):
        folder = os.path.join(VAL, name)
        if not os.path.isdir(folder):
            continue
        files = [os.path.join(folder, f) for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        for path in rng.sample(files, min(per_class, len(files))):
            paths.append(path)
            labels.append(label)
    correct = 0
    correct3 = 0
    margins = []
    for start in range(0, len(paths), 16):
        chunk = paths[start:start + 16]
        probs = predict(load_batch(chunk, scale))
        for row, label in zip(probs, labels[start:start + 16]):
            order = np.argsort(row)[::-1]
            correct += int(order[0] == label)
            correct3 += int(label in order[:3])
            margins.append(float(row[order[0]] - row[order[1]]))
    total = len(labels)
    return {
        "n": total,
        "top1": round(correct / total, 4) if total else 0.0,
        "top3": round(correct3 / total, 4) if total else 0.0,
        "mean_margin": round(float(np.mean(margins)), 4) if margins else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=20)
    args = parser.parse_args()

    classes = json.load(open(os.path.join(MODELS, "disease_class_map.json")))["classes"]
    import onnxruntime as ort

    session = ort.InferenceSession(os.path.join(MODELS, "disease_model.onnx"),
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def onnx_predict(batch):
        return session.run(None, {input_name: batch})[0]

    report = {"per_class": args.per_class, "onnx": {}}
    for scale in ("raw", "unit", "pm1"):
        report["onnx"][scale] = evaluate(onnx_predict, classes, args.per_class, scale)
        print("onnx", scale, report["onnx"][scale], flush=True)

    try:
        import tensorflow as tf
        h5 = tf.keras.models.load_model(os.path.join(MODELS, "disease_model.h5"))

        def h5_predict(batch):
            return h5.predict(batch, verbose=0)

        report["h5"] = {}
        for scale in ("pm1", "unit"):
            report["h5"][scale] = evaluate(h5_predict, classes, args.per_class, scale)
            print("h5", scale, report["h5"][scale], flush=True)
    except Exception as exc:  # noqa: BLE001 - TF is optional
        report["h5_error"] = f"{type(exc).__name__}: {exc}"
        print("h5 unavailable:", report["h5_error"])

    with open(os.path.join(MODELS, "disease_eval.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
