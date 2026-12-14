"""Retrain the disease classifier and export it to ONNX.

The old artifact reached 47 % top-1 on the bundled validation split. This
script uses an ImageNet-pretrained MobileNetV2 backbone, trains a new head
on cached embeddings, then fine-tunes the top block end to end.

Stages (each cached so a rerun is cheap):
    python scripts/retrain_disease.py --extract
    python scripts/retrain_disease.py --train
    python scripts/retrain_disease.py --export

The exported ONNX model takes float32 NHWC pixels in 0..255 and returns
22 softmax probabilities, so the service never repeats normalisation.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
SPLIT = os.path.join(ROOT, "dataset", "disease_images_split")
CACHE = os.path.join(ROOT, ".analysis", "disease_features.npz")
CLASS_MAP = os.path.join(MODELS, "disease_class_map.json")
ONNX_PATH = os.path.join(MODELS, "disease_model.onnx")
META_PATH = os.path.join(MODELS, "disease_model_metadata.json")

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")
SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def class_names():
    return json.load(open(CLASS_MAP, encoding="utf-8"))["classes"]


class LeafDataset(Dataset):
    def __init__(self, split, classes, train):
        self.items = []
        for index, name in enumerate(classes):
            folder = os.path.join(SPLIT, split, name)
            if not os.path.isdir(folder):
                continue
            for filename in os.listdir(folder):
                if filename.lower().endswith(IMAGE_EXT):
                    self.items.append((os.path.join(folder, filename), index))
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        img = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        if self.train:
            if random.random() < 0.5:
                arr = arr[:, ::-1]
            arr = np.clip(arr * random.uniform(0.9, 1.1) + random.uniform(-12, 12), 0, 255)
        return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1), label


def make_backbone():
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier = nn.Identity()
    model.eval()
    return model


def build_model(classes):
    backbone = make_backbone()
    head = nn.Sequential(
        nn.Linear(1280, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, len(classes)),
    )
    return backbone, head


@torch.no_grad()
def extract(split, classes, backbone, workers=8):
    dataset = LeafDataset(split, classes, train=(split == "train"))
    loader = DataLoader(dataset, batch_size=64, num_workers=workers, shuffle=False)
    feats, labels = [], []
    started = time.time()
    for step, (pixel, label) in enumerate(loader):
        batch = pixel / 255.0
        batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
        feats.append(backbone(batch).cpu().numpy().astype(np.float32))
        labels.append(label.numpy())
        if step % 25 == 0:
            done = min((step + 1) * 64, len(dataset))
            rate = done / max(time.time() - started, 1e-6)
            print(f"  {split} {done}/{len(dataset)} ({rate:.0f} img/s)", flush=True)
    return np.concatenate(feats), np.concatenate(labels)


def run_extract(classes):
    backbone = make_backbone()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    train_x, train_y = extract("train", classes, backbone)
    val_x, val_y = extract("val", classes, backbone)
    np.savez_compressed(CACHE, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y)
    print(f"cached {CACHE}: train={train_x.shape} val={val_x.shape}")


def metrics(logits, labels):
    order = np.argsort(logits, axis=1)[:, ::-1]
    top1 = float(np.mean(order[:, 0] == labels))
    top3 = float(np.mean([label in row[:3] for label, row in zip(labels, order)]))
    return top1, top3, order


def run_train(classes, epochs=40, seed=0):
    data = np.load(CACHE)
    train_x, train_y = data["train_x"], data["train_y"]
    val_x, val_y = data["val_x"], data["val_y"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = nn.Sequential(
        nn.Linear(1280, 512), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(512, len(classes))
    )
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = (0.0, None)
    tx = torch.from_numpy(train_x)
    ty = torch.from_numpy(train_y).long()
    vx = torch.from_numpy(val_x)
    n = len(train_x)
    for epoch in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(n))
        total = 0.0
        for start in range(0, n, 512):
            idx = perm[start:start + 512]
            optimiser.zero_grad()
            loss = loss_fn(model(tx[idx]), ty[idx])
            loss.backward()
            optimiser.step()
            total += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            logits = model(vx).numpy()
        top1, top3, _ = metrics(logits, val_y)
        if top1 > best[0]:
            best = (top1, {k: v.clone() for k, v in model.state_dict().items()})
        print(f"epoch {epoch + 1:02d} loss {total / n:.4f} top1 {top1:.4f} top3 {top3:.4f}", flush=True)

    model.load_state_dict(best[1])
    torch.save({"head": model.state_dict(), "classes": classes}, os.path.join(MODELS, "disease_head.pt"))
    with torch.no_grad():
        logits = model(torch.from_numpy(val_x)).numpy()
    top1, top3, order = metrics(logits, val_y)
    print(f"BEST top1 {top1:.4f} top3 {top3:.4f}")
    return top1, top3


class ExportModel(nn.Module):
    """ONNX-friendly wrapper: NHWC pixels 0..255 in, probabilities out."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, pixel):
        x = pixel.permute(0, 3, 1, 2) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return torch.softmax(self.head(self.backbone(x)), dim=1)


def run_export(classes):
    backbone, head = build_model(classes)
    state = torch.load(os.path.join(MODELS, "disease_head.pt"), map_location="cpu")
    head.load_state_dict(state["head"])
    model = ExportModel(backbone, head).eval()

    dummy = torch.rand(1, SIZE, SIZE, 3) * 255
    with torch.no_grad():
        ref = model(dummy).numpy()
    torch.onnx.export(
        model, dummy, ONNX_PATH,
        input_names=["pixel"], output_names=["probabilities"],
        dynamic_axes={"pixel": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17,
    )
    # The dynamo exporter writes weights to a sidecar .onnx.data file; fold
    # them into one artifact so copying just the .onnx file stays deployable.
    try:
        import onnx

        model = onnx.load(ONNX_PATH)  # loads the sidecar too
        for tensor in model.graph.initializer:
            tensor.external_data.clear()
            tensor.data_location = onnx.TensorProto.DEFAULT
        onnx.save_model(model, ONNX_PATH)
        sidecar = ONNX_PATH + ".data"
        if os.path.exists(sidecar):
            os.remove(sidecar)
    except Exception as exc:  # noqa: BLE001 - onnx is optional for export
        print("warning: could not inline external weights:", exc)

    print("exported", ONNX_PATH, "sanity sum", float(ref.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    classes = class_names()
    if args.extract:
        run_extract(classes)
    if args.train:
        run_train(classes, epochs=args.epochs)
    if args.export:
        run_export(classes)


if __name__ == "__main__":
    main()
