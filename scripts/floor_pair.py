"""Reproduce the paired LR-ASPP floor experiment and evaluate CPU deployments."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import cv2
import numpy as np
from PIL import Image


WIDTH, HEIGHT = 384, 224
SEED = 42
COLORS = ("rgb", "gray3")
VARIANTS = tuple(f"{color}_{precision}" for color in COLORS for precision in ("fp32", "int8"))
ROI = ((0.35, 0.60), (0.65, 0.60), (0.90, 1.00), (0.10, 1.00))
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(root, output):
    categories = dict(line.split(maxsplit=1) for line in
                      (root / "sceneCategories.txt").read_text().splitlines() if line.strip())

    def entries(split):
        return [
            {"id": path.stem, "scene": path.stem, "category": categories[path.stem],
             "image": path.relative_to(root).as_posix(),
             "mask": f"annotations/{split}/{path.stem}.png"}
            for path in sorted((root / "images" / split).glob("*.jpg"))
        ]

    candidates = entries("training")
    test = entries("validation")
    if (len(candidates), len(test)) != (20210, 2000):
        raise ValueError("Expected complete ADEChallengeData2016")
    random.Random(SEED).shuffle(candidates)
    train, validation = candidates[:3200], candidates[3200:3600]
    seen = {}
    excluded = []

    def deduplicate(rows, name):
        kept = []
        for row in rows:
            with (root / row["image"]).open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest in seen:
                excluded.append({"split": name, "id": row["id"], "same_as": seen[digest]})
            else:
                seen[digest] = {"split": name, "id": row["id"]}
                kept.append(row)
        return kept

    # Keep the frozen training set and exclude exact copies from evaluation.
    deduplicate(train, "train")
    validation = deduplicate(validation, "validation")
    test = deduplicate(test, "test")
    split = {"train": train, "validation": validation, "test": test}
    for name, rows in split.items():
        if any(not (root / row["mask"]).is_file() for row in rows):
            raise ValueError(f"Missing masks in {name}")
        save_csv(output / f"{name}.csv", rows)
    save_csv(output / "calibration.csv", random.Random(SEED + 1).sample(train, 100))
    save_json(output / "split_audit.json",
              {"counts": {name: len(rows) for name, rows in split.items()}, "identical_files": excluded})
    save_json(output / "protocol.json", {
        "seed": SEED, "size_wh": [WIDTH, HEIGHT], "class_ids": {"floor": 4, "ignore": 0},
        "architecture": "torchvision lraspp_mobilenet_v3_large, 2 classes",
        "input_layout": "NCHW RGB or replicated Gray; FP32 ImageNet normalization",
        "input_mean": [0.485, 0.456, 0.406], "input_std": [0.229, 0.224, 0.225],
        "resize": "Pillow bilinear image; OpenCV nearest exact training labels; bilinear logit difference for output",
        "roi_normalized": ROI, "epochs": 8, "batch": 24, "optimizer": "AdamW",
        "lr": 0.0003, "weight_decay": 0.0001, "lr_schedule": "constant",
        "augmentation": "horizontal flip p=.5", "training_precision": "CUDA AMP, FP16 autocast",
        "backbone_initial": "MobileNet_V3_Large_Weights.IMAGENET1K_V1",
        "checkpoint_rule": "maximum validation floor IoU at original annotation size",
        "onnx_opset": 17, "quantization": "static QDQ MinMax Conv, symmetric per-channel S8 weights, symmetric per-tensor S8 activations",
        "gray": "Pillow RGB to L: rounded BT.601 luma, then repeat to three channels",
    })


def read_rows(output, name):
    with (output / f"{name}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_pair(root, row):
    with Image.open(root / row["image"]) as image, Image.open(root / row["mask"]) as mask:
        rgb = image.convert("RGB")
        raw = np.array(mask)
    if raw.shape != (rgb.height, rgb.width) or raw.min() < 0 or raw.max() > 150:
        raise ValueError(f"Unexpected ADE mask for {row['id']}")
    return rgb, raw


def convert_input(rgb, color):
    if color == "gray1":
        return rgb.convert("L")
    if color == "gray3":
        return rgb.convert("L").convert("RGB")
    return rgb


def normalize_input(image, color):
    array = np.asarray(image, dtype=np.float32) / 255.0
    if color == "gray1":
        return np.ascontiguousarray(((array - MEAN[1]) / STD[1])[None])
    return np.ascontiguousarray(((array - MEAN) / STD).transpose(2, 0, 1))


def preprocess(rgb, color):
    image = convert_input(rgb, color).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    return normalize_input(image, color)


def restore(logits, size):
    if logits.shape != (2, HEIGHT, WIDTH) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError(f"Unexpected output: {logits.shape}, {logits.dtype}")
    # Interpolate the logit difference before argmax. Ties belong to non-floor.
    return cv2.resize(logits[1] - logits[0], size, interpolation=cv2.INTER_LINEAR) > 0


def counts(raw, prediction):
    floor = raw == 4
    negative = (raw != 0) & ~floor
    h, w = raw.shape
    zone = np.zeros_like(raw, dtype=np.uint8)
    polygon = np.rint(np.array(ROI) * [w - 1, h - 1]).astype(np.int32)
    cv2.fillConvexPoly(zone, polygon, 1)
    return np.array([
        np.count_nonzero(prediction & floor), np.count_nonzero(prediction & negative),
        np.count_nonzero(~prediction & floor), np.count_nonzero(prediction & negative & zone),
        np.count_nonzero(negative & zone),
    ], dtype=np.int64)


def ratios(values):
    tp, fp, fn, zone_fp, zone_negative = values
    return [n / d if d else None for n, d in
            ((tp, tp + fp + fn), (tp, tp + fp), (tp, tp + fn), (zone_fp, zone_negative))]


class TrainingFrames:
    def __init__(self, data, rows, color):
        self.data = data
        self.rows = rows
        self.color = color

    def __getitem__(self, sample):
        index, flip = sample
        rgb, raw = read_pair(self.data, self.rows[index])
        if flip:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            raw = np.fliplr(raw)
        raw = cv2.resize(raw, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST_EXACT)
        target = np.where(raw == 0, 255, raw == 4).astype(np.uint8)
        return preprocess(rgb, self.color), target


def init_loading_worker(_worker_id):
    cv2.setNumThreads(1)


def single_channel_stem(model, transfer_weights):
    import torch
    from torch import nn

    stem = model.backbone["0"]
    original = stem[0]
    kernel = nn.Conv2d(1, original.out_channels, original.kernel_size,
                       stride=original.stride, padding=original.padding, bias=False)
    if transfer_weights:
        # Fold the three affine normalizations into the kernel and its following BN.
        # The constant correction matches the interior; padded pixels can differ.
        with torch.no_grad():
            scales = torch.as_tensor(STD[1] / STD).view(1, 3, 1, 1)
            offsets = torch.as_tensor((MEAN[1] - MEAN) / STD).view(1, 3, 1, 1)
            kernel.weight.copy_((original.weight * scales).sum(dim=1, keepdim=True))
            stem[1].running_mean.sub_((original.weight * offsets).sum(dim=(1, 2, 3)))
    stem[0] = kernel


def validation_metrics(model, data, rows, color, batch_size):
    import torch

    model.eval()
    totals = np.zeros(5, dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            pairs = [read_pair(data, row) for row in rows[start:start + batch_size]]
            x = torch.from_numpy(np.stack([preprocess(rgb, color) for rgb, _ in pairs])).cuda()
            for (rgb, raw), logits in zip(pairs, model(x)["out"].cpu().numpy(), strict=True):
                totals += counts(raw, restore(logits, rgb.size))
    return dict(zip(("iou", "precision", "recall", "zone_false_floor"), ratios(totals), strict=True))


def train(args):
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large

    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    gray1 = args.color == "gray1"
    model = lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=None if gray1 else MobileNet_V3_Large_Weights.IMAGENET1K_V1,
        num_classes=2)
    if gray1:
        checkpoint = torch.load(args.init_gray3, map_location="cpu", weights_only=True)
        if checkpoint["color"] != "gray3":
            raise ValueError("Gray1 initialization requires a Gray3 checkpoint")
        model.load_state_dict(checkpoint["model"])
        single_channel_stem(model, transfer_weights=True)
    model = model.to(device="cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00003 if gray1 else .0003, weight_decay=.0001)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss(ignore_index=255)
    rng = random.Random(SEED)
    split = args.split or args.output
    train_rows = read_rows(split, "train")
    val_rows = read_rows(split, "validation")
    if args.smoke:
        train_rows, val_rows = train_rows[:24], val_rows[:8]
    indices = list(range(len(train_rows)))
    samples = []
    loader = torch.utils.data.DataLoader(
        TrainingFrames(args.data, train_rows, args.color),
        sampler=samples, batch_size=args.batch_size, num_workers=args.workers,
        persistent_workers=args.workers > 0, pin_memory=True,
        worker_init_fn=init_loading_worker, generator=torch.Generator().manual_seed(SEED),
    )
    best = -1
    epochs_without_improvement = 0
    log = []
    train_csv = args.output / f"training_{args.color}.csv"
    weights_path = args.weights / f"{args.color}.pt"
    if gray1:
        started = perf_counter()
        metrics = validation_metrics(model, args.data, val_rows, args.color, args.batch_size)
        best = metrics["iou"]
        log.append({"epoch": 0, "train_loss": None, **metrics, "train_seconds": 0,
                    "epoch_seconds": round(perf_counter() - started, 3)})
        save_csv(train_csv, log)
        torch.save({"model": model.state_dict(), "color": args.color, "epoch": 0, "iou": float(best)},
                   weights_path)
        print(args.color, log[-1], flush=True)
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        started = perf_counter()
        model.train()
        rng.shuffle(indices)
        samples[:] = [(index, rng.random() < .5) for index in indices]
        total_loss = torch.zeros((), device="cuda")
        for batch, labels in loader:
            x = batch.to(device="cuda", memory_format=torch.channels_last, non_blocking=True)
            y = labels.to("cuda", dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = loss_fn(model(x)["out"], y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach()
        train_loss = total_loss.item() / len(loader)
        train_seconds = perf_counter() - started
        metrics = validation_metrics(model, args.data, val_rows, args.color, args.batch_size)
        iou = metrics["iou"]
        log.append({"epoch": epoch, "train_loss": train_loss, **metrics,
                    "train_seconds": round(train_seconds, 3), "epoch_seconds": round(perf_counter() - started, 3)})
        save_csv(train_csv, log)
        print(args.color, log[-1], flush=True)
        if iou > best:
            best = iou
            epochs_without_improvement = 0
            torch.save({"model": model.state_dict(), "color": args.color, "epoch": epoch, "iou": float(iou)},
                       weights_path)
        else:
            epochs_without_improvement += 1
            if args.patience is not None and epochs_without_improvement >= args.patience:
                print(f"{args.color}: stopping at epoch {epoch} after {args.patience} epochs "
                      f"without improving validation floor IoU (best {best:.4f})", flush=True)
                break


def export(args):
    import onnx
    import torch
    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large

    class Logits(torch.nn.Module):
        def __init__(self, source):
            super().__init__()
            self.source = source

        def forward(self, image):
            return self.source(image)["out"]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rows = iter(calibration)

        def get_next(self):
            row = next(self.rows, None)
            return None if row is None else {"image": preprocess(read_pair(args.data, row)[0], color)[None]}

    torch.set_num_threads(2)
    options = session_options()
    split = args.split or args.output
    calibration = read_rows(split, "calibration")
    if args.smoke:
        calibration = calibration[:8]
    samples = read_rows(split, "validation")[:8]
    quant_types = {"int8": QuantType.QInt8, "int16": QuantType.QInt16, "uint8": QuantType.QUInt8}
    checks = []
    severe = []
    for color in (args.color,) if args.color else COLORS:
        checkpoint = torch.load(args.weights / f"{color}.pt", map_location="cpu", weights_only=True)
        if checkpoint["color"] != color:
            raise ValueError("Checkpoint preprocessing mismatch")
        source = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
        if color == "gray1":
            single_channel_stem(source, transfer_weights=False)
        source.load_state_dict(checkpoint["model"])
        model = Logits(source).eval()
        fp32 = args.weights / f"{color}_fp32.onnx"
        shaped = args.weights / f"{color}_shaped.onnx"
        channels = 1 if color == "gray1" else 3
        torch.onnx.export(model, torch.zeros(1, channels, HEIGHT, WIDTH), fp32, dynamo=False,
                          opset_version=17, input_names=["image"], output_names=["logits"])
        artifacts = {f"{color}_fp32": fp32}
        if not args.fp32_only:
            quant_pre_process(fp32, shaped, skip_optimization=True)
        for precision in () if args.fp32_only else args.quantize:
            name = f"{color}_{precision}"
            artifact = args.weights / f"{name}.onnx"
            quant_type = quant_types[precision]
            symmetric = precision != "uint8"
            quant_input = shaped
            if precision == "int16":
                quant_input = onnx.version_converter.convert_version(onnx.load(shaped), 21)
            extra_options = {"WeightSymmetric": symmetric, "ActivationSymmetric": symmetric}
            if precision == "int16":
                # Products of INT16 scales can make bias values overflow INT32.
                extra_options["QuantizeBias"] = False
            elif precision == "uint8":
                # Keep near-constant channels from underflowing the INT32 bias scale.
                extra_options["MinimumRealRange"] = 0.01
            quantize_static(quant_input, artifact, Reader(), quant_format=QuantFormat.QDQ,
                            activation_type=quant_type, weight_type=quant_type,
                            per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                            op_types_to_quantize=["Conv"],
                            extra_options=extra_options)
            artifacts[name] = artifact
        for name, artifact in artifacts.items():
            onnx.checker.check_model(artifact)
            runtime = open_model(artifact, options, channels)
            for row in samples:
                rgb, raw = read_pair(args.data, row)
                x = preprocess(rgb, color)[None]
                with torch.inference_mode():
                    reference = model(torch.from_numpy(x)).numpy()[0]
                actual = runtime.run(None, {"image": x})[0][0]
                if artifact == fp32:
                    np.testing.assert_allclose(actual, reference, atol=2e-4, rtol=2e-4)
                prediction = restore(actual, rgb.size)
                baseline = restore(reference, rgb.size)
                checks.append({"variant": name, "id": row["id"],
                               "max_logit_error": float(np.max(np.abs(actual - reference))),
                               "mask_disagreement": float(np.mean(prediction != baseline))})
                if artifact != fp32 and np.mean(prediction != baseline) > .20:
                    severe.append(f"{name}, {row['id']}")
                if args.smoke or np.mean(prediction != baseline) > .20:
                    overlay(rgb, raw, prediction).save(args.output / f"{name}_{row['id']}.png")
    save_csv(args.output / "export_checks.csv", checks)
    if severe:
        raise ValueError("Quantized export changed over 20% of pixels: " + "; ".join(severe))


def session_options():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return options


def open_model(path, options, channels=3):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    if model_input.name != "image" or model_input.shape != [1, channels, HEIGHT, WIDTH]:
        raise ValueError(f"Unexpected input for {path}")
    return session


def profile_operators(session):
    path = Path(session.end_profiling())
    events = json.loads(path.read_text(encoding="utf-8"))
    operators = sorted({(event["args"]["provider"], event["args"]["op_name"])
                        for event in events if "provider" in event.get("args", {})})
    path.unlink()
    return operators


def overlay(rgb, raw, prediction):
    pixels = np.array(rgb)
    floor = raw == 4
    valid = raw != 0
    for region, color in ((floor & prediction, [0, 210, 105]),
                          (valid & ~floor & prediction, [255, 60, 55]),
                          (floor & ~prediction, [70, 145, 255]),
                          (~valid, [144, 144, 144])):
        pixels[region] = np.round(pixels[region] * .38 + np.asarray(color) * .62).astype(np.uint8)
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "export"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path,
                        help="Directory to read dataset CSVs from (default: --output)")
    parser.add_argument("--weights", type=Path, default=Path("weights/floor_pair"))
    parser.add_argument("--color", choices=(*COLORS, "gray1"))
    parser.add_argument("--init-gray3", type=Path, help="Trained Gray3 checkpoint for Gray1 fine-tuning")
    parser.add_argument("--epochs", type=int, default=8, help="Maximum training epochs (default: 8)")
    parser.add_argument("--patience", type=int,
                        help="Stop after this many epochs without improving validation floor IoU")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel training data loaders (default: 0)")
    parser.add_argument("--batch-size", type=int, default=24,
                        help="Batch size for training and validation (default: 24)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fp32-only", action="store_true", help="Export FP32 ONNX for an external quantizer")
    parser.add_argument("--quantize", choices=("int8", "int16", "uint8"), nargs="+", default=["int8"],
                        help="ONNX export quantization formats (default: int8)")
    args = parser.parse_args()
    if args.stage == "train" and args.color is None:
        parser.error("train requires --color")
    if args.stage == "train" and args.color == "gray1" and args.init_gray3 is None:
        parser.error("Gray1 training requires --init-gray3")
    if args.epochs < 1 or (args.patience is not None and args.patience < 1):
        parser.error("--epochs and --patience must be positive")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    args.weights.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.data, args.output)
    elif args.stage == "train":
        train(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
