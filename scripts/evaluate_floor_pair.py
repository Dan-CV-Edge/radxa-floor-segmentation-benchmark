"""Evaluate four exported variants on the frozen ADE20K test split."""

import argparse
from collections import defaultdict
from pathlib import Path
import platform

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps

from floor_pair import (ROI, SEED, VARIANTS, counts, open_model, overlay, preprocess,
                        profile_operators, ratios, read_pair, read_rows, restore, save_csv, save_json,
                        session_options)


COUNT_FIELDS = ("tp", "fp", "fn", "zone_fp", "zone_non_floor")
METRICS = ("iou", "precision", "recall", "zone_false_floor")
COMPARISONS = (("gray3_fp32", "rgb_fp32"), ("gray3_int8", "rgb_int8"),
               ("rgb_int8", "rgb_fp32"), ("gray3_int8", "gray3_fp32"),
               ("gray3_fp32", "rgb_int8"))
LIGHTING_EXAMPLES = {"shadow": "ADE_val_00000458", "glare": "ADE_val_00000282",
                     "similar_luminance": "ADE_val_00000087"}


def metric_row(variant, values):
    return {"variant": variant, **dict(zip(COUNT_FIELDS, values)), **dict(zip(METRICS, ratios(values)))}


def figure(result, path):
    row, rgb, raw, masks, disagreement = result
    title = f"{row['id']}  {row['category']}   Gray FP32 / RGB INT8 disagreement: {disagreement:.1%}"
    reference = np.full((*raw.shape, 3), (24, 30, 40), dtype=np.uint8)
    reference[raw == 4] = (0, 210, 105)
    reference[raw == 0] = (144, 144, 144)
    panels = [("RGB", rgb), ("Gray x3", rgb.convert("L")),
              ("Reference mask and ROI", Image.fromarray(reference))]
    polygon = [(round(x * (rgb.width - 1)), round(y * (rgb.height - 1))) for x, y in ROI]
    ImageDraw.Draw(panels[-1][1]).line(polygon + polygon[:1], fill="yellow", width=2)
    for variant, mask in zip(VARIANTS, masks, strict=True):
        names = {"rgb_fp32": "RGB FP32", "rgb_int8": "RGB INT8 (mixed)",
                 "gray3_fp32": "Gray x3 FP32", "gray3_int8": "Gray x3 INT8 (mixed)"}
        panels.append((names[variant], overlay(rgb, raw, mask)))
    canvas = Image.new("RGB", (1320, 575), "#141a22")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    draw.text((14, 8), title, fill="white", font=font)
    for i, (label, panel) in enumerate(panels):
        x, y = 8 + (i % 4) * 328, 35 + (i // 4) * 250
        canvas.paste(ImageOps.contain(panel.convert("RGB"), (320, 220)), (x, y + 22))
        draw.text((x, y), label, fill="white", font=font)
    for i, (color, label) in enumerate((("#00d269", "True floor"), ("#ff3c37", "False floor"),
                                         ("#4691ff", "Missed floor"), ("#909090", "Ignore"),
                                         ("#ffff00", "ROI boundary"))):
        x = 14 + i * 165
        draw.rectangle((x, 548, x + 13, 561), fill=color)
        draw.text((x + 20, 545), label, fill="white", font=font)
    canvas.save(path)


def paired_results(matrix, rows, output):
    rng = np.random.default_rng(SEED)
    categories = defaultdict(list)
    for index, row in enumerate(rows):
        categories[row["category"]].append(index)
    category_totals = np.stack([matrix[indices].sum(axis=0) for indices in categories.values()])
    point = matrix.sum(axis=0)
    draws = np.empty((4000, len(VARIANTS), len(COUNT_FIELDS)), dtype=np.int64)
    for draw in draws:
        draw[:] = matrix[rng.integers(len(matrix), size=len(matrix))].sum(axis=0)
    category_draws = np.empty_like(draws)
    for draw in category_draws:
        draw[:] = category_totals[rng.integers(len(category_totals), size=len(category_totals))].sum(axis=0)
    stats = []
    for left, right in COMPARISONS:
        a, b = VARIANTS.index(left), VARIANTS.index(right)
        for index, name in ((0, "iou"), (3, "zone_false_floor")):
            differences = [(ratios(image[a])[index], ratios(image[b])[index]) for image in matrix]
            differences = np.array([x-y for x, y in differences if x is not None and y is not None]) * 100
            distribution = [100 * (ratios(draw[a])[index] - ratios(draw[b])[index]) for draw in draws]
            low, high = np.quantile(distribution, (.025, .975))
            category_distribution = [100 * (ratios(draw[a])[index] - ratios(draw[b])[index])
                                     for draw in category_draws]
            category_low, category_high = np.quantile(category_distribution, (.025, .975))
            stats.append({"left": left, "right": right, "metric": name,
                          "delta_pp": 100 * (ratios(point[a])[index] - ratios(point[b])[index]),
                          "ci_low_pp": low, "ci_high_pp": high, "defined_scenes": len(differences),
                          "category_ci_low_pp": category_low, "category_ci_high_pp": category_high,
                          "left_higher_scenes": np.count_nonzero(differences > 0),
                          "left_lower_scenes": np.count_nonzero(differences < 0),
                          "scene_delta_p10_pp": np.quantile(differences, .1),
                          "scene_delta_p50_pp": np.quantile(differences, .5),
                          "scene_delta_p90_pp": np.quantile(differences, .9)})
    save_csv(output / "paired.csv", stats)
    def interaction(values):
        rgb_fp32, rgb_int8, gray_fp32, gray_int8 = [ratios(variant)[0] for variant in values]
        return 100 * ((gray_int8 - gray_fp32) - (rgb_int8 - rgb_fp32))

    low, high = np.quantile([interaction(draw) for draw in draws], (.025, .975))
    save_json(output / "interaction.json",
              {"delta_pp": interaction(point), "ci_low_pp": float(low), "ci_high_pp": float(high)})
    grouped = []
    for category, indices in sorted(categories.items()):
        for variant, values in zip(VARIANTS, matrix[indices].sum(axis=0), strict=True):
            grouped.append({"category": category, "scenes": len(indices), **metric_row(variant, values)})
    save_csv(output / "by_category.csv", grouped)


def evaluate(args):
    rows = read_rows(args.split, "test")
    sessions = []
    for name in VARIANTS:
        options = session_options()
        options.enable_profiling = True
        options.profile_file_prefix = str((args.output / f"ort_{name}").resolve())
        sessions.append(open_model(args.weights / f"{name}.onnx", options))
    matrix, per_frame, ranks = [], [], []

    def run(row):
        rgb, raw = read_pair(args.data, row)
        inputs = {color: preprocess(rgb, color)[None] for color in ("rgb", "gray3")}
        masks = [restore(session.run(None, {"image": inputs[variant.split("_")[0]]})[0][0], rgb.size)
                 for variant, session in zip(VARIANTS, sessions, strict=True)]
        disagreement = np.count_nonzero((masks[1] != masks[2]) & (raw != 0)) / max(1, np.count_nonzero(raw))
        return row, rgb, raw, masks, disagreement

    # Capture one inference per model to verify actual CPU quantized operators.
    run(rows[0])
    execution = {variant: profile_operators(session)
                 for variant, session in zip(VARIANTS, sessions, strict=True)}
    for variant, operators in execution.items():
        if variant.endswith("int8") and not any(op == "QLinearConv" for _, op in operators):
            raise RuntimeError(f"No quantized convolution executed for {variant}")
    save_json(args.output / "execution.json", {"platform": platform.platform(),
              "architecture": platform.machine(), "onnxruntime": ort.__version__, "operators": execution})

    for index, row in enumerate(rows):
        _, _, raw, masks, disagreement = run(row)
        values = np.stack([counts(raw, mask) for mask in masks])
        matrix.append(values)
        for variant, scores in zip(VARIANTS, values, strict=True):
            per_frame.append({**row, **metric_row(variant, scores)})
        if np.any(raw == 4):
            ranks.append((disagreement, index))
    matrix = np.stack(matrix)
    save_csv(args.output / "per_frame.csv", per_frame)
    save_csv(args.output / "quality.csv", [
        metric_row(variant, values) for variant, values in zip(VARIANTS, matrix.sum(axis=0), strict=True)])
    paired_results(matrix, rows, args.output)
    ranks.sort()
    examples = []
    ranked_examples = zip(("median_low", "median", "median_high", "max_3", "max_2", "max_1"),
                          ranks[len(ranks)//2 - 1:len(ranks)//2 + 2] + ranks[-3:], strict=True)
    chosen = [(name, rows[index]) for name, (_, index) in ranked_examples]
    by_id = {row["id"]: row for row in rows}
    chosen.extend((name, by_id[frame]) for name, frame in LIGHTING_EXAMPLES.items() if frame in by_id)
    for name, selected in chosen:
        row, rgb, raw, masks, disagreement = run(selected)
        filename = f"{name}_{row['id']}.jpg"
        figure((row, rgb, raw, masks, disagreement), args.output / filename)
        examples.append({**row, "rule": name, "disagreement": disagreement, "file": filename})
    save_csv(args.output / "figures.csv", examples)


def diagnose_rgb_ptq(args):
    fp32 = open_model(args.weights / "rgb_fp32.onnx", session_options())
    quantized = args.weights / "rgb_int8.onnx"
    optimized = open_model(quantized, session_options())
    options = session_options()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    unoptimized = open_model(quantized, options)
    diagnostic = []
    for row in read_rows(args.split, "validation"):
        rgb, raw = read_pair(args.data, row)
        if not np.any(raw == 4):
            continue
        x = preprocess(rgb, "rgb")[None]
        masks = [restore(session.run(None, {"image": x})[0][0], rgb.size)
                 for session in (fp32, optimized, unoptimized)]
        iou = [ratios(counts(raw, mask))[0] for mask in masks]
        diagnostic.append({"id": row["id"], "iou_fp32": iou[0],
                           "iou_int8_optimized": iou[1], "iou_int8_unoptimized": iou[2],
                           "int8_mask_disagreement_opt_vs_no_opt": np.mean(masks[1] != masks[2])})
    save_csv(args.output / "ptq_validation_diagnostic.csv", diagnostic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", type=Path, default=Path("results/floor_pair"))
    parser.add_argument("--output", type=Path, default=Path("results/floor_pair"))
    parser.add_argument("--weights", type=Path, default=Path("weights/floor_pair"))
    parser.add_argument("--diagnose-rgb-ptq", action="store_true",
                        help="Compare RGB variants and ORT optimization modes on validation only")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.diagnose_rgb_ptq:
        diagnose_rgb_ptq(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
