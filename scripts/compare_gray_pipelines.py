"""Compare early RGB expansion, late RGB expansion and native grayscale on VIPLite."""

import argparse
import ctypes as ct
from itertools import permutations
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import cv2
import numpy as np
from PIL import Image

from benchmark_floor_npu import Runner
from floor_pair import HEIGHT, WIDTH, counts, normalize_input, ratios, read_pair, read_rows, restore, save_csv, save_json
from profile_floor_npu import METRICS, profile_frame, state


PRECISIONS = ("int16", "uint8")
COLORS = {"A": "gray3", "B": "gray3", "C": "gray1"}
FIELDS = ("tp", "fp", "fn", "zone_fp", "zone_non_floor")
QUALITY = ("iou", "precision", "recall", "zone_false_floor")
PAIRS = (("A", "B"), ("B", "C"), ("A", "C"))
STATS = ("mean", "median", "p95")
STAGES = (*METRICS, "replicate_ms")


def prepare_gray(rgb, variant, start=None):
    gray = rgb.convert("L")
    converted = perf_counter_ns()
    image = gray.convert("RGB") if variant == "A" else gray
    before_resize = perf_counter_ns()
    image = image.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    resized = perf_counter_ns()
    if variant == "B":
        image = image.convert("RGB")
    ready = perf_counter_ns()
    if start is None:
        return image, ready, {}
    replicate = {"A": before_resize - converted, "B": ready - resized, "C": 0}
    return image, ready, dict(color_ms=(converted - start) / 1e6,
                              resize_ms=(resized - before_resize) / 1e6,
                              replicate_ms=replicate[variant] / 1e6,
                              preparation_other_ms=(ready - converted
                                                    - (resized - before_resize) - replicate[variant]) / 1e6)


def open_runner(root, variant, precision):
    return Runner(root / "floor_npu_runner.so", root / f"{COLORS[variant]}_{precision}.nb")


def compare_ab(root, precision, rows):
    runner = open_runner(root, "A", precision)
    measurement = np.empty((len(rows), 2, len(FIELDS)), dtype=np.int64)
    equivalence = []
    try:
        for index, row in enumerate(rows):
            rgb, raw = read_pair(root, row)
            a, b = [prepare_gray(rgb, variant)[0] for variant in "AB"]
            x, y = [runner.quantize(normalize_input(image, "gray3")) for image in (a, b)]
            mask_a, mask_b = [restore(runner.run_quantized(tensor)[0], rgb.size) for tensor in (x, y)]
            changed = np.count_nonzero(x != y)
            mask_changed = np.count_nonzero(mask_a != mask_b)
            entry = dict(id=row["id"], tensor_equal=not changed, mask_equal=not mask_changed,
                         tensor_changed_fraction=changed / x.size, mask_changed_fraction=mask_changed / mask_a.size,
                         tensor_max_integer_delta=0, resized_gray_changed_fraction=None, resized_gray_max_delta=None)
            if changed:
                entry["tensor_max_integer_delta"] = int(np.max(np.abs(x.astype(np.int32) - y)))
            if changed or mask_changed:
                delta = np.asarray(a.getchannel("R"), dtype=np.int16) - np.asarray(b.getchannel("R"), dtype=np.int16)
                entry.update(resized_gray_changed_fraction=np.count_nonzero(delta) / delta.size,
                             resized_gray_max_delta=int(np.max(np.abs(delta))))
            equivalence.append(entry)
            measurement[index, 0] = counts(raw, mask_a)
            measurement[index, 1] = counts(raw, mask_b)
            if (index + 1) % 500 == 0:
                print(f"{precision} A/B: {index + 1}/{len(rows)}", flush=True)
    finally:
        runner.close()
    return measurement, equivalence


def measure_c(root, precision, rows):
    runner = open_runner(root, "C", precision)
    measurement = np.empty((len(rows), len(FIELDS)), dtype=np.int64)
    try:
        for index, row in enumerate(rows):
            rgb, raw = read_pair(root, row)
            image = prepare_gray(rgb, "C")[0]
            logits, _ = runner.run(normalize_input(image, "gray1"))
            measurement[index] = counts(raw, restore(logits, rgb.size))
            if (index + 1) % 500 == 0:
                print(f"{precision} C: {index + 1}/{len(rows)}", flush=True)
    finally:
        runner.close()
    return measurement


def bootstrap(matrix, draws):
    sums = np.empty((draws, 3, len(FIELDS)), dtype=np.int64)
    rng = np.random.default_rng(42)
    for draw in sums:
        draw[:] = matrix[rng.integers(len(matrix), size=len(matrix))].sum(axis=0)
    tp, fp, fn, zone_fp, zone_background = sums.transpose(2, 0, 1)
    distributions = {"iou": tp / (tp + fp + fn), "zone_false_floor": zone_fp / zone_background}
    point = dict(zip("ABC", [dict(zip(QUALITY, ratios(v))) for v in matrix.sum(axis=0)]))
    for left, right in PAIRS:
        for metric, distribution in distributions.items():
            trial = distribution[:, "ABC".index(right)] - distribution[:, "ABC".index(left)]
            lo, hi = np.quantile(trial * 100, (.025, .975))
            yield dict(comparison=f"{right}-{left}", metric=metric, draws=draws,
                       delta_pp=(point[right][metric] - point[left][metric]) * 100, ci_low_pp=lo, ci_high_pp=hi)


def quality(args):
    rows = read_rows(args.root, "test")[:args.limit]
    metrics, intervals, comparisons = [], [], []
    for precision in PRECISIONS:
        ab, equivalence = compare_ab(args.root, precision, rows)
        save_csv(args.output / f"equivalence_{precision}.csv", equivalence)
        print(f"{precision}: {sum(r['tensor_equal'] for r in equivalence)} equal tensors, "
              f"{sum(r['mask_equal'] for r in equivalence)} equal masks / {len(rows)}", flush=True)
        c = measure_c(args.root, precision, rows)
        matrix = np.concatenate((ab, c[:, None, :]), axis=1)
        by_frame = [dict(id=row["id"], **dict(zip(FIELDS, matrix[i, j])), variant=variant)
                    for i, row in enumerate(rows) for j, variant in enumerate("ABC")]
        save_csv(args.output / f"quality_frames_{precision}.csv", by_frame)
        for variant, values in zip("ABC", matrix.sum(axis=0)):
            metrics.append(dict(quantization=precision, variant=variant, frames=len(rows), **dict(zip(FIELDS, values)),
                                **dict(zip(QUALITY, ratios(values)))))
        if args.limit is None:
            intervals.extend(dict(precision=precision, **entry) for entry in bootstrap(matrix, args.draws))
        comparisons.append(dict(precision=precision, frames=len(rows),
                                tensors_equal=sum(r["tensor_equal"] for r in equivalence),
                                masks_equal=sum(r["mask_equal"] for r in equivalence),
                                max_tensor_changed_fraction=max(r["tensor_changed_fraction"] for r in equivalence),
                                max_tensor_integer_delta=max(r["tensor_max_integer_delta"] for r in equivalence),
                                max_mask_changed_fraction=max(r["mask_changed_fraction"] for r in equivalence)))
        save_csv(args.output / "quality.csv", metrics)
        save_csv(args.output / "equivalence_summary.csv", comparisons)
        if intervals:
            save_csv(args.output / "quality_bootstrap.csv", intervals)


def timing_worker(args):
    rows = read_rows(args.manifest.parent, args.manifest.stem)[:args.limit]
    runner = open_runner(args.root, args.variant, args.precision)
    call = runner.api.floor_npu_run_profiled
    call.argtypes = (*runner.api.floor_npu_run.argtypes, ct.POINTER(ct.c_double))
    npu, transfer = ct.c_double(), (ct.c_double * 2)()

    def measure(row):
        rgb, _ = read_pair(args.root, row)
        return profile_frame(runner, rgb, COLORS[args.variant], call, npu, transfer,
                             preparation=lambda image, start: prepare_gray(image, args.variant, start))

    try:
        for row in rows[:args.warmup]:
            measure(row)
        before = state()
        frames = [dict(id=row["id"], **measure(row)) for row in rows]
        after = state()
    finally:
        runner.close()
    save_csv(args.output / "frames.csv", frames)
    save_json(args.output / "state.json", dict(before=before, after=after))
    summary = {"variant": args.variant, "frames": len(frames)}
    for key in (*STAGES, "preparation_other_ms"):
        values = [frame[key] for frame in frames]
        summary.update({f"{key}_mean": float(np.mean(values)), f"{key}_median": float(np.median(values)),
                        f"{key}_p95": float(np.percentile(values, 95))})
    save_csv(args.output / "summary.csv", [summary])


def summarize_latency(output, runs):
    contrasts = []
    for precision in PRECISIONS:
        for block in range(1, 7):
            group = {r["variant"]: r for r in runs if r["precision"] == precision and r["block"] == block}
            for left, right in PAIRS:
                contrasts.append(dict(precision=precision, block=block, comparison=f"{left}-{right}",
                                      **{f"{stage}_{stat}": float(group[left][f"{stage}_{stat}"])
                                         - float(group[right][f"{stage}_{stat}"])
                                         for stage in (*STAGES, "preparation_other_ms") for stat in STATS}))
    save_csv(output / "latency_pairs.csv", contrasts)
    summary = []
    for precision in PRECISIONS:
        for left, right in PAIRS:
            comparison = f"{left}-{right}"
            group = [r for r in contrasts if r["precision"] == precision and r["comparison"] == comparison]
            for stage in (*STAGES, "preparation_other_ms"):
                for stat in STATS:
                    values = [r[f"{stage}_{stat}"] for r in group]
                    summary.append(dict(precision=precision, comparison=comparison, stage=stage, statistic=stat,
                                        blocks=len(values), mean_delta_ms=np.mean(values),
                                        sd_delta_ms=np.std(values, ddof=1),
                                        min_delta_ms=min(values), max_delta_ms=max(values)))
    save_csv(output / "latency_contrasts.csv", summary)


def latency(args):
    rows = read_rows(args.manifest.parent, args.manifest.stem)[:args.limit]
    if args.limit is None and (len(rows) != 256 or len({row["id"] for row in rows}) != 256):
        raise ValueError("The benchmark requires the frozen 256-frame manifest")
    order = list(permutations("ABC"))
    save_json(args.output / "protocol.json",
              {"frames_per_run": len(rows), "warmup_per_run": args.warmup, "decoding_included": False,
               "threshold": 0.5, "int16_order": order, "uint8_order": order[::-1],
               "model_sha256": {f"{color}_{precision}": subprocess.check_output(
                   ["sha256sum", args.root / f"{color}_{precision}.nb"], text=True).split()[0]
                   for color in ("gray1", "gray3") for precision in PRECISIONS}})
    runs = []
    for block, variants in enumerate(order, start=1):
        precisions = PRECISIONS if block % 2 else PRECISIONS[::-1]
        for precision in precisions:
            sequence = variants if precision == "int16" else order[-block]
            for position, variant in enumerate(sequence, start=1):
                folder = args.output / f"block_{block:02d}_{precision}_{position}_{variant}"
                print(f"Block {block}/6, {precision}, {position}/3: {variant}", flush=True)
                command = [sys.executable, __file__, "worker", "--root", str(args.root), "--output", str(folder),
                           "--manifest", str(args.manifest), "--variant", variant, "--precision", precision,
                           "--warmup", str(args.warmup)]
                if args.limit is not None:
                    command += ["--limit", str(args.limit)]
                subprocess.run(command, check=True)
                result, = read_rows(folder, "summary")
                runs.append(dict(block=block, position=position, precision=precision, **result))
                save_csv(args.output / "latency_runs.csv", runs)
    summarize_latency(args.output, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("quality", "latency", "worker"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--variant", choices=COLORS)
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    {"quality": quality, "latency": latency, "worker": timing_worker}[args.stage](args)


if __name__ == "__main__":
    main()
