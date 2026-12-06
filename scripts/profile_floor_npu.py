"""Profile paired Gray1/Gray3 VIPLite runs with balanced launch order."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

import cv2
import numpy as np
from PIL import Image

from benchmark_floor_npu import Runner
from floor_pair import HEIGHT, WIDTH, convert_input, normalize_input, read_pair, read_rows, restore, save_csv, save_json


VARIANTS = ("gray1_int16", "gray3_int16", "gray1_uint8", "gray3_uint8")
STAGES = ("color_ms", "resize_ms", "normalize_ms", "quantize_ms", "upload_ms", "npu_ms",
          "download_ms", "dequantize_ms", "restore_ms", "other_ms")
METRICS = (*STAGES, "prepare_ms", "transfer_ms", "postprocess_ms", "frame_ms")


def profile_frame(runner, rgb, color, call, npu, transfer, preparation=None):
    start = perf_counter_ns()
    if preparation is None:
        image = convert_input(rgb, color)
        converted = perf_counter_ns()
        image = image.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        resized = perf_counter_ns()
        preparation_times = {"color_ms": (converted - start) / 1e6, "resize_ms": (resized - converted) / 1e6}
    else:
        image, resized, preparation_times = preparation(rgb, start)
    tensor = normalize_input(image, color)
    normalized = perf_counter_ns()
    quantized = runner.quantize(tensor)
    prepared = perf_counter_ns()
    if call(runner.handle, quantized.ctypes.data, quantized.nbytes, runner.output.ctypes.data, npu, transfer):
        raise RuntimeError(runner.error())
    received = perf_counter_ns()
    logits = runner.dequantize()
    dequantized = perf_counter_ns()
    restore(logits, rgb.size)
    finished = perf_counter_ns()
    upload, download = transfer
    dispatch = (received - prepared) / 1e6
    return dict(**preparation_times, normalize_ms=(normalized - resized) / 1e6,
                quantize_ms=(prepared - normalized) / 1e6,
                upload_ms=upload, npu_ms=npu.value, download_ms=download,
                dequantize_ms=(dequantized - received) / 1e6, restore_ms=(finished - dequantized) / 1e6,
                other_ms=dispatch - upload - npu.value - download, prepare_ms=(prepared - start) / 1e6,
                transfer_ms=upload + download, postprocess_ms=(finished - received) / 1e6,
                frame_ms=(finished - start) / 1e6)


def state():
    return {
        "temperature_millidegrees": {p.parent.name + "_" + (p.parent / "type").read_text().strip():
                                    int(p.read_text()) for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")},
        "cpu_freq_khz": {p.parent.name: int(p.read_text()) for p in
                         Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq")},
        "cpu_governor": {p.parent.name: p.read_text().strip() for p in
                         Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor")},
        "load_average": os.getloadavg(),
    }


def worker(args):
    cv2.setNumThreads(1)
    rows = read_rows(args.manifest.parent, args.manifest.stem)
    color = args.worker.split("_")[0]
    runner = Runner(args.root / "floor_npu_runner.so", args.root / f"{args.worker}.nb")
    call = runner.api.floor_npu_run_profiled
    call.argtypes = (*runner.api.floor_npu_run.argtypes, ct.POINTER(ct.c_double))
    npu, transfer = ct.c_double(), (ct.c_double * 2)()
    metrics = []
    try:
        for row in rows[:args.warmup]:
            rgb, _ = read_pair(args.root, row)
            profile_frame(runner, rgb, color, call, npu, transfer)
        before = state()
        for row in rows:
            rgb, _ = read_pair(args.root, row)
            metrics.append({"id": row["id"], **profile_frame(runner, rgb, color, call, npu, transfer)})
        after = state()
    finally:
        runner.close()
    save_csv(args.output / "frames.csv", metrics)
    save_json(args.output / "state.json", {"before": before, "after": after})
    summary = {"variant": args.worker, "frames": len(metrics)}
    for key in METRICS:
        values = [row[key] for row in metrics]
        summary.update({f"{key}_mean": float(np.mean(values)), f"{key}_median": float(np.median(values)),
                        f"{key}_p95": float(np.percentile(values, 95))})
    save_csv(args.output / "summary.csv", [summary])


def analyze(output, runs):
    differences = []
    for pair in sorted({(row["block"], row["precision"]) for row in runs}):
        one, three = sorted((row for row in runs if (row["block"], row["precision"]) == pair),
                            key=lambda row: row["variant"])
        differences.append({"block": pair[0], "precision": pair[1], "first": min(one["position"], three["position"]),
                            "first_color": (one if one["position"] < three["position"] else three)["variant"],
                            **{f"{key}_{stat}": float(three[f"{key}_{stat}"]) - float(one[f"{key}_{stat}"])
                               for key in METRICS for stat in ("mean", "median", "p95")}})
    save_csv(output / "paired_gray3_minus_gray1.csv", differences)
    aggregate = []
    for precision in ("int16", "uint8"):
        samples = [row for row in differences if row["precision"] == precision]
        for key in METRICS:
            for stat in ("mean", "median", "p95"):
                values = np.array([row[f"{key}_{stat}"] for row in samples])
                aggregate.append(dict(precision=precision, stage=key, within_run_statistic=stat, pairs=len(values),
                                      mean_delta_ms=np.mean(values), sd_delta_ms=np.std(values, ddof=1),
                                      median_delta_ms=np.median(values), min_delta_ms=np.min(values),
                                      max_delta_ms=np.max(values)))
    save_csv(output / "paired_summary.csv", aggregate)


def experiment(args):
    rows = read_rows(args.root, "test")
    if not 1 <= args.warmup <= args.frames <= len(rows):
        raise ValueError("Require 1 <= warmup <= frames <= test set size")
    if args.blocks < 2 or args.blocks % 2:
        raise ValueError("Use an even number of blocks of at least two")
    manifest = args.output / "frames_selected.csv"
    save_csv(manifest, random.Random(args.seed).sample(rows, args.frames))
    save_json(args.output / "protocol.json",
              {"blocks": args.blocks, "frames_per_run": args.frames, "warmup_per_run": args.warmup,
               "sample_seed": args.seed, "decoding_included": False, "mask_threshold": 0.5,
               "order": [list(VARIANTS[i] for i in order) for order in ((0, 1, 3, 2), (2, 3, 1, 0))],
               "uname": list(os.uname()), "numpy": np.__version__, "opencv": cv2.__version__,
               "model_sha256": {variant: subprocess.check_output(
                   ["sha256sum", args.root / f"{variant}.nb"], text=True).split()[0] for variant in VARIANTS}})
    runs = []
    for block in range(1, args.blocks + 1):
        order = (0, 1, 3, 2) if block % 2 else (2, 3, 1, 0)
        for position, variant in enumerate((VARIANTS[i] for i in order), start=1):
            folder = args.output / f"block_{block:02d}_{position}_{variant}"
            print(f"Block {block}/{args.blocks}, run {position}/4, {variant}", flush=True)
            subprocess.run([sys.executable, __file__, "--root", str(args.root), "--output", str(folder),
                            "--worker", variant, "--manifest", str(manifest), "--warmup", str(args.warmup)],
                           check=True)
            result, = read_rows(folder, "summary")
            print(f"  median frame {float(result['frame_ms_median']):.3f} ms", flush=True)
            runs.append({"block": block, "position": position, "precision": variant.split("_")[1], **result})
            save_csv(args.output / "runs.csv", runs)
    analyze(args.output, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--manifest", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
    else:
        experiment(args)


if __name__ == "__main__":
    main()
