"""Evaluate floor segmentation NBG variants with the VIPLite 2.0 runtime."""

import argparse
import ctypes as ct
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from floor_pair import COLORS, HEIGHT, WIDTH, counts, preprocess, ratios, read_pair, read_rows, restore, save_csv


VARIANTS = tuple(f"{color}_{precision}" for color in COLORS for precision in ("int16", "uint8"))
GRAY1_VARIANTS = ("gray1_int16", "gray1_uint8")


class Runner:
    def __init__(self, library, model):
        self.api = ct.CDLL(str(library.resolve()))
        self.api.floor_npu_error.restype = ct.c_char_p
        self.api.floor_npu_open.argtypes = [ct.c_char_p]
        self.api.floor_npu_open.restype = ct.c_void_p
        self.api.floor_npu_close.argtypes = [ct.c_void_p]
        self.api.floor_npu_close.restype = None
        self.api.floor_npu_metadata.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_float), ct.POINTER(ct.c_int)]
        self.api.floor_npu_run.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.POINTER(ct.c_double),
        ]
        self.handle = self.api.floor_npu_open(str(model.resolve()).encode())
        if not self.handle:
            raise RuntimeError(self.error())
        self.input_dtype, self.input_scale, self.input_zero = self.metadata(0)
        output_dtype, self.output_scale, self.output_zero = self.metadata(1)
        self.output = np.empty((2, HEIGHT, WIDTH), dtype=output_dtype)
        limits = np.iinfo(self.input_dtype)
        self.input_range = (limits.min, limits.max)

    def error(self):
        return self.api.floor_npu_error().decode()

    def metadata(self, port):
        scale, zero = ct.c_float(), ct.c_int()
        bits = self.api.floor_npu_metadata(self.handle, port, ct.byref(scale), ct.byref(zero))
        return {8: np.uint8, 16: np.int16}[bits], scale.value, zero.value

    def close(self):
        self.api.floor_npu_close(self.handle)

    def quantize(self, tensor):
        return np.clip(np.rint(tensor / self.input_scale) + self.input_zero,
                       *self.input_range).astype(self.input_dtype)

    def dequantize(self):
        return (self.output.astype(np.float32) - self.output_zero) * self.output_scale

    def run(self, tensor):
        return self.run_quantized(self.quantize(tensor))

    def run_quantized(self, quantized):
        elapsed = ct.c_double()
        if self.api.floor_npu_run(self.handle, quantized.ctypes.data, quantized.nbytes,
                                  self.output.ctypes.data, ct.byref(elapsed)):
            raise RuntimeError(self.error())
        return self.dequantize(), elapsed.value


def evaluate(root, rows, variant, warmup):
    color = variant.split("_", maxsplit=1)[0]
    runner = Runner(root / "floor_npu_runner.so", root / f"{variant}.nb")
    metrics = []
    try:
        for row in rows[:warmup]:
            rgb, _ = read_pair(root, row)
            restore(runner.run(preprocess(rgb, color))[0], rgb.size)
        for row in rows:
            rgb, raw = read_pair(root, row)
            start = perf_counter()
            logits, npu_ms = runner.run(preprocess(rgb, color))
            prediction = restore(logits, rgb.size)
            frame_ms = (perf_counter() - start) * 1000
            tp, fp, fn, zone_fp, zone_non_floor = counts(raw, prediction)
            metrics.append(dict(id=row["id"], tp=tp, fp=fp, fn=fn, zone_fp=zone_fp,
                                zone_non_floor=zone_non_floor, npu_ms=npu_ms, frame_ms=frame_ms))
    finally:
        runner.close()
    return metrics


def summarize(variant, metrics):
    totals = [sum(row[key] for row in metrics) for key in ("tp", "fp", "fn", "zone_fp", "zone_non_floor")]
    iou, precision, recall, zone_false_floor = ratios(totals)
    npu_ms = [row["npu_ms"] for row in metrics]
    frame_ms = [row["frame_ms"] for row in metrics]
    return dict(variant=variant, frames=len(metrics), iou=iou, precision=precision, recall=recall,
                zone_false_floor=zone_false_floor, npu_median_ms=np.median(npu_ms),
                npu_p95_ms=np.percentile(npu_ms, 95), frame_median_ms=np.median(frame_ms),
                frame_p95_ms=np.percentile(frame_ms, 95), fps=1000 / np.mean(frame_ms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--variants", choices=(*VARIANTS, *GRAY1_VARIANTS), nargs="+", default=VARIANTS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.root, "test")[:args.limit]
    summaries = []
    for variant in args.variants:
        print(f"Running {variant} on {len(rows)} frames", flush=True)
        metrics = evaluate(args.root, rows, variant, args.warmup)
        save_csv(args.output / f"{variant}.csv", metrics)
        summaries.append(summarize(variant, metrics))
        save_csv(args.output / "summary.csv", summaries)
        print(summaries[-1], flush=True)


if __name__ == "__main__":
    main()
