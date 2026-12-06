"""Replay the stereo MJPEG fixture for four batch-1 ORT CPU floor models."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

from floor_pair import (VARIANTS, open_model, preprocess, profile_operators, restore, save_csv,
                        save_json, session_options)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def board_state():
    model = Path("/proc/device-tree/model")
    thermal = Path("/sys/class/thermal")
    cpu = Path("/sys/devices/system/cpu/cpufreq")
    return {
        "board": model.read_bytes().strip(b"\0").decode() if model.exists() else None,
        "temperatures_millidegrees_c": {file.parent.name: file.read_text().strip()
                                        for file in thermal.glob("thermal_zone*/temp")},
        "cpufreq": {str(file.relative_to(cpu)): file.read_text().strip()
                    for field in ("scaling_governor", "scaling_cur_freq")
                    for file in cpu.glob(f"policy*/{field}")},
    }


def load_frames(path):
    frames = []
    with np.load(path, allow_pickle=False) as archive:
        for index in range(len(archive.files)):
            with Image.open(io.BytesIO(archive[f"arr_{index}"].tobytes())) as source:
                rgb = source.convert("RGB")
            if rgb.size != (1280, 360):
                raise ValueError(f"Unexpected stereo size: {rgb.size}")
            frames.append(rgb.crop((0, 0, 640, 360)))
    if not frames:
        raise ValueError("Empty frame sequence")
    return frames


def summarize(names, runs, frames):
    rows = []
    for name in names:
        selected = [run for run in runs if run["variant"] == name]
        labels = {run["label"] for run in selected}
        processed = sum(run["processed"] for run in selected)
        row = {"variant": name, "executor": "CPUExecutionProvider", "runs": len(selected),
               "processed": processed, "dropped": sum(run["dropped"] for run in selected),
               "fps": processed / sum(run["seconds"] for run in selected)}
        for field in ("inference_ms", "e2e_ms"):
            times = [frame[field] for frame in frames
                     if frame["label"] in labels and frame["status"] == "ok"]
            row[field.replace("_ms", "_median_ms")] = np.median(times)
            row[field.replace("_ms", "_p95_ms")] = np.percentile(times, 95)
        rows.append(row)
    return rows


def run(args):
    frames = load_frames(args.input)
    options = session_options()
    options.intra_op_num_threads = args.threads
    names = (VARIANTS[0], VARIANTS[3], VARIANTS[2], VARIANTS[1])
    paths = {name: args.weights / f"{name}.onnx" for name in names}
    execution, sessions = {}, {}
    for name, path in paths.items():
        options.enable_profiling = True
        options.profile_file_prefix = str((args.output / f"ort_{name}").resolve())
        session = open_model(path, options)
        session.run(None, {"image": preprocess(frames[0], name.split("_")[0])[None]})
        execution[name] = profile_operators(session)
        sessions[name] = session
    save_json(args.output / "environment.json", {
        "platform": platform.platform(), "architecture": platform.machine(), "onnxruntime": ort.__version__,
        "provider": "CPUExecutionProvider", "threads": args.threads, "warmup_frames_per_run": args.warmup,
        "repeats": args.repeats, "passes_per_run": args.passes, "frames_per_pass": len(frames),
        "source": "decoded left image of stereo MJPEG, unrectified",
        "input_sha256": digest(args.input), "model_sha256": {name: digest(path) for name, path in paths.items()},
        "target_fps": args.fps, "energy_source": args.energy_source, "cooldown_s": args.cooldown,
        "operators": execution,
    })
    raw, summary, windows, states = [], [], [], []
    for repeat in range(args.repeats):
        order = names[repeat % len(names):] + names[:repeat % len(names)]
        for name in order:
            session = sessions[name]
            color = name.split("_")[0]
            for idx in range(args.warmup):
                frame = frames[idx % len(frames)]
                restore(session.run(None, {"image": preprocess(frame, color)[None]})[0][0], frame.size)
            label = f"{repeat + 1}_{name}"
            before = board_state()
            started_utc = utc()
            started = time.perf_counter()
            infer_ms, total_ms = [], []
            slots = len(frames) * args.passes
            for index in range(slots):
                frame = frames[index % len(frames)]
                if args.fps:
                    slot = started + index / args.fps
                    remaining = slot - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    if time.perf_counter() >= started + (index + 1) / args.fps:
                        raw.append({"label": label, "frame": index, "status": "dropped",
                                    "inference_ms": None, "e2e_ms": None})
                        continue
                arrival = time.perf_counter()
                data = preprocess(frame, color)[None]
                submitted = time.perf_counter()
                logits = session.run(None, {"image": data})[0][0]
                returned = time.perf_counter()
                restore(logits, frame.size)
                ready = time.perf_counter()
                infer_ms.append(1000 * (returned - submitted))
                total_ms.append(1000 * (ready - arrival))
                raw.append({"label": label, "frame": index, "status": "ok",
                            "inference_ms": infer_ms[-1], "e2e_ms": total_ms[-1]})
            if args.fps:
                time.sleep(max(0, started + slots / args.fps - time.perf_counter()))
            duration = time.perf_counter() - started
            ended_utc = utc()
            states.append({"label": label, "before": before, "after": board_state()})
            windows.append({"label": label, "start_utc": started_utc, "end_utc": ended_utc,
                            "frames": len(infer_ms), "seconds": duration})
            summary.append({"label": label, "variant": name, "executor": "CPUExecutionProvider",
                            "processed": len(infer_ms), "dropped": slots - len(infer_ms),
                            "seconds": duration, "fps": len(infer_ms) / duration,
                            "inference_median_ms": np.median(infer_ms), "inference_p95_ms": np.percentile(infer_ms, 95),
                            "e2e_median_ms": np.median(total_ms), "e2e_p95_ms": np.percentile(total_ms, 95)})
            save_csv(args.output / "runs.csv", summary)
            save_csv(args.output / "frames.csv", raw)
            save_json(args.output / "intervals.json", windows)
            save_json(args.output / "hardware_state.json", states)
            print(summary[-1], flush=True)
            if args.cooldown:
                time.sleep(args.cooldown)
    overall = summarize(names, summary, raw)
    if args.quality:
        with args.quality.open(encoding="utf-8", newline="") as source:
            quality = {row["variant"]: row for row in csv.DictReader(source)}
        overall = [dict(quality[row["variant"]], **row, joules_per_frame=None) for row in overall]
    save_csv(args.output / "summary.csv", overall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights/floor_pair"))
    parser.add_argument("--quality", type=Path, help="Optional same-device quality.csv to join")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--fps", type=float, help="Fixed source rate for an optional separate energy run")
    parser.add_argument("--energy-source", help="Meter, its scope and sampling interval")
    parser.add_argument("--cooldown", type=float, default=0)
    args = parser.parse_args()
    if (args.repeats < 3 or min(args.threads, args.warmup, args.passes) < 1
            or args.cooldown < 0 or (args.fps is not None and args.fps <= 0)):
        parser.error("Use positive parameters and at least three repeats")
    if args.energy_source and not args.fps:
        parser.error("Energy measurement requires a fixed source rate")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
