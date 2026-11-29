"""Board benchmark for aligning replay performance with an external power meter."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

MODES = {
    '224': (224, []),
    '256': (256, []),
    '512': (512, []),
    'fallback': (224, ['--floor-fallback-model', '../floor_256.onnx']),
}
ROOT = Path(__file__).resolve().parent
SDK = '/home/radxa/ai-sdk/viplite-tina/lib/aarch64-none-linux-gnu/v2.0'
INPUT = ROOT / 'results/motion15_signal_20261129/input.npz'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--cooldown', type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1 or args.cooldown < 30:
        parser.error('Expected at least one repeat and 30 seconds cooldown')
    required = [ROOT/'pipeline.py', INPUT, ROOT/'../neural_refinement/stereo_calibration.npz',
                *[ROOT/f'../floor_{n}.onnx' for n in (224,256,512)]]
    for path in required:
        if not path.is_file():
            parser.error(f'Missing {path}')
    with np.load(INPUT) as archive:
        frames = len(archive.files)
    if frames != 149:
        parser.error(f'Expected 149 input frames, got {frames}')
    if args.check:
        print(f'Preflight OK: {frames} input frames, four modes')
        return

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(input=str(INPUT), input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                    frames_per_pass=frames, repeats=args.repeats, cooldown_seconds=args.cooldown,
                    preview=False, measured_sections=['idle', 'frame_loop'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    env = dict(os.environ, LD_LIBRARY_PATH=SDK+':/usr/local/lib',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    intervals = []

    def save_interval(label, start, end, **fields):
        intervals.append(dict(label=label,start_utc=start,end_utc=end,**fields))
        (out/'intervals.json').write_text(json.dumps(intervals,indent=2))

    def idle(label, seconds):
        start = stamp()
        print('IDLE',label,start,flush=True)
        time.sleep(seconds)
        save_interval(label,start,stamp())

    for idx,order in enumerate([tuple(MODES),tuple(reversed(MODES))],1):
        for mode in order:
            name = f'{idx}_{mode}'
            idle('idle_before_'+name,args.cooldown)
            width, extra = MODES[mode]
            command = [sys.executable,'pipeline.py','--base','../neural_refinement',
                       '--model',f'../floor_{width}.onnx','--five-class-dir',
                       '/home/radxa/vkr_working_20261115','--target','chair',
                       '--stereo','full','--parallel-floor','--opencv-threads','3',
                       '--floor-interior-filter','--profile','--input',str(INPUT),
                       '--repeats',str(args.repeats),'--output',str(out/name),*extra]
            print('RUN',name,flush=True)
            with (out/f'{name}.log').open('w') as log:
                run = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if run.returncode:
                print((out/f'{name}.log').read_text()[-3500:],flush=True)
            run.check_returncode()
            summary=json.loads((out/name/'summary.json').read_text())
            assert summary['frames']==frames*args.repeats
            save_interval(name,summary['measurement_start_utc'],summary['measurement_end_utc'],
                          mode=mode,frames=summary['frames'],seconds=summary['wall_seconds'],
                          fps=summary['wall_fps'])
            print('DONE', name, round(summary['wall_fps'],2), flush=True)
    idle('idle_after_all',args.cooldown)


if __name__=='__main__':
    main()
