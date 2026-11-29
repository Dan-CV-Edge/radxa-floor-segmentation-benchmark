"""Combine latency, floor-mask stability and optional power-meter results."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
parser.add_argument('--meter-results', type=Path)
parser.add_argument('--quality', type=Path)
args = parser.parse_args()
intervals=json.loads((args.run/'intervals.json').read_text())
energy={}
if args.meter_results:
    energy={x['label']:x for x in json.loads(args.meter_results.read_text())['windows']
            if x['status']=='ok' and 'mode' in x}
quality={}
if args.quality:
    quality=json.loads(args.quality.read_text())['models']
report={}
for mode in ('224','256','512','fallback'):
    windows=[w for w in intervals if w.get('mode')==mode]
    if len(windows)!=2:
        raise ValueError(f'Expected two completed runs for {mode}')
    summaries=[json.loads((args.run/w['label']/'summary.json').read_text()) for w in windows]
    rows=[row for s in summaries for row in s['rows']]
    frames=sum(s['frames'] for s in summaries)
    seconds=sum(s['wall_seconds'] for s in summaries)
    t=[r['total_ms'] for r in rows]
    seg=[r['segmentation_ms'] for r in rows]
    q=quality.get(mode,{})
    record=dict(frames=frames, fps=frames/seconds,
                per_run_fps=[s['wall_fps'] for s in summaries],
                frame_ms_median=float(np.median(t)),
                frame_ms_p95=float(np.percentile(t,95)),
                segmentation_ms_median=float(np.median(seg)),
                segmentation_ms_p95=float(np.percentile(seg,95)),
                empty=sum(r['rgb_floor_pct']==0 for r in rows),
                floor_dropouts=sum(r['rgb_floor_pct']<5 for r in rows),
                detections=sum(r['objects'] for r in rows),
                localized=sum(r['localized'] for r in rows),
                fallback_attempts=sum(r['floor_fallback_tried'] for r in rows),
                temperature_start_c=[s['temperature_start_c'] for s in summaries],
                temperature_end_c=[s['temperature_end_c'] for s in summaries],
                cpu_percent_one_core=sum(s['cpu_percent_one_core']*s['wall_seconds'] for s in summaries)/seconds,
                floor_iou_vs_512=q.get('iou'),
                floor_mean_iou_on_512_positive_frames=q.get('frame_iou_when_ref_has_floor'))
    if all(w['label'] in energy for w in windows):
        power=[energy[w['label']] for w in windows]
        joules=sum(p['energy_j'] for p in power)
        record.update(energy_j_per_frame=joules/frames,mean_w=joules/seconds,
                      max_meter_gap_s=max(p['max_meter_gap_s'] for p in power))
        if all('incremental_j_per_frame' in p for p in power):
            record['incremental_j_per_frame']=sum(p['incremental_j_per_frame']*p['frames'] for p in power)/frames
    report[mode]=record
(args.run/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
for name,r in report.items():
    print(name,round(r['fps'],2),round(r['frame_ms_p95'],1),r['empty'],r['floor_dropouts'])
