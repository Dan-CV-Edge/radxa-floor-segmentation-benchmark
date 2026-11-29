"""Integrate UM34C voltage/current samples over the recorded benchmark windows."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np


def load_meter(path, clock_tz):
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    header = next((i for i, line in enumerate(lines) if 'Voltage(V)' in line and 'Current(A)' in line), None)
    if header is None:
        raise ValueError('UM34C header with voltage and current not found')
    samples = {}
    for row in csv.DictReader(io.StringIO('\n'.join(lines[header:]))):
        if not row.get('Date') or not row.get('Time'):
            continue
        stamp = datetime.fromisoformat(f"{row['Date']}T{row['Time']}").replace(tzinfo=clock_tz).timestamp()
        watts = float(row['Voltage(V)'])*float(row['Current(A)'])
        samples.setdefault(stamp, []).append(watts)
    if len(samples) < 2:
        raise ValueError('At least two meter samples required')
    stamp = np.array(sorted(samples))
    return stamp, np.array([mean(samples[t]) for t in stamp])


def measure(window, times, watts):
    start, end = [datetime.fromisoformat(window[k]).timestamp() for k in ('start_utc','end_utc')]
    if not times[0] <= start < end <= times[-1]:
        return dict(status='outside_meter_log')
    points = np.r_[start, times[(times>start)&(times<end)], end]
    values = np.interp(points, times, watts)
    gaps = np.diff(points)
    joules = float(np.sum((values[1:]+values[:-1])*gaps*.5))
    first = max(0, np.searchsorted(times, start, side='right')-1)
    last = min(len(times)-1, np.searchsorted(times, end))
    return dict(status='ok', mean_w=joules/(end-start), energy_j=joules,
                samples=int(((times>=start)&(times<=end)).sum()),
                max_meter_gap_s=float(np.diff(times[first:last+1]).max()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('meter',type=Path)
    p.add_argument('intervals',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--utc-offset-hours',type=float,default=3)
    p.add_argument('--clock-correction-seconds',type=float,default=0,
                   help='Seconds to add to meter timestamps to match board clock')
    args=p.parse_args()
    offset=timezone(timedelta(hours=args.utc_offset_hours))
    times, watts=load_meter(args.meter,offset)
    times+=args.clock_correction_seconds
    windows=json.loads(args.intervals.read_text(encoding='utf-8-sig'))
    results=[]
    for w in windows:
        result={**w, **measure(w,times,watts)}
        if result['status']=='ok' and 'frames' in w:
            result['energy_j_per_frame']=result['energy_j']/w['frames']
            idle=next((r for r in results if r['label']=='idle_before_'+w['label'] and r['status']=='ok'), None)
            if idle:
                result['preceding_idle_w']=idle['mean_w']
                result['incremental_j_per_frame']=(result['energy_j']-idle['mean_w']*w['seconds'])/w['frames']
        results.append(result)
    args.output.write_text(json.dumps(dict(utc_offset_hours=args.utc_offset_hours,
                                clock_correction_seconds=args.clock_correction_seconds,windows=results),
                                indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
