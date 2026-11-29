"""Compare Floor 224, 256 and conditional fallback against Floor 512."""
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path('../neural_refinement').resolve()))
from cedar_runtime import Decoder
from upright_geometry import Geometry

cv2.setNumThreads(3)
out = Path('results/floor_reference_20261129')
out.mkdir(parents=True, exist_ok=True)
source = Path('results/motion15_signal_20261129/input.npz')
geometry = Geometry(dict(np.load('../neural_refinement/stereo_calibration.npz')))
decoder = Decoder(1280,360)
with np.load(source) as data:
    frames = [cv2.flip(geometry.rectify(decoder.decode_nv21(data[key]))[2], -1)
              for key in data.files]
assert len(frames) == 149

threshold = np.log(.7/.3)
mean = np.float32([.485,.456,.406])
std = np.float32([.229,.224,.225])

def session(width):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession(f'../floor_{width}.onnx', opts, providers=['CPUExecutionProvider'])
    inp = net.get_inputs()[0]
    _, _, h, w = inp.shape
    return net, inp.name, w, h

def mask(image, spec):
    net, name, w, h = spec
    x = cv2.cvtColor(cv2.resize(image,(w,h)), cv2.COLOR_BGR2RGB).astype(np.float32)/255
    x = np.ascontiguousarray(((x-mean)/std).transpose(2,0,1)[None])
    y = net.run(None,{name:x})[0][0]
    return cv2.resize(y[1]-y[0],(640,360)) > threshold

nets = {w: session(w) for w in (224,256,512)}
outputs = {}
for mode in ('512','224','256','fallback'):
    rows, masks = [], []
    active = nets[224 if mode == 'fallback' else int(mode)]
    for image in frames[:3]:
        mask(image,active)
        if mode == 'fallback':
            mask(image,nets[256])
    for image in frames:
        started = perf_counter()
        m = mask(image,active)
        tried = mode == 'fallback' and m.mean() < .05
        used = False
        if tried:
            candidate = mask(image,nets[256])
            used = candidate.mean() >= .05
            if used:
                m = candidate
        elapsed = (perf_counter()-started)*1000
        masks.append(m)
        rows.append(dict(ms=elapsed, area=float(m.mean()), tried=bool(tried), used=bool(used)))
    outputs[mode] = (np.stack(masks), rows)
    print('DONE',mode,flush=True)

ref = outputs['512'][0]
report = dict(reference='Floor 512',source=str(source),frames=len(frames),
              reference_note='Agreement with model output, no manual ground truth.',
              inputs_wh={str(k):list(v[2:]) for k,v in nets.items()},models={})
for mode,(masks,rows) in outputs.items():
    times = [x['ms'] for x in rows]
    tp = (masks&ref).sum(axis=(1,2))
    fp = (masks&~ref).sum(axis=(1,2))
    fn = (~masks&ref).sum(axis=(1,2))
    union=tp+fp+fn
    q=ref.mean(axis=(1,2))>=.05
    iou = np.divide(tp,union,out=np.ones(len(tp),float),where=union>0)
    for i,r in enumerate(rows):
        r.update(frame=i+1,reference_area=float(ref[i].mean()),iou=float(iou[i]))
    report['models'][mode]=dict(iou=float(tp.sum()/union.sum()),
        frame_iou_when_ref_has_floor=float(iou[q].mean()),
        precision=float(tp.sum()/(tp+fp).sum()), recall=float(tp.sum()/(tp+fn).sum()),
        frames_below_5pct=sum(x['area']<.05 for x in rows),
        misses_when_ref_has_floor=sum(x['area']<.05 and bool(is_floor) for x,is_floor in zip(rows,q)),
        median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
        mean_ms=float(np.mean(times)),fallback_attempts=sum(x['tried'] for x in rows),
        fallback_uses=sum(x['used'] for x in rows),rows=rows)
    print(mode,json.dumps({k:v for k,v in report['models'][mode].items() if k!='rows'}),flush=True)
(out/'segmentation.json').write_text(json.dumps(report,indent=2))
tiles=[]
for i in [31,32,100,102,110,124,125]:
    row=[]
    image=frames[i-1]
    for mode in ('512','224','256','fallback'):
        m=outputs[mode][0][i-1]
        v=image.copy()
        v[m]=(v[m]*.45+np.array([30,210,30])*.55).astype(np.uint8)
        v=cv2.resize(v,(320,180));v=cv2.copyMakeBorder(v,25,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(v,f'{i:03} | {mode} | IoU {report["models"][mode]["rows"][i-1]["iou"]:.0%}',(6,17),0,.44,(255,255,255),1)
        row.append(v)
    tiles.append(np.hstack(row))
cv2.imwrite(str(out/'comparison.jpg'),np.vstack(tiles))
