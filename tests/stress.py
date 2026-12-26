from pathlib import Path
import cv2,sys,json,os
os.environ['YOLO_AUTOINSTALL']='false'
from ultralytics import YOLO
import torch
torch.set_num_threads(4)
f=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(f))
sys.path.insert(0,str(f/'py_scripts'))
from quality import measure,read_labels
data=Path(sys.argv[1])
assert list((data/'images/val').glob('*.jpg')), 'Expected images/val/*.jpg'
out={}
for p in sorted((f/'models/quant/course-pair').glob('*.onnx')):
 m=YOLO(str(p),task='detect')
 samples={'original':[],'dark':[],'blur':[],'small':[]}
 for path in sorted((data/'images/val').glob('*.jpg')):
  a=cv2.imread(str(path))
  h,w=a.shape[:2]
  gt=read_labels(path,w,h)
  for key,im in zip(samples,[a,cv2.convertScaleAbs(a,alpha=.35),cv2.GaussianBlur(a,(15,15),4),cv2.resize(cv2.resize(a,(w//4,h//4),interpolation=cv2.INTER_AREA),(w,h))]):
   pred=m.predict(im,conf=.01,imgsz=640,device='cpu',rect=False,verbose=False)[0].boxes.data.tolist()
   samples[key].append(dict(gt=gt,boxes=pred))
 out[p.name]={k:[measure(v,t) for t in [.3,.4,.5,.55]] for k,v in samples.items()}
 print(p.name,[r[1] for r in out[p.name].values()],flush=True)
 Path('stress-results.json').write_text(json.dumps(out,indent=2))
