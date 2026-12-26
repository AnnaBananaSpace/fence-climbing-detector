"""Compare two frozen FP32 models using the original 48 validation images."""
import argparse
import os
import sys
import json
from pathlib import Path
import cv2
os.environ['YOLO_AUTOINSTALL']='false'
f=Path(__file__).resolve().parents[2]

sys.path[:0]=[str(f/'py_scripts'),str(f)]
from exposure import compensate
from quality import read_labels,measure,sweep,write_review
import torch,ultralytics
from ultralytics import YOLO
torch.set_num_threads(4)
def inputs():
 cases={k:[] for k in ('original','dark','blur','small','background','people')}
 def add(key,im,truth,name):
  d=root/'check'/key
  d.mkdir(exist_ok=True,parents=True)
  path=d/(name+'.png')
  if not path.is_file():assert cv2.imwrite(str(path),im)
  cases[key].append((path,truth))
 for i,p in enumerate(sorted((data/'images/val').glob('*.jpg'))):
  a=cv2.imread(str(p));h,w=a.shape[:2]
  gt=read_labels(p,w,h)
  for k,im in zip(cases,[a,cv2.convertScaleAbs(a,alpha=.35),cv2.GaussianBlur(a,(15,15),4),cv2.resize(cv2.resize(a,(w//4,h//4),interpolation=cv2.INTER_AREA),(w,h))]):
   add(k,im,gt,p.stem)
  parts=[a[:max(0,int(min(g[1] for g in gt))-5)],a[int(max(g[3] for g in gt))+5:],a[:,:max(0,int(min(g[0] for g in gt))-5)],a[:,int(max(g[2] for g in gt))+5:]]
  c=max(parts,key=lambda v:v.size)
  if min(c.shape[:2])>=100:add('background',c,[],p.stem)
 for p in sorted((Path(ultralytics.__file__).parent/'assets').glob('*.jpg')):
  add('people',cv2.imread(str(p)),[],p.stem)
 return cases
def evaluate(name,path,cases):
 model=YOLO(str(path),task='detect')
 out={}
 for k,values in cases.items():
  rows=[]
  for p,gt in values:
   im=cv2.imread(str(p))
   if args.compensate: im,_=compensate(im)
   boxes=model.predict(im,imgsz=640,rect=False,device='cpu',conf=.01,verbose=False)[0].boxes.data.tolist()
   rows.append(dict(name=p.name,gt=gt,boxes=boxes))
  out[k]=rows
  print(name,k,len(rows),measure(rows,.40),flush=True)
 (root/(name+'.json')).write_text(json.dumps(out))
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('data',type=Path,help='Original 464/48 dataset, with images/val and labels/val')
 parser.add_argument('output',type=Path)
 parser.add_argument('--compensate',action='store_true')
 args=parser.parse_args()
 data=args.data.resolve()
 root=args.output.resolve()
 if len(list((data/'images/val').glob('*.jpg')))!=48:
  parser.error('Expected the 48 original validation images')
 root.mkdir(exist_ok=False,parents=True)
 cases=inputs()
 evaluate('base',f/'models/quant/course-pair/climb_course.onnx',cases)
 evaluate('augmented',f/'models/robust/climb_augmented.onnx',cases)
