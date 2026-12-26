"""Rebuild the reviewed subset of the saved 464/48 split and fine-tune YOLO."""
from pathlib import Path
import argparse
import json
import os

import cv2
import numpy as np


def crop(a,lines):
 h,w=a.shape[:2]
 g=np.array([list(map(float,s.split()[1:])) for s in lines])
 l,t=((g[:,:2]-g[:,2:]/2).min(0)*[w,h]).astype(int)
 r,b=((g[:,:2]+g[:,2:]/2).max(0)*[w,h]).astype(int)
 parts=[a[:max(0,t-10)],a[b+10:],a[:,:max(0,l-10)],a[:,r+10:]]
 im=max(parts,key=lambda x:x.size)
 if min(im.shape[:2])<130:return None
 # Restrict aspect ratio of thin strips
 h,w=im.shape[:2]
 return im[max(0,h//2-w):h//2+w,max(0,w//2-h):w//2+h]

def prepare(data, negatives, out):
    recipe = json.loads(Path(__file__).with_name('recipe.json').read_text())
    test = {p.name for p in (data/'images/val').glob('*.jpg')}
    assert len(test) == 48, "Use the original 464/48 split"
    for split, name, source, kind, parameter in recipe:
        assert source not in test
        is_photo = kind.startswith('negative')
        path = (negatives if is_photo else data/'images/train') / source
        if not path.is_file():
            raise FileNotFoundError(path)
        im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        gt = '' if is_photo else (data/'labels/train'/path.with_suffix('.txt').name).read_text().strip()
        if kind == 'background':
            im = crop(im, gt.splitlines())
            gt = ''
        elif kind == 'blur':
            im = cv2.GaussianBlur(im, (15, 15), parameter)
        elif kind == 'dark':
            im = cv2.convertScaleAbs(im, alpha=parameter)
        elif kind == 'negative_dark':
            im = cv2.convertScaleAbs(im, alpha=.42)
        elif kind == 'negative_blur':
            im = cv2.GaussianBlur(im, (13, 13), 3)
        for folder in ['images','labels']:
            (out/folder/split).mkdir(exist_ok=True,parents=True)
        ok, encoded = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY,95])
        if not ok:
            raise ValueError(path)
        encoded.tofile(str(out/'images'/split/(name+'.jpg')))
        (out/'labels'/split/(name+'.txt')).write_text(gt)
    (out/'data.yaml').write_text('path: '+out.as_posix()+'\ntrain: images/train\nval: images/val\nnames: [climbing]\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('negative_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error('Choose a new output folder')
    prepare(args.dataset, args.negative_dir, out)
    print('Prepared 318 training images and 45 validation images')
    if not args.train:
        raise SystemExit(0)
    os.environ.update(YOLO_AUTOINSTALL='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    f = Path(__file__).resolve().parents[2]
    m=YOLO(str(f/'models/climb_course.pt'),task='detect')
    def record(t):print('EPOCH',t.epoch+1,t.metrics,flush=True)
    m.add_callback('on_fit_epoch_end',record)
    m.train(data=str(out/'data.yaml'),imgsz=512,epochs=3,batch=8,device='cpu',workers=0,optimizer='AdamW',lr0=.00018,lrf=.25,warmup_epochs=.5,warmup_bias_lr=.0001,freeze=10,weight_decay=.0005,mosaic=0.,fliplr=.5,scale=.12,translate=.05,hsv_v=.10,close_mosaic=0,amp=False,plots=False,save_period=1,project=str(out),name='run',seed=2603,verbose=False)
    print('DONE',m.trainer.best,flush=True)
