"""Local single-class ONNX monitor. No network or camera access on startup."""
import argparse,base64,csv,json,sqlite3,time,sys
from datetime import datetime
from pathlib import Path
import cv2 as cv
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]
def send(**kw):
    print('@@'+json.dumps(kw),flush=True)

def jpeg(im):
    ok,buf=cv.imencode('.jpg',im)
    if not ok: raise IOError('无法编码图片')
    return buf.tobytes()

def update(im,**kw):
    h,w=im.shape[:2]
    scale=min(1,960/w,600/h)
    send(type='stage',picture=base64.b64encode(jpeg(cv.resize(im,None,fx=scale,fy=scale))).decode(),**kw)

class Detector:
    def __init__(self,path):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        self.net=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        self.inp=self.net.get_inputs()[0]
        if self.inp.shape!=[1,3,640,640] or self.net.get_outputs()[0].shape[1]!=5:
            raise ValueError('请选择输入 1×3×640×640、输出 1×5×N 的单类 YOLO ONNX')
    def __call__(self,im,threshold=.4,roi=(0,0,1,1)):
        h,w=im.shape[:2]
        scale=640/max(h,w)
        a,b=max(1,round(w*scale)),max(1,round(h*scale))
        l,t=(640-a)//2,(640-b)//2
        canvas=np.full((640,640,3),114,np.uint8)
        canvas[t:t+b,l:l+a]=cv.resize(im,(a,b))
        tensor=np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
        pred=self.net.run(None,{self.inp.name:tensor})[0][0].T
        boxes=[];scores=[]
        for x,y,bw,bh,s in pred[pred[:,4]>=threshold]:
            x,y=(x-l)/scale,(y-t)/scale
            if not (roi[0]*w<=x<=roi[2]*w and roi[1]*h<=y<=roi[3]*h): continue
            dx,dy=bw/(2*scale),bh/(2*scale)
            boxes.append([float(x-dx),float(y-dy),float(2*dx),float(2*dy)])
            scores.append(float(s))
        found=[]
        for i in cv.dnn.NMSBoxes(boxes,scores,0.,.7):
            x,y,a,b=boxes[i]
            found.append([max(0,x),max(0,y),min(w,x+a),min(h,y+b),scores[i],0])
        return found

class Gate:
    def __init__(self):
        self.count=self.empty=0
        self.armed=True
    def fire(self,hit,still):
        if still:return hit
        self.count=self.count+1 if hit else 0
        self.empty=0 if hit else self.empty+1
        if self.empty>=3:self.armed=True
        if self.count>=3 and self.armed:
            self.armed=False
            return True
        return False

def run(a):
    still=a.mode=='batch'
    cap=None;writer=None;db=None;key=None
    n=hits=alerts=bad=0
    state='failed';fps=0
    roi=list(map(float,a.roi.split(',')))
    if len(roi)!=4 or not(0<=roi[0]<roi[2]<=1 and 0<=roi[1]<roi[3]<=1 and 0<a.conf<1):
        raise ValueError('区域或阈值无效')
    try:
        if still:
            paths=sorted(p for p in Path(a.source).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.webp'))
            if not paths:raise ValueError('目录中没有可用图片')
        else:
            if a.mode=='video' and not Path(a.source).is_file():raise ValueError('请先选择本地视频')
            cap=cv.VideoCapture(int(a.source) if a.mode=='camera' else a.source)
            if not cap.isOpened():raise IOError('无法打开视频或摄像头，请检查设备编号和访问权限')
        gate=Gate()
        if not a.preview:
            detect=Detector(a.model)
            db=sqlite3.connect(a.db,timeout=8)
            db.executescript((ROOT/'db/watch.sql').read_text(encoding='utf-8-sig'))
            key=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            folder=Path(a.out)/key
            folder.mkdir(parents=True)
            db.execute('INSERT INTO watch_runs(id,started,mode,source,model,threshold,region,state,folder) VALUES(?,?,?,?,?,?,?,?,?)',
                (key,datetime.now().isoformat(' ',timespec='seconds'),a.mode,a.source,a.model,a.conf,a.roi,'running',str(folder)))
            db.commit()
        start=time.perf_counter()
        if not a.preview:
            report=(folder/'results.csv').open('w',newline='',encoding='utf-8-sig')
            csvout=csv.writer(report)
            csvout.writerow(['帧序号','文件','区域内目标数','最高分','预警','检测框 xyxy score class','视频秒'])
        while not Path(a.stop_file).exists():
            if still:
                if n+bad>=len(paths):break
                src=paths[n+bad]
                try:im=cv.imdecode(np.fromfile(src,np.uint8),cv.IMREAD_COLOR)
                except (OSError,cv.error):im=None
                if im is None:bad+=1;continue
            else:
                ok,im=cap.read()
                if not ok:
                    if a.mode=='camera':raise IOError('摄像头中断')
                    break
            if a.preview:
                update(im,message='拖动鼠标框选警戒区，或直接使用全画面')
                return
            n+=1
            boxes=detect(im,a.conf,roi)
            hits+=bool(boxes)
            h,w=im.shape[:2]
            if roi!=[0,0,1,1]:cv.rectangle(im,(int(w*roi[0]),int(h*roi[1])),(int(w*roi[2]),int(h*roi[3])),(214,220,49),2)
            for x,y,r,b,s,_ in boxes:
                cv.rectangle(im,(int(x),int(y)),(int(r),int(b)),(35,91,255),3)
                cv.putText(im,f'CLIMB {s:.2f}',(int(x),max(18,int(y)-6)),cv.FONT_HERSHEY_SIMPLEX,.6,(30,95,255),2)
            alarm=gate.fire(bool(boxes),still)
            score=max((box[4] for box in boxes),default=0)
            if alarm or still:
                image=folder/f'{n:06d}.jpg'
                image.write_bytes(jpeg(im))
            if alarm:
                alerts+=1
                db.execute('INSERT INTO watch_alerts(run_id,stamp,frame,score,image) VALUES(?,?,?,?,?)',
                    (key,datetime.now().isoformat(' ',timespec='seconds'),n,score,str(image)))
                db.commit()
            if a.mode=='video':
                if writer is None:
                    rate=cap.get(cv.CAP_PROP_FPS)
                    writer=cv.VideoWriter(str(folder/'result.avi'),cv.VideoWriter_fourcc(*'MJPG'),rate if 0<rate<300 else 25,(w,h))
                    if not writer.isOpened():raise IOError('结果视频无法写入')
                writer.write(im)
            name=src.name if still else ''
            csvout.writerow([n,("'"+name if name.startswith(('=','+','-','@')) else name),len(boxes),round(score,4),int(alarm),json.dumps(boxes),round(cap.get(cv.CAP_PROP_POS_MSEC)/1000,3) if a.mode=='video' else ''])
            fps=n/(time.perf_counter()-start)
            update(im,message=f'{n} 帧   ·   命中 {hits}   ·   预警 {alerts}   ·   {fps:.1f} FPS   ·   跳过 {bad}',alarm=alarm,folder=str(folder))
        if Path(a.stop_file).exists():state='stopped'
        elif not n:raise IOError('未能读取有效画面')
        else:state='success'
    finally:
        if cap is not None:cap.release()
        if writer is not None:writer.release()
        if 'report' in locals():report.close()
        if db:
            db.execute('UPDATE watch_runs SET state=?,frames=?,hits=?,fps=? WHERE id=?',(state,n,hits,fps,key))
            db.commit();db.close()
    return state
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['source','db','model','out','stop-file']:p.add_argument('--'+k,required=True)
    p.add_argument('--mode',choices=['video','camera','batch'],required=True)
    p.add_argument('--conf',type=float,default=.4)
    p.add_argument('--roi',default='0,0,1,1')
    p.add_argument('--preview',action='store_true')
    try:send(type='status',state=run(p.parse_args()) or 'success')
    except Exception as exc:
        send(type='status',state='failed',error=str(exc))
        sys.exit(1)
