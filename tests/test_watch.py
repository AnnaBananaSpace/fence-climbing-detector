from pathlib import Path
import sys,sqlite3,csv,contextlib,io,json
from types import SimpleNamespace
f=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(f/'py_scripts'))
import watch as w
import tempfile
cv=w.cv
def test():
 with tempfile.TemporaryDirectory() as td:
    tmp=Path(td)
    src=f/'datasets/course-demo/train/images'
    clip=tmp/'clip.avi'
    model=f/'models/quant/course-pair/climb_course.onnx'
    det=w.Detector(model)
    im=next(im for p in sorted(src.glob('*.jpg')) if det(im:=cv.resize(cv.imread(str(p)),(640,480))))
    video=cv.VideoWriter(str(clip),cv.VideoWriter_fourcc(*'MJPG'),10,(640,480))
    for hit,count in [(0,6),(1,15),(0,8),(1,15),(0,6)]:
        for _ in range(count):video.write(im if hit else im*0)
    video.release()
    a=SimpleNamespace(mode='video',model=str(model),source=str(clip),db=str(tmp/'test.db'),out=td,conf=.4,roi='0,0,1,1',stop_file=str(tmp/'stop'),preview=False)
    w.send=lambda **kw:None
    def run():
        assert w.run(a)=='success'
        with contextlib.closing(sqlite3.connect(a.db)) as db:
            row=db.execute('select frames,hits,fps,folder,id from watch_runs order by id desc limit 1').fetchone()
            shots=db.execute('select image from watch_alerts where run_id=?',(row[-1],)).fetchall()
        assert all(Path(s[0]).is_file() for s in shots)
        assert len(list(csv.reader(open(Path(row[3])/'results.csv',encoding='utf-8-sig'))))==row[0]+1
        if a.mode=='video':
            c=cv.VideoCapture(str(Path(row[3])/'result.avi'))
            assert int(c.get(cv.CAP_PROP_FRAME_COUNT))==50
            c.release()
        print(a.mode,a.roi,row[:3],len(shots),flush=True)
        return row[0],row[1],len(shots)
    assert run()==(50,30,2)
    a.roi='0,0,.01,.01'
    assert run()==(50,0,0)
    a.mode='batch';a.source=str(src);a.roi='0,0,1,1'
    assert run()[0]==14
    Path(a.stop_file).touch()
    assert w.run(a)=='stopped'
    g=w.Gate()
    assert [i for i,b in enumerate([1,1,0,1,1,1,1,0,0,0,1,1,1]) if g.fire(b,False)]==[5,12]
    print('PASS')
if __name__=='__main__':test()

