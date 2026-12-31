import tempfile,sys,sqlite3,contextlib
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
f=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(f/'py_scripts'))
import watch as w
with tempfile.TemporaryDirectory() as folder:
    stop=Path(folder)/'stop'
    a=SimpleNamespace(mode='camera',source='0',model=str(f/'models/quant/course-pair/climb_course.onnx'),db=folder+'/test.sqlite',out=folder,roi='0,0,1,1',conf=.4,preview=False,stop_file=str(stop))
    cap=w.cv.VideoCapture(str(f/'datasets/monitor-demo.avi'))
    received=[]
    def sink(**kw):
        received.append(kw['alarm'])
        if len(received)==20:stop.touch()
    with patch.object(w.cv,'VideoCapture',return_value=cap),patch.object(w,'send',sink):
        assert w.run(a)=='stopped'
    assert not cap.isOpened() and len(received)==20
    print('Simulated camera, frames',len(received),'alerts',sum(received),'released',not cap.isOpened())
