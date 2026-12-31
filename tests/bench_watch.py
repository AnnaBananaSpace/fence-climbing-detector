import sys,json,time,contextlib,io,csv,sqlite3
from pathlib import Path
f=Path(__file__).resolve().parents[1]
if len(sys.argv)!=3:raise SystemExit('python tests/bench_watch.py <check-dir> <index.json>')
sys.path.insert(0,str(f/'py_scripts'))
import watch as w
from quality import measure
from types import SimpleNamespace
cv=w.cv
d=json.loads(Path(sys.argv[2]).read_text(encoding='utf8'))
out={}
for m in ['quant/course-pair/climb_course','quant/course-pair/climb_course_int8','robust/climb_augmented']:
 path=f/('models/'+m+'.onnx')
 det=w.Detector(path)
 out[m]={}
 for k,rows in d.items():
    elapsed=0
    for row in rows:
        im=cv.imread(str(Path(sys.argv[1])/k/row['name']))
        assert im is not None,row['name']
        t=time.perf_counter()
        row['boxes']=det(im)
        elapsed+=time.perf_counter()-t
    res=measure(rows,.4)
    res.update(ms=round(elapsed*1000/len(rows),2),images=len(rows))
    print(m,k,res,flush=True)
    out[m][k]=res
    Path('watch_retest.json').write_text(json.dumps(out,indent=2))
