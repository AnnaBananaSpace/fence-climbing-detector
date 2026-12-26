"""One-to-one class-aware object matching at a fixed IoU, separate from COCO mAP."""
def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union else 0


def match(row, threshold):
    truth = row["gt"]
    unmatched = set(range(len(truth)))
    correct, extra = [], []
    for pred in sorted(row["boxes"], key=lambda v: -v[4]):
        if pred[4] <= threshold:
            continue
        choices = [(iou(pred, truth[j]), j) for j in unmatched if pred[5] == truth[j][4]]
        score, idx = max(choices, default=(0, -1))
        if score >= .5:
            unmatched.remove(idx)
            correct.append(pred)
        else:
            extra.append(pred)
    return correct, extra, [truth[j] for j in sorted(unmatched)]


def measure(rows, threshold):
    tp = fp = fn = 0
    for row in rows:
        a, b, c = match(row, threshold)
        tp += len(a)
        fp += len(b)
        fn += len(c)
    return dict(threshold=threshold, tp=tp, fp=fp, fn=fn,
                precision=round(tp / max(1, tp+fp), 4), recall=round(tp / max(1, tp+fn), 4),
                f1=round(2*tp / max(1, 2*tp+fp+fn), 4))


def sweep(rows):
    return [measure(rows, n / 100) for n in range(5, 100, 5)]



def combined(original, flipped, width):
    """Map horizontal-flip boxes back to the original and suppress same-class duplicates."""
    candidates = list(original) + [[width-b[2], b[1], width-b[0], b[3], b[4], b[5]] for b in flipped]
    kept = []
    for b in sorted(candidates, key=lambda v: -v[4]):
        if all(x[5] != b[5] or iou(b, x) < .55 for x in kept):
            kept.append(b)
    return kept


def read_labels(image, width, height):
    from detection_data import label_path
    path = label_path(image)
    if not path.is_file():
        return None
    truth = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            cls,x,y,w,h = map(float,line.split())
            truth.append([(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height,int(cls)])
    return truth


def write_review(output, paths, reports, initial=.40, note=""):
    """Self-contained local review. No raw filenames are treated as markup."""
    import base64
    import json
    import cv2
    import numpy as np
    from pathlib import Path
    cards = []
    for image, row in zip(paths, reports[0]["rows"]):
        im = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)
        h,w = im.shape[:2]
        thumb = cv2.resize(im, (360,max(1,round(360*h/w))), interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY,78])[1]
        cards.append(dict(img=base64.b64encode(jpg).decode(), w=w,h=h,name=image.name,gt=row["gt"]))
    packed=[]
    for model in reports:
        rows=model["rows"]
        grid=sorted(set([i/100 for i in range(5,100,5)]+[initial]))
        scores=[]
        for t in grid:
            metrics=measure(rows,t)
            metrics["cases"]=[]
            for row in rows:
                a,b,c=match(row,t)
                metrics["cases"].append([[row["boxes"].index(x) for x in a],
                                         [row["boxes"].index(x) for x in b],
                                         [row["gt"].index(x) for x in c]])
            scores.append(metrics)
        packed.append(dict(name=model["name"], scores=scores, boxes=[r["boxes"] for r in rows]))
    template=Path(__file__).with_name("review.html").read_text(encoding="utf8")
    payload=json.dumps(dict(images=cards,models=packed,initial=initial,note=note),ensure_ascii=False,
                       allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    (output/"review.html").write_text(template.replace("__REPORT_DATA__",payload),encoding="utf8")


