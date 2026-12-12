"""SQLite storage shared by the desktop history viewer and job processes."""
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

SCHEMA = (Path(__file__).resolve().parents[1] / "db" / "schema.sql").read_text(encoding="utf-8")


def now():
    return datetime.now().isoformat(sep=" ", timespec="seconds")


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)


ARTIFACT_FIELDS = {"PT": "model_path", "FP32": "fp32_path", "INT8": "int8_path"}


def split_result(db, key, kind, result):
    """Persist child facts once. Keep only job-specific attributes in jobs.result."""
    summary = dict(result)
    for fmt, field in ARTIFACT_FIELDS.items():
        if not summary.get(field):
            continue
        path = summary.pop(field)
        metrics = {}
        if fmt == "PT":
            if "metrics" in summary:
                metrics = summary.pop("metrics")
        else:
            size_field = fmt.lower() + "_mb"
            if size_field in summary:
                metrics["size_mib"] = summary.pop(size_field)
        # Existing child rows are authoritative during a legacy upgrade.
        db.execute("""INSERT INTO model_artifacts(job_id,path,format,metrics)
                      VALUES(?,?,?,?) ON CONFLICT(job_id,format) DO NOTHING""",
                   (key, path, fmt, encode(metrics)))
    if kind == "inference" and "results" in summary:
        for index, source in enumerate(summary.pop("results"), 1):
            row = dict(source)
            boxes = encode(row.pop("boxes")) if "boxes" in row else None
            db.execute("""INSERT INTO inference_results VALUES(?,?,?,?,?,?,?)
                         ON CONFLICT(job_id,result_no) DO NOTHING""",
                       (key, index, row.pop("model", ""), row.pop("sample_img", None),
                        row.pop("dets", None), encode(row), boxes))
    return summary


def upgrade_history(db):
    """One transaction for the legacy JSON and its materialized child records."""
    db.execute("BEGIN IMMEDIATE")
    if db.execute("PRAGMA user_version").fetchone()[0] >= 2:
        return
    for job in db.execute("SELECT id,kind,result FROM jobs WHERE result IS NOT NULL").fetchall():
        result = json.loads(job["result"])
        summary = split_result(db, job["id"], job["kind"], result)
        if summary != result:
            db.execute("UPDATE jobs SET result=? WHERE id=?", (encode(summary), job["id"]))
    db.execute("""UPDATE inference_results SET metrics=json_remove(metrics,'$.model','$.dets')
                  WHERE json_type(metrics,'$.model') IS NOT NULL
                     OR json_type(metrics,'$.dets') IS NOT NULL""")
    db.execute("PRAGMA user_version=2")


def assemble_result(db, job):
    result = json.loads(job["result"] or "{}")
    for row in db.execute("SELECT * FROM model_artifacts WHERE job_id=?", (job["id"],)):
        fmt = row["format"]
        if fmt not in ARTIFACT_FIELDS:
            continue
        result[ARTIFACT_FIELDS[fmt]] = row["path"]
        metrics = json.loads(row["metrics"])
        if fmt == "PT":
            result["metrics"] = metrics
        elif "size_mib" in metrics:
            result[fmt.lower() + "_mb"] = metrics["size_mib"]
    if job["kind"] == "inference":
        rows = []
        for row in db.execute("SELECT * FROM inference_results WHERE job_id=? ORDER BY result_no",
                              (job["id"],)):
            record = json.loads(row["metrics"])
            record["model"] = row["model"]
            if row["preview_path"] is not None:
                record["sample_img"] = row["preview_path"]
            if row["detection_count"] is not None:
                record["dets"] = row["detection_count"]
            if row["detections"] is not None:
                record["boxes"] = json.loads(row["detections"])
            rows.append(record)
        if rows or job["status"] == "success":
            result["results"] = rows
    return result


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.executescript(SCHEMA)
            upgrade_history(db)

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=8)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    @staticmethod
    def _dataset(db, path, name, stats, uploader=None, annotators=None):
        path = str(Path(path).resolve())
        db.execute("""INSERT INTO datasets(path,name,stats,updated_at) VALUES(?,?,?,?)
                     ON CONFLICT(path) DO UPDATE SET name=excluded.name,stats=excluded.stats,
                     updated_at=excluded.updated_at""", (path, name, encode(stats), now()))
        if uploader is not None and annotators is not None:
            db.execute("UPDATE datasets SET uploader=?,annotators=? WHERE path=?",
                       (uploader.strip(), annotators.strip(), path))
        return db.execute("SELECT id FROM datasets WHERE path=?", (path,)).fetchone()["id"]

    def register(self, path, name, stats, uploader=None, annotators=None):
        with self.transaction() as db:
            return self._dataset(db, path, name, stats, uploader, annotators)

    def begin(self, key, kind, params):
        with self.transaction() as db:
            db.execute("INSERT INTO jobs(id,kind,status,params,started_at) VALUES(?,?,'running',?,?)",
                       (key, kind, encode(params), now()))

    def link_dataset(self, key, path, name, stats):
        with self.transaction() as db:
            dataset_id = self._dataset(db, path, name, stats)
            db.execute("INSERT OR IGNORE INTO job_datasets VALUES(?,?,?)",
                       (key, dataset_id, encode(stats)))

    def epoch(self, key, epoch, metrics):
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO training_epochs VALUES(?,?,?)",
                       (key, epoch, encode(metrics)))

    @staticmethod
    def _finish(db, key, status, result, error, finished):
        job = db.execute("SELECT kind FROM jobs WHERE id=? AND status='running'", (key,)).fetchone()
        if job is None:
            return
        summary = split_result(db, key, job["kind"], result)
        db.execute("UPDATE jobs SET status=?,result=?,error=?,finished_at=? WHERE id=?",
                   (status, encode(summary), error, finished, key))

    def finish(self, key, status, result=None, error=None):
        with self.transaction() as db:
            self._finish(db, key, status, result or {}, error, now())

    def recover(self, key, kind, status, params, result, epochs, started, finished, error=None):
        with self.transaction() as db:
            # An older importer or a live job may already own this artifact.
            db.execute("BEGIN IMMEDIATE")
            if result.get("run_dir") and db.execute(
                "SELECT 1 FROM jobs WHERE kind=? AND json_extract(result,'$.run_dir')=?",
                (kind, result["run_dir"]),
            ).fetchone():
                return
            for field in ARTIFACT_FIELDS.values():
                if result.get(field) and db.execute(
                    """SELECT 1 FROM model_artifacts a JOIN jobs j ON j.id=a.job_id
                       WHERE j.kind=? AND a.path=?""", (kind, result[field]),
                ).fetchone():
                    return
            cursor = db.execute("""INSERT OR IGNORE INTO jobs(id,kind,status,params,started_at)
                                   VALUES(?,?,'running',?,?)""", (key, kind, encode(params), started))
            if cursor.rowcount == 0:
                return
            db.executemany("INSERT OR IGNORE INTO training_epochs VALUES(?,?,?)",
                           ((key, epoch, encode(metrics)) for epoch, metrics in epochs))
            self._finish(db, key, status, result, error, finished)

    def catalog(self):
        with self.transaction() as db:
            db.execute("BEGIN")
            datasets = [dict(row) for row in db.execute(
                "SELECT * FROM datasets ORDER BY updated_at DESC, id DESC LIMIT 200")]
            for item in datasets:
                item["stats"] = json.loads(item["stats"])
            jobs = {}
            # Keep list payload small. Result details and boxes are loaded on selection.
            for kind in ("training", "inference", "quantization"):
                jobs[kind] = [dict(row) for row in db.execute("""
                    SELECT id,status,started_at,finished_at,
                           (SELECT path FROM model_artifacts WHERE job_id=jobs.id AND format='PT') AS model,
                           json_extract(result,'$.image') AS image,
                           (SELECT path FROM model_artifacts WHERE job_id=jobs.id AND format='FP32') AS fp32,
                           COALESCE((SELECT json_extract(metrics,'$.map50') FROM model_artifacts
                                     WHERE job_id=jobs.id AND format='PT'),
                                    json_extract(result,'$.metrics.map50')) AS map50,
                           json_extract(result,'$.ratio') AS ratio,
                           (SELECT COUNT(*) FROM training_epochs e WHERE e.job_id=jobs.id) AS epochs,
                           (SELECT SUM(detection_count) FROM inference_results r WHERE r.job_id=jobs.id) AS dets
                    FROM jobs WHERE kind=? ORDER BY started_at DESC,id DESC LIMIT 200
                """, (kind,))]
        return {"datasets": datasets, **jobs}

    def detail(self, key):
        with self.transaction() as db:
            db.execute("BEGIN")
            job = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
            if job is None:
                raise ValueError("找不到任务记录")
            info = dict(job)
            info["params"] = json.loads(job["params"])
            info["result"] = assemble_result(db, job)
            info["datasets"] = [dict(row) for row in db.execute("""
                SELECT d.path, d.name,d.uploader,d.annotators,dd.stats_snapshot
                FROM job_datasets dd JOIN datasets d ON dd.dataset_id=d.id WHERE dd.job_id=?
            """, (key,))]
            for row in info["datasets"]:
                row["stats_snapshot"] = json.loads(row["stats_snapshot"])
            info["epoch_metrics"] = [
                {"epoch": row["epoch"], **json.loads(row["metrics"])}
                for row in db.execute("SELECT epoch,metrics FROM training_epochs WHERE job_id=? ORDER BY epoch", (key,))
            ]
        return info

