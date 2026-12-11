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


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.executescript(SCHEMA)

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
        db.execute("UPDATE jobs SET status=?,result=?,error=?,finished_at=? WHERE id=?",
                   (status, encode(result), error, finished, key))
        if status != "success" and not result:
            return
        if job["kind"] == "training" and result.get("model_path"):
            db.execute("INSERT INTO model_artifacts(job_id,path,format,metrics) VALUES(?,?,?,?)",
                       (key, result["model_path"], "PT", encode(result.get("metrics", {}))))
        elif job["kind"] == "quantization":
            for fmt, field in (("FP32", "fp32_path"), ("INT8", "int8_path")):
                if result.get(field):
                    db.execute("INSERT INTO model_artifacts(job_id,path,format,metrics) VALUES(?,?,?,?)",
                               (key, result[field], fmt, encode({"size_mib": result.get(fmt.lower() + "_mb")})))
        elif job["kind"] == "inference":
            for index, row in enumerate(result.get("results", []), 1):
                metrics = {k: v for k, v in row.items() if k not in ("sample_img", "boxes")}
                db.execute("INSERT INTO inference_results VALUES(?,?,?,?,?,?,?)",
                           (key, index, row.get("model", ""), row.get("sample_img"), row.get("dets"),
                            encode(metrics), encode(row["boxes"]) if "boxes" in row else None))

    def finish(self, key, status, result=None, error=None):
        with self.transaction() as db:
            self._finish(db, key, status, result or {}, error, now())

    def recover(self, key, kind, status, params, result, epochs, started, finished, error=None):
        with self.transaction() as db:
            # An older importer or a live job may already own this artifact.
            for field in ("run_dir", "model_path"):
                if result.get(field) and db.execute(
                    "SELECT 1 FROM jobs WHERE kind=? AND json_extract(result,?)=?",
                    (kind, f"$.{field}", result[field]),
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
                           json_extract(result,'$.model_path') AS model,
                           json_extract(result,'$.image') AS image,
                           json_extract(result,'$.fp32_path') AS fp32,
                           json_extract(result,'$.metrics.map50') AS map50,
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
            info["result"] = json.loads(job["result"] or "{}")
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

