"""Exercise fresh databases and v1 history upgrades without models or Qt."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py_scripts"))
from business_store import Store, encode

TRAIN = {"model_path": "output.pt", "metrics": {"map50": 0.7}, "run_dir": "run1"}
QUANT = {"fp32_path": "a.onnx", "int8_path": "b.onnx", "fp32_mb": 10, "int8_mb": 3,
         "ratio": 3.33, "imgsz": 640}
INFER = {"image": "image.jpg", "results": [
    {"model": "a", "dets": 1, "sample_img": "preview.jpg", "avg_ms": 42,
     "boxes": [{"class_id": 0, "confidence": 0.9}]},
    {"model": "b", "dets": 0, "boxes": []},
]}


class HistoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "history.sqlite3"
        self.store = Store(self.path)

    def populate(self):
        for kind, data in (("training", TRAIN), ("quantization", QUANT), ("inference", INFER)):
            self.store.begin(kind, kind, {})
            self.store.finish(kind, "success", data)

    def verify(self):
        catalog = self.store.catalog()
        self.assertEqual(catalog["training"][0]["model"], "output.pt")
        self.assertEqual(catalog["training"][0]["map50"], 0.7)
        self.assertEqual(catalog["quantization"][0]["fp32"], "a.onnx")
        self.assertEqual(catalog["inference"][0]["dets"], 1)
        for key, data in (("training", TRAIN), ("quantization", QUANT), ("inference", INFER)):
            self.assertEqual(self.store.detail(key)["result"], data)
        with self.store.transaction() as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(db.execute("SELECT count(*) FROM model_artifacts").fetchone()[0], 3)
            for row in db.execute("SELECT result FROM jobs"):
                self.assertFalse(set(json.loads(row[0])) & {
                    "results", "model_path", "metrics", "fp32_path", "int8_path", "fp32_mb", "int8_mb"})
            for row in db.execute("SELECT metrics FROM inference_results"):
                self.assertFalse(set(json.loads(row[0])) & {"model", "boxes", "dets", "sample_img"})

    def test_finish_and_read(self):
        self.populate()
        self.verify()
        with self.store.transaction() as db:
            db.execute("UPDATE model_artifacts SET path='moved.pt' WHERE format='PT'")
        self.assertEqual(self.store.detail("training")["result"]["model_path"], "moved.pt")
        self.assertEqual(self.store.catalog()["training"][0]["model"], "moved.pt")

    def test_upgrade_twice_and_recover(self):
        self.populate()
        with self.store.transaction() as db:
            db.execute("PRAGMA user_version=0")
            db.execute("DELETE FROM model_artifacts WHERE format='INT8'")
            db.execute("DELETE FROM inference_results WHERE result_no=2")
            db.execute("""UPDATE inference_results SET metrics=json_set(metrics,'$.dets',1,'$.model','a')""")
            for kind, data in (("training", TRAIN), ("quantization", QUANT), ("inference", INFER)):
                db.execute("UPDATE jobs SET result=? WHERE kind=?", (encode(data), kind))
        for _ in range(2):
            self.store = Store(self.path)
            self.verify()
        self.store.recover("second", "training", "success", {}, {"model_path": "output.pt"},
                           [], "start", "end")
        self.assertEqual(len(self.store.catalog()["training"]), 1)

    def test_transaction_rollback_and_retry(self):
        self.store.begin("q", "quantization", {})
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.finish("q", "success", dict(QUANT, int8_path="a.onnx"))
        self.assertEqual(self.store.detail("q")["status"], "running")
        self.assertEqual(self.store.detail("q")["result"], {})
        self.store.finish("q", "success", QUANT)
        self.assertEqual(self.store.detail("q")["result"], QUANT)

    def test_failed_and_incomplete(self):
        self.store.begin("f", "inference", {})
        self.store.finish("f", "failed", error="failed")
        self.assertEqual(self.store.detail("f")["result"], {})
        self.store.recover("old", "training", "interrupted", {}, {"metrics": {"map50": 0.4}},
                           [], "a", "b")
        self.assertEqual(self.store.catalog()["training"][0]["map50"], 0.4)


if __name__ == "__main__":
    unittest.main()

