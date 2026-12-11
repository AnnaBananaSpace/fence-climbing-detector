"""Read, register and recover business records through the Qt process protocol."""
import argparse
import csv
import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from job import ROOT, execute
from business_store import Store
from detection_data import dataset_stats


def stamp(path):
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(sep=" ", timespec="seconds")


def recovered_start(name, fallback):
    match = re.search(r"\d{8}_\d{6}", name)
    if match:
        return datetime.strptime(match.group(), "%Y%m%d_%H%M%S").isoformat(sep=" ")
    return stamp(fallback)


def recover_training(store, root):
    import yaml
    metric_keys = {"metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map50_95",
                   "metrics/precision(B)": "precision", "metrics/recall(B)": "recall"}
    for args in sorted(root.glob("models/train_*/run/args.yaml")):
        run_dir = args.parent
        rows_path = run_dir / "results.csv"
        if not rows_path.is_file():
            continue
        settings = yaml.safe_load(args.read_text(encoding="utf-8-sig"))
        epochs = []
        with rows_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                row = {key.strip(): value for key, value in row.items() if key and value}
                epoch = int(row.pop("epoch"))
                numeric = {key: float(value) for key, value in row.items()}
                epochs.append((epoch, {key: value for key, value in numeric.items() if math.isfinite(value)}))
        if not epochs:
            continue
        tag = run_dir.parent.name.removeprefix("train_")
        promoted = root / "models" / f"climb_{tag}.pt"
        checkpoint = run_dir / "weights" / "best.pt"
        completed = promoted.is_file() or (checkpoint.is_file() and epochs[-1][0] >= (settings.get("epochs") or 1))
        result = {"run_dir": str(run_dir), "data": settings.get("data"),
                  "metrics_source": "历史 CSV 最后记录轮次",
                  "metrics": {label: epochs[-1][1][key] for key, label in metric_keys.items() if key in epochs[-1][1]}}
        if promoted.is_file() or checkpoint.is_file():
            result["model_path"] = str(promoted if promoted.is_file() else checkpoint)
        store.recover(f"archive-train:{tag}", "training", "success" if completed else "interrupted",
                      settings, result, epochs, recovered_start(tag, args), stamp(rows_path))


def recover_inference(store, root):
    for report in sorted(root.glob("work/infer_out/*/results.json")):
        result = json.loads(report.read_text(encoding="utf-8-sig"))
        tag = report.parent.name
        result.setdefault("run_dir", str(report.parent))
        params = {"image": result.get("image"), "data": result.get("data"),
                  "conf": result.get("confidence"), "models": [row.get("model") for row in result["results"]]}
        if not result.get("data") and len(result["results"]) > 1:
            params["mode"] = "历史模型对比（原报告未记录验证集路径）"
        store.recover(f"archive-infer:{tag}", "inference", "success", params, result,
                      [], recovered_start(tag, report), stamp(report))


def recover_legacy(store, root):
    old = root / "data" / "models.db"
    if not old.is_file():
        return
    with closing(sqlite3.connect(old.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "datasets" in tables:
            for row in db.execute("SELECT * FROM datasets"):
                if not row["path"] or not Path(row["path"]).is_dir():
                    continue
                try:
                    path, stats = dataset_stats(row["path"])
                    store.register(path, path.name, stats)
                except (OSError, ValueError):
                    continue
        if "trainings" in tables:
            for row in db.execute("SELECT * FROM trainings"):
                if not row["model_path"] and not row["metrics"]:
                    continue
                params = json.loads(row["params"] or "{}")
                if not isinstance(params, dict):
                    params = {"legacy_parameters": params}
                params["legacy_dataset_ids"] = json.loads(row["dataset_ids"] or "[]")
                result = {"model_path": row["model_path"], "metrics": json.loads(row["metrics"] or "{}")}
                status = row["status"]
                if status not in ("success", "failed", "stopped"):
                    status = "interrupted"
                try:
                    started = datetime.fromisoformat(row["started_at"]).isoformat(sep=" ")
                except (TypeError, ValueError):
                    started = recovered_start(Path(row["model_path"] or "").stem, old)
                store.recover(f"legacy-train:{row['id']}", "training", status, params, result,
                              [], started, row["finished_at"] or started)


def run(args):
    store = Store(args.db)
    if args.action == "register":
        path, stats = dataset_stats(args.dataset)
        store.register(path, path.name, stats, args.uploader, args.annotators)
    elif args.action == "detail":
        return {"entry": store.detail(args.key)}
    elif args.action == "settle":
        store.finish(args.key, args.state, error=args.error or None)
        return {}
    elif args.action == "recover":
        root = Path(args.archive_root).resolve()
        if args.dataset:
            path, stats = dataset_stats(args.dataset)
            store.register(path, path.name, stats)
        recover_training(store, root)
        recover_inference(store, root)
        recover_legacy(store, root)
    return store.catalog()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("list", "register", "detail", "settle", "recover"))
    parser.add_argument("--db", required=True)
    parser.add_argument("--dataset", default="")
    parser.add_argument("--uploader", default="")
    parser.add_argument("--annotators", default="")
    parser.add_argument("--key", default="")
    parser.add_argument("--state", choices=("failed", "stopped", "interrupted"), default="interrupted")
    parser.add_argument("--error", default="")
    parser.add_argument("--archive-root", default=str(ROOT))
    parser.add_argument("--stop-file", default="")
    raise SystemExit(execute(run, parser.parse_args()))
