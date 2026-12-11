"""Common task protocol for the desktop client."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class Cancelled(Exception):
    pass


def emit(kind, **payload):
    # YOLO's terminal progress may leave its current line open.
    print("\n@@" + json.dumps({"type": kind, **payload}, ensure_ascii=False, allow_nan=False), flush=True)


def check_stop(stop_file):
    if stop_file and Path(stop_file).is_file():
        raise Cancelled


def task_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]


def history_options(parser):
    parser.add_argument("--db", default="")
    parser.add_argument("--record-key", default="")


def execute(run, args, kind=None):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    emit("status", state="running")
    store = None
    key = None
    state, result, error = "success", {}, None
    try:
        args.history = None
        if kind and args.db:
            from business_store import Store

            store = Store(args.db)
            key = args.record_key or task_id()
            params = {k: v for k, v in vars(args).items() if k not in {"history", "db", "record_key", "stop_file"}}
            store.begin(key, kind, params)
            args.history = store, key
        check_stop(args.stop_file)
        result = run(args)
    except Cancelled:
        state = "stopped"
    except Exception as exc:
        state, error = "failed", str(exc) or type(exc).__name__
    if args.history:
        try:
            store.finish(key, state, result, error)
        except Exception as exc:
            state, error = "failed", f"写入业务数据库失败：{exc}"
    if state != "success":
        emit("status", state=state, **({"error": error} if error else {}))
        return 2 if state == "stopped" else 1
    emit("status", state="success", **result)
    return 0
