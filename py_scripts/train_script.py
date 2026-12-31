"""YOLO training worker for the Qt app."""
import argparse
import math
import shutil
from pathlib import Path

from job import ROOT, check_stop, emit, execute, history_options, task_id
from detection_data import dataset_stats, prepare_dataset


def run(args):
    emit("stage", message="正在加载 PyTorch 和 YOLO…")
    import torch
    from ultralytics import YOLO

    check_stop(args.stop_file)
    torch.set_num_threads(4)
    run_id = task_id()
    models_dir = Path(args.models_dir).resolve()
    run_dir = models_dir / f"train_{run_id}"
    emit("stage", message="正在检查数据集并按原图分组…")
    data = prepare_dataset(args.datasets, Path(args.work_dir) / f"split_{run_id}", args.stop_file)
    if args.history:
        store, key = args.history
        for source in args.datasets:
            check_stop(args.stop_file)
            folder, stats = dataset_stats(source)
            store.link_dataset(key, folder, folder.name, stats)
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    if device == "0" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 无可用 CUDA，请选择自动或 CPU")
    print(f"训练设备：{device} · 数据划分：{data}", flush=True)
    check_stop(args.stop_file)
    device_label = "CPU" if device == "cpu" else "CUDA GPU 0"
    emit("stage", message=f"正在初始化模型与数据加载器（{device_label}）…")
    model = YOLO(args.weights)
    batch = 0

    def train_epoch_start(trainer):
        nonlocal batch
        check_stop(args.stop_file)
        batch = 0
        emit("stage", message=f"{device_label} 训练中 · 第 {trainer.epoch + 1}/{args.epochs} 轮 · 准备首批数据")

    def train_batch_end(trainer):
        nonlocal batch
        check_stop(args.stop_file)
        batch += 1
        batches = len(trainer.train_loader)
        epoch = trainer.epoch + 1
        emit("stage", message=f"{device_label} 训练中 · 第 {epoch}/{args.epochs} 轮 · 批次 {batch}/{batches}",
             current=(epoch - 1) * batches + batch, total=args.epochs * batches)

    def validation_start(_):
        check_stop(args.stop_file)
        emit("stage", message="本轮批次已完成，正在验证并计算 mAP…")

    def stop_callback(_):
        check_stop(args.stop_file)

    def report(trainer):
        check_stop(args.stop_file)
        epoch = int(trainer.epoch) + 1
        if epoch > args.epochs:
            return
        emit("progress", epoch=epoch, total=args.epochs)
        metrics = {key: round(float(value), 4) for key, value in trainer.metrics.items()
                   if math.isfinite(float(value))}
        losses = getattr(trainer, "tloss", None)
        if losses is not None:
            loss = sum(float(v) for v in losses.values()) if isinstance(losses, dict) else float(losses.sum())
            if math.isfinite(loss):
                metrics["train/loss"] = round(loss, 4)
        if args.history:
            store, key = args.history
            store.epoch(key, epoch, metrics)
        emit("metrics", epoch=epoch, **metrics)

    model.add_callback("on_train_epoch_start", train_epoch_start)
    model.add_callback("on_train_batch_end", train_batch_end)
    model.add_callback("on_val_start", validation_start)
    model.add_callback("on_val_batch_end", stop_callback)
    model.add_callback("on_fit_epoch_end", report)
    results = model.train(data=str(data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                          lr0=args.lr0, optimizer="AdamW", device=device, workers=0,
                          project=str(run_dir), name="run", exist_ok=True, patience=20,
                          seed=42, plots=True, amp=False if device == "cpu" else True)
    check_stop(args.stop_file)
    emit("stage", message="正在保存最佳权重…")
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError("训练未产生 best.pt")
    dest = models_dir / f"climb_{run_id}.pt"
    temporary = dest.with_suffix(".tmp")
    try:
        shutil.copyfile(best, temporary)
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)
    box = results.box
    return {"model_path": str(dest), "run_dir": str(model.trainer.save_dir), "data": str(data), "device": device,
            "metrics": {"map50": round(float(box.map50), 4), "map50_95": round(float(box.map), 4),
                        "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--work-dir", default=str(ROOT / "work" / "cpp_train"))
    parser.add_argument("--models-dir", default=str(ROOT / "models"))
    parser.add_argument("--weights", default="yolo11n.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "0"])
    parser.add_argument("--stop-file", default="")
    history_options(parser)
    raise SystemExit(execute(run, parser.parse_args(), "training"))

