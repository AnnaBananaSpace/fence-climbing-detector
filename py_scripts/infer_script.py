"""Single-image detection and a reproducible CPU benchmark."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

from job import ROOT, check_stop, emit, execute, history_options, task_id
from detection_data import DEFAULT_DATASET, dataset_stats, prepare_dataset, resolve_images


def input_size(path, fallback):
    if path.suffix.lower() != ".onnx":
        return fallback
    import onnx

    tensor = onnx.load(path, load_external_data=False).graph.input[0].type.tensor_type
    batch, _, height, width = (d.dim_value for d in tensor.shape.dim)
    if batch not in (0, 1):
        raise ValueError(f"{path.name} 的固定批量为 {batch}，请选择批量 1 或动态模型")
    return (height, width) if height and width else fallback


def run(args):
    emit("stage", message="正在加载检测组件…")
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    paths = [Path(model).resolve() for model in args.models]
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in {".onnx", ".pt"}:
            raise ValueError(f"请选择有效的 ONNX 或 PT 模型：{path}")
    sizes = [input_size(path, args.imgsz) for path in paths]
    effective = [(size, size) if isinstance(size, int) else size for size in sizes]
    if not args.image and len(set(effective)) > 1:
        raise ValueError("对比的模型需要相同输入尺寸，请选择同一次量化导出的模型对")
    check_stop(args.stop_file)
    output = Path(args.out_dir).resolve() / task_id()
    output.mkdir(parents=True)
    data = None
    if args.image:
        preview_image = Path(args.image).resolve()
        if not preview_image.is_file():
            raise ValueError(f"图片不存在：{preview_image}")
    else:
        emit("stage", message="正在准备验证集…")
        data = Path(args.data).resolve() if args.data else prepare_dataset(
            [args.dataset_dir], output / "dataset", args.stop_file)
        if args.history and not args.data:
            store, key = args.history
            folder, stats = dataset_stats(args.dataset_dir)
            store.link_dataset(key, folder, folder.name, stats)
        val_images = resolve_images(data, "val")
        if not val_images:
            raise ValueError(f"验证集没有可读图像：{data}")
        selected = random.Random(42).sample(val_images, min(args.samples, len(val_images)))
        if not selected:
            raise ValueError("测速样本数至少为 1")
        preview_image = val_images[0]
        print(f"验证集 {len(val_images)} 张 · 每模型测速 {len(selected)} 张", flush=True)

    results = []
    for index, (path, size) in enumerate(zip(paths, sizes), 1):
        check_stop(args.stop_file)
        print(f"[{index}/{len(paths)}] {path.name} · 输入 {effective[index - 1]}", flush=True)
        emit("stage", message=f"正在加载模型并预热 · {index}/{len(paths)}")
        model = YOLO(str(path), task="detect")

        def predict(image):
            check_stop(args.stop_file)
            return model.predict(str(image), imgsz=size, conf=args.conf, device="cpu",
                                 rect=False, verbose=False)[0]

        for _ in range(3):
            predict(preview_image)
        emit("stage", message=f"正在运行推理 · 模型 {index}/{len(paths)}")
        elapsed = []
        for image in [preview_image] if args.image else selected:
            start = time.perf_counter()
            predict(image)
            elapsed.append((time.perf_counter() - start) * 1000)
        avg_ms = statistics.mean(elapsed)
        result = {"model": path.name, "size_mb": round(path.stat().st_size / 1048576, 2),
                  "avg_ms": round(avg_ms, 1), "fps": round(1000 / avg_ms, 1)}
        if data is not None:
            if effective[index - 1][0] != effective[index - 1][1]:
                raise ValueError("数据集评估需要正方形模型输入")
            emit("stage", message=f"正在验证并计算 mAP · 模型 {index}/{len(paths)}")
            print("评估验证集，计算 mAP", flush=True)
            model.add_callback("on_val_batch_end", lambda _: check_stop(args.stop_file))
            metrics = model.val(data=str(data), imgsz=effective[index - 1][0], batch=1,
                                device="cpu", workers=0, plots=False, verbose=False,
                                project=str(output), name=f"eval_{index}")
            result.update(map50=round(float(metrics.box.map50), 4),
                          map50_95=round(float(metrics.box.map), 4))
        prediction = predict(preview_image)
        path_out = output / f"{index}_{path.stem}_preview.jpg"
        prediction.save(str(path_out))
        boxes = [{"class_id": int(cid), "class_name": prediction.names[int(cid)],
                  "confidence": round(score, 6), "xyxy": [round(v, 2) for v in bounds]}
                 for cid, score, bounds in zip(prediction.boxes.cls.tolist(), prediction.boxes.conf.tolist(),
                                               prediction.boxes.xyxy.tolist())]
        result.update(sample_img=str(path_out), dets=len(boxes), boxes=boxes,
                      model_path=str(path), input_size=list(effective[index - 1]))
        results.append(result)
        emit("progress", epoch=index, total=len(paths))
    check_stop(args.stop_file)
    report = {"results": results, "run_dir": str(output), "image": str(preview_image),
              "confidence": args.conf, "data": str(data) if data else None}
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    parser.add_argument("--image")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--out-dir", default=str(ROOT / "work" / "infer_out"))
    parser.add_argument("--stop-file", default="")
    history_options(parser)
    raise SystemExit(execute(run, parser.parse_args(), "inference"))
