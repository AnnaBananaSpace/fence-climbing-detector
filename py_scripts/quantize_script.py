"""Export a matched pair of FP32 and dynamic INT8 ONNX models."""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from job import ROOT, check_stop, emit, execute, history_options, task_id


def run(args):
    emit("stage", message="正在加载 ONNX 导出与量化组件…")
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from ultralytics import YOLO

    torch.set_num_threads(4)
    source = Path(args.model).resolve()
    if not source.is_file() or source.suffix.lower() != ".pt":
        raise ValueError(f"请选择有效的 PT 权重：{source}")
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{source.stem}_{task_id()}"
    with TemporaryDirectory(prefix=".export_", dir=output) as scratch:
        work = Path(scratch) / "pair"
        work.mkdir()
        weight = work / source.name
        shutil.copyfile(source, weight)
        check_stop(args.stop_file)

        emit("stage", message="正在导出 FP32 ONNX 模型…")
        print(f"导出 FP32 ONNX · {args.imgsz} × {args.imgsz}", flush=True)
        fp32 = Path(YOLO(str(weight)).export(format="onnx", imgsz=args.imgsz,
                                             opset=args.opset, simplify=False, dynamic=False,
                                             device="cpu"))
        weight.unlink()
        emit("progress", epoch=1, total=3)
        check_stop(args.stop_file)

        emit("stage", message="正在量化模型权重…")
        print("量化卷积及线性层权重", flush=True)
        int8 = work / f"{source.stem}_int8.onnx"
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8,
                         extra_options={"QuantizeEmbeddings": False})
        emit("progress", epoch=2, total=3)
        check_stop(args.stop_file)

        emit("stage", message="正在用 CPU 校验两份 ONNX 模型…")
        print("在 CPU 上校验两份模型的输入与输出", flush=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        for path in (fp32, int8):
            session = ort.InferenceSession(str(path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            image = session.get_inputs()[0]
            outputs = session.run(None, {image.name: np.zeros(image.shape, dtype=np.float32)})
            if not outputs or not all(np.isfinite(tensor).all() for tensor in outputs):
                raise RuntimeError(f"{path.name} 推理输出无效")
            del session
        emit("progress", epoch=3, total=3)
        check_stop(args.stop_file)
        size32, size8 = fp32.stat().st_size, int8.stat().st_size
        work.rename(destination)
    return {"fp32_path": str(destination / fp32.name), "int8_path": str(destination / int8.name),
            "fp32_mb": round(size32 / 1048576, 2), "int8_mb": round(size8 / 1048576, 2),
            "ratio": round(size32 / size8, 2), "imgsz": args.imgsz}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "models" / "quant"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--stop-file", default="")
    history_options(parser)
    raise SystemExit(execute(run, parser.parse_args(), "quantization"))
