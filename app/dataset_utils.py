# -*- coding: utf-8 -*-
"""数据集工具：YOLO 格式校验、多数据集合并、train/val 自动划分"""
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_images_labels(folder: Path):
    """寻找 (images目录, labels目录)，支持三种布局：
    A) folder/images+labels  B) folder/train/images+labels  C) 子目录下一层成对
    """
    if (folder / "images").is_dir() and (folder / "labels").is_dir():
        return folder / "images", folder / "labels"
    for split in ("train", "val", "valid", "test"):
        d = folder / split
        if (d / "images").is_dir() and (d / "labels").is_dir():
            return d / "images", d / "labels"
    for sub in folder.iterdir():
        if sub.is_dir() and (sub / "images").is_dir() and (sub / "labels").is_dir():
            return sub / "images", sub / "labels"
    return None, None


def _read_classes(folder: Path):
    """类别名来源优先级：data.yaml > classes.txt"""
    import yaml
    y = folder / "data.yaml"
    if y.is_file():
        try:
            cfg = yaml.safe_load(y.read_text(encoding="utf-8"))
            names = cfg.get("names")
            if isinstance(names, dict):
                return [names[k] for k in sorted(names)]
            if isinstance(names, list):
                return names
        except Exception:
            pass
    for cand in (folder / "classes.txt", folder / "labels" / "classes.txt"):
        if cand.is_file():
            return [l.strip() for l in cand.read_text(encoding="utf-8").splitlines() if l.strip()]
    return None


def validate_dataset(folder):
    """校验数据集（规则 V1-V7），返回信息字典；ok=False 时 issues 列出原因"""
    folder = Path(folder)
    info = {"name": folder.name, "path": str(folder), "num_images": 0,
            "num_classes": 0, "classes": [], "ok": False, "issues": []}
    if not folder.is_dir():                                    # V1
        info["issues"].append("文件夹不存在")
        return info
    img_dir, lab_dir = _find_images_labels(folder)              # V2
    if img_dir is None:
        info["issues"].append("未找到 images/labels 目录（需 YOLO 格式）")
        return info
    images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    labels = [p for p in lab_dir.iterdir() if p.suffix.lower() == ".txt"]
    info["num_images"] = len(images)
    if not images:                                              # V3
        info["issues"].append("images 目录为空")
        return info
    stem_img = {p.stem for p in images}
    stem_lab = {p.stem for p in labels}
    missing = len(stem_img - stem_lab)
    if missing:                                                 # V4 警告不拒绝
        info["issues"].append(f"警告：{missing} 张图像缺少标注，训练时将跳过")
    for lp in labels:                                           # V5
        for ln, line in enumerate(lp.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                info["issues"].append(f"V5 {lp.name} 第{ln}行字段数应为5")
                return info
            try:
                int(float(parts[0]))
                if not all(0.0 <= float(v) <= 1.0 for v in parts[1:]):
                    info["issues"].append(f"V5 {lp.name} 第{ln}行坐标越界")
                    return info
            except ValueError:
                info["issues"].append(f"V5 {lp.name} 第{ln}行格式错误")
                return info
    classes = _read_classes(folder)                              # V6
    if classes is None:
        info["issues"].append("未找到 data.yaml 或 classes.txt，无法确定类别名")
        return info
    info["classes"] = classes
    info["num_classes"] = len(classes)
    info["ok"] = not any(i.startswith(("V", "未", "文件夹", "images")) for i in info["issues"])
    return info


def prepare_merged_dataset(folders, work_dir, val_ratio=0.1, seed=42):
    """合并多个 YOLO 数据集：按类别名建立全局表并重写ID，9:1 划分 train/val。
    返回生成的 data.yaml 路径。"""
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    (work_dir / "images").mkdir(parents=True)
    (work_dir / "labels").mkdir(parents=True)

    global_classes = []
    all_items = []  # (src_img, src_lab, id_map)
    for folder in folders:
        folder = Path(folder)
        img_dir, lab_dir = _find_images_labels(folder)
        if img_dir is None:
            raise ValueError(f"数据集 {folder.name} 不是有效的 YOLO 格式")
        classes = _read_classes(folder) or [str(i) for i in range(200)]
        id_map = {}
        for old in range(len(classes)):
            if classes[old] not in global_classes:
                global_classes.append(classes[old])
            id_map[old] = global_classes.index(classes[old])
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        for img in images:
            lab = lab_dir / (img.stem + ".txt")
            if lab.is_file():
                all_items.append((img, lab, id_map))

    if not all_items:
        raise ValueError("合并后没有任何带标注的图像")

    random.seed(seed)
    random.shuffle(all_items)
    n_val = max(1, int(len(all_items) * val_ratio))
    for split, items in (("val", all_items[:n_val]), ("train", all_items[n_val:])):
        (work_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (work_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i, (img, lab, id_map) in enumerate(items):
            new_stem = f"{split}_{i}_{img.stem}"
            shutil.copy2(img, work_dir / "images" / split / (new_stem + img.suffix))
            lines = []
            for line in lab.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if not parts:
                    continue
                new_id = id_map.get(int(float(parts[0])), int(float(parts[0])))
                lines.append(" ".join([str(new_id)] + parts[1:]))
            (work_dir / "labels" / split / (new_stem + ".txt")).write_text(
                "\n".join(lines), encoding="utf-8")

    import yaml
    cfg = {"train": str(work_dir / "images" / "train"),
           "val": str(work_dir / "images" / "val"),
           "nc": len(global_classes), "names": global_classes}
    ypath = work_dir / "data.yaml"
    ypath.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return ypath
