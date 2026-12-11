"""Prepare the app's reproducible, group-aware YOLO dataset."""
import hashlib
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

from app.dataset_utils import IMG_EXTS, _find_images_labels, validate_dataset
from job import ROOT, check_stop

DEFAULT_DATASET = ROOT / "datasets" / "翻越围栏climbing-detection.v1i.yolov8"


def dataset_folder(path):
    folder = Path(path).resolve()
    if folder.is_dir() and not (folder / "data.yaml").is_file():
        configs = list(folder.glob("*/data.yaml"))
        if len(configs) == 1 and _find_images_labels(folder)[0] is None:
            return configs[0].parent
    return folder


def resolve_images(config_file, split):
    config_file = Path(config_file).resolve()
    config = yaml.safe_load(config_file.read_text(encoding="utf-8-sig"))
    root = (config_file.parent / config.get("path", "")).resolve()
    paths = config.get(split)
    images = []
    for entry in paths if isinstance(paths, list) else ([paths] if paths else []):
        path = (root / entry).resolve()
        if not path.exists() and entry.startswith("../"):
            path = (root / entry[3:]).resolve()
        if path.is_dir():
            images.extend(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                p = (path.parent / line.strip()).resolve()
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    images.append(p)
        elif path.is_file() and path.suffix.lower() in IMG_EXTS:
            images.append(path)
    return sorted(set(images))


def label_path(image):
    parts = list(image.parts)
    image_index = max((i for i, part in enumerate(parts) if part == "images"), default=-1)
    if image_index < 0:
        raise ValueError(f"图像路径缺少 images 目录：{image}")
    parts[image_index] = "labels"
    return Path(*parts).with_suffix(".txt")


def dataset_stats(path):
    folder = dataset_folder(path)
    info = validate_dataset(folder)
    if not info["ok"]:
        raise ValueError(f"{folder.name}：{'；'.join(info['issues'])}")
    image_dir, label_dir = _find_images_labels(folder)
    config = folder / "data.yaml"
    splits = {}
    pairs = {}
    if config.is_file():
        for split in ("train", "val", "test"):
            images = resolve_images(config, split)
            if images:
                splits[split] = len(images)
                pairs.update((image, label_path(image)) for image in images)
    if not pairs:
        pairs = {image: label_dir / (image.stem + ".txt") for image in image_dir.iterdir()
                 if image.is_file() and image.suffix.lower() in IMG_EXTS}
    classes = info["classes"]
    counts = [0] * len(classes)
    labelled = positive = 0
    for label in pairs.values():
        if not label.is_file():
            continue
        labelled += 1
        lines = [line.split() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        positive += bool(lines)
        for parts in lines:
            value = float(parts[0])
            if len(parts) != 5 or not value.is_integer() or not 0 <= value < len(classes):
                raise ValueError(f"标注格式或类别无效：{label.name}")
            counts[int(value)] += 1
    return folder, {"images": len(pairs), "labeled_images": labelled, "positive_images": positive,
                    "missing_labels": len(pairs) - labelled, "boxes": sum(counts), "splits": splits,
                    "classes": [{"id": i, "name": name, "boxes": counts[i]} for i, name in enumerate(classes)]}


def prepare_dataset(folders, output, stop_file=""):
    groups = defaultdict(list)
    names = []
    image_hashes = {}
    for source in folders:
        check_stop(stop_file)
        folder = dataset_folder(source)
        info = validate_dataset(folder)
        if not info["ok"]:
            raise ValueError(f"{folder.name}：{'；'.join(info['issues'])}")
        for issue in info["issues"]:
            print(issue, flush=True)
        mapping = {}
        for index, name in enumerate(info["classes"]):
            if name not in names:
                names.append(name)
            mapping[index] = names.index(name)
        image_dir, label_dir = _find_images_labels(folder)
        config = folder / "data.yaml"
        declared_val = resolve_images(config, "val") if config.is_file() else []
        declared_train = resolve_images(config, "train") if config.is_file() else []
        sources = [(image_dir, label_dir, sorted(image_dir.iterdir()))]
        if declared_train or declared_val:
            sources = [(None, None, sorted(set(declared_train + declared_val)))]
        for _, labels, images in sources:
            for image in images:
                check_stop(stop_file)
                if not image.is_file() or image.suffix.lower() not in IMG_EXTS:
                    continue
                label = label_path(image) if labels is None else labels / (image.stem + ".txt")
                if not label.is_file():
                    continue
                match = re.match(r"^(.+)\.rf\.[0-9a-f]+$", image.stem, re.IGNORECASE)
                group = (str(folder), match.group(1).casefold() if match else image.stem.casefold())
                digest = hashlib.sha256(image.read_bytes()).digest()
                if digest in image_hashes:
                    continue
                image_hashes[digest] = group
                lines = []
                for line_no, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                    if not line.strip():
                        continue
                    try:
                        cls, x, y, width, height = map(float, line.split())
                        if cls not in mapping or not (0 <= x <= 1 and 0 <= y <= 1 and
                                                     0 < width <= 1 and 0 < height <= 1):
                            raise ValueError
                    except ValueError:
                        raise ValueError(f"{label.name} 第 {line_no} 行类别或坐标无效") from None
                    lines.append(f"{mapping[int(cls)]} {x:g} {y:g} {width:g} {height:g}")
                groups[group].append((image, lines, image in declared_val))
    if len(groups) < 2:
        raise ValueError("至少需要两组带标注的原始图片，才能划分训练集和验证集")

    keys = sorted(groups)
    predefined = len(folders) == 1 and any(item[2] for group in groups.values() for item in group)
    if predefined:
        validation = {key for key in keys if any(item[2] for item in groups[key])}
    else:
        random.Random(42).shuffle(keys)
        validation = set(keys[:max(1, round(len(keys) * 0.10))])
    if len(validation) == len(keys):
        raise ValueError("预设验证集覆盖全部原图组，无法独立划分")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for split in ("train", "val"):
        images = output / "images" / split
        labels = output / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        count = positive = 0
        for key in keys:
            if (key in validation) != (split == "val"):
                continue
            for source, lines, _ in groups[key]:
                check_stop(stop_file)
                name = f"{count:05d}_{source.stem}"
                shutil.copy2(source, images / (name + source.suffix.lower()))
                (labels / (name + ".txt")).write_text("\n".join(lines), encoding="utf-8")
                count += 1
                positive += bool(lines)
        if not positive:
            raise ValueError(f"{split} 划分中没有目标框，请检查数据集")
        counts[split] = count
    config_file = output / "data.yaml"
    config_file.write_text(yaml.safe_dump({
        "train": str(output / "images" / "train"), "val": str(output / "images" / "val"),
        "nc": len(names), "names": names,
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"共 {len(groups)} 个原图组 · 训练 {counts['train']} 张 · 验证 {counts['val']} 张", flush=True)
    return config_file
