"""Данные: загрузка датасетов в формате YOLO (в т.ч. COCO128), разбиение,
синтетический датасет для отладки и сохранение/загрузка предсказаний между ноутбуками."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from det_core import Detections

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# =============================================================================
# Датасет
# =============================================================================
@dataclass
class DetectionDataset:
    """Изображения и разметка к ним. image_id = имя файла без расширения."""
    image_paths: list[Path]
    ground_truth: list[Detections]
    names: dict[int, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.image_paths)

    @property
    def image_ids(self) -> list[str]:
        return [p.stem for p in self.image_paths]

    def subset(self, idx: Sequence[int]) -> "DetectionDataset":
        return DetectionDataset([self.image_paths[i] for i in idx],
                                [self.ground_truth[i] for i in idx], self.names)

    def split_indices(self, fraction: float = 0.5, seed: int = 0) -> tuple[list[int], list[int]]:
        """Детерминированное случайное разбиение индексов, например на (calib, test)."""
        perm = np.random.default_rng(seed).permutation(len(self))
        k = int(round(len(self) * fraction))
        return sorted(perm[:k].tolist()), sorted(perm[k:].tolist())

    def class_support(self) -> dict[int, int]:
        if not self.ground_truth:
            return {}
        u, c = np.unique(np.concatenate([g.labels for g in self.ground_truth]), return_counts=True)
        return {int(k): int(v) for k, v in zip(u, c)}

    def class_name(self, c: int) -> str:
        return self.names.get(int(c), str(c))


def label_path_for(img_path: Path) -> Path:
    """images/.../x.jpg -> labels/.../x.txt (соглашение ultralytics)."""
    parts = list(Path(img_path).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(label_path: Path, width: int, height: int, image_id: str) -> Detections:
    """Строки «class cx cy w h» (нормированные) -> Detections в пикселях."""
    if not Path(label_path).exists():
        return Detections.empty("gt", image_id)
    rows = [ln.split() for ln in Path(label_path).read_text().splitlines() if ln.strip()]
    if not rows:
        return Detections.empty("gt", image_id)
    arr = np.array([r[:5] for r in rows], dtype=np.float64)
    cls, cx, cy, w, h = arr.T
    boxes = np.stack([(cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height], axis=1)
    return Detections(boxes, np.ones(len(arr)), cls.astype(int), "gt", image_id)


def load_yolo_dataset(images_dir: str | Path, names: Optional[dict] = None,
                      limit: Optional[int] = None) -> DetectionDataset:
    from PIL import Image

    images_dir = Path(images_dir)
    paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)[:limit]
    if not paths:
        raise FileNotFoundError(f"В {images_dir} не найдено изображений")
    gts = []
    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
        gts.append(read_yolo_labels(label_path_for(p), w, h, p.stem))
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    return DetectionDataset(paths, gts, dict(names or {}))


def load_coco128(split: str = "val", limit: Optional[int] = None) -> DetectionDataset:
    """COCO128 через ultralytics (скачивается при первом вызове).

    В coco128.yaml train и val — ОДНИ И ТЕ ЖЕ 128 изображений, поэтому для подбора
    весов и оценки используйте разбиение split_indices().
    """
    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset("coco128.yaml")
    return load_yolo_dataset(info[split], names=info["names"], limit=limit)


# =============================================================================
# Синтетический датасет (для проверки ноутбуков без нейросетей)
# =============================================================================
def make_synthetic_yolo_dataset(root: str | Path, n_images: int = 40, num_classes: int = 3,
                                size: tuple[int, int] = (320, 240), seed: int = 0,
                                max_objects: int = 4, min_rel_size: float = 0.02) -> Path:
    """Создаёт root/images/val/*.jpg и root/labels/val/*.txt. Возвращает путь к изображениям."""
    from PIL import Image

    root = Path(root)
    img_dir, lbl_dir = root / "images" / "val", root / "labels" / "val"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    W, H = size
    for i in range(n_images):
        stem = f"img_{i:04d}"
        Image.new("RGB", (W, H), (114, 114, 114)).save(img_dir / f"{stem}.jpg")
        lines = []
        for _ in range(rng.integers(1, max_objects + 1)):
            w, h = rng.uniform(min_rel_size, 0.4), rng.uniform(min_rel_size, 0.4)
            cx, cy = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
            lines.append(f"{rng.integers(num_classes)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return img_dir


# =============================================================================
# Обмен результатами между ноутбуками
# =============================================================================
def save_predictions(path: str | Path, dataset: DetectionDataset,
                     predictions: dict[str, list[Detections]], meta: Optional[dict] = None) -> Path:
    """Сохраняет датасет, предсказания всех моделей и метаданные (время, конфиги) в один файл."""
    for name, preds in predictions.items():
        if [p.image_id for p in preds] != dataset.image_ids:
            raise ValueError(f"Порядок изображений у '{name}' не совпадает с датасетом")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"dataset": dataset, "predictions": predictions, "meta": meta or {}}, f)
    return path


def load_predictions(path: str | Path) -> tuple[DetectionDataset, dict[str, list[Detections]], dict]:
    with open(path, "rb") as f:
        bundle: dict[str, Any] = pickle.load(f)
    return bundle["dataset"], bundle["predictions"], bundle.get("meta", {})
