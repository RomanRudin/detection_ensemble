"""Адаптеры моделей детекции. Каждая модель приводит выходы к Detections.

Зарегистрированные типы (для build_detector(type=..., ...)):
    "ultralytics" — YOLOv8/v11, RT-DETR (ultralytics);
    "torchvision" — ssd300_vgg16, ssdlite320_mobilenet_v3_large, fasterrcnn_*, retinanet_*, fcos_*;
    "synthetic"   — имитация детектора по разметке (отладка без нейросетей).
Тяжёлые библиотеки импортируются лениво, в конструкторе адаптера.
"""
from __future__ import annotations

import hashlib
import pickle
import time
import zlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np

from data_utils import label_path_for, read_yolo_labels
from det_core import Detections, Registry, coco91_to_coco80

DETECTOR_REGISTRY = Registry("детектор")
register_detector = DETECTOR_REGISTRY.register


def build_detector(type: str, **kwargs: Any) -> "BaseDetector":  # noqa: A002 (поле конфига)
    return DETECTOR_REGISTRY.build(type, **kwargs)


def image_id_of(image: Any, index: int) -> str:
    return Path(image).stem if isinstance(image, (str, Path)) else str(index)


# =============================================================================
# Базовый класс
# =============================================================================
class BaseDetector(ABC):
    """Обязанности адаптера: по одному Detections на изображение в том же порядке;
    боксы xyxy в пикселях исходника; классы COCO-80; image_id = имя файла без расширения;
    уникальный name (по нему ищутся веса модели в ансамбле)."""

    def __init__(self, name: str, conf_thr: float = 0.001, batch_size: int = 16,
                 device: Optional[str] = None):
        self.name = name
        self.conf_thr = conf_thr  # низкий порог: для mAP и ансамбля нужны и слабые боксы
        self.batch_size = batch_size
        self.device = device
        self.last_inference_s: float = 0.0

    @abstractmethod
    def _predict_batch(self, images: Sequence[Any], start_index: int) -> list[Detections]:
        ...

    def predict(self, images: Sequence[Any], progress: bool = True) -> list[Detections]:
        out: list[Detections] = []
        n = len(images)
        t0 = time.perf_counter()
        for s in range(0, n, self.batch_size):
            out.extend(self._predict_batch(images[s:s + self.batch_size], s))
            if progress:
                print(f"\r[{self.name}] {min(s + self.batch_size, n)}/{n}", end="", flush=True)
        self.last_inference_s = time.perf_counter() - t0
        if progress:
            print(f"  ({self.last_inference_s:.1f} с, "
                  f"{1000 * self.last_inference_s / max(n, 1):.1f} мс/изобр.)")
        return out

    def cache_key(self) -> str:
        skip = {"batch_size", "device", "last_inference_s"}
        params = {k: v for k, v in sorted(vars(self).items())
                  if not k.startswith("_") and k not in skip}
        return hashlib.md5(repr(params).encode()).hexdigest()[:10]

    @staticmethod
    def _to_detections(boxes, scores, labels, name: str, image_id: str,
                       label_map: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Detections:
        labels = np.asarray(labels, dtype=np.int64)
        if label_map is not None:
            labels = label_map(labels)
        keep = labels >= 0
        return Detections(np.asarray(boxes)[keep], np.asarray(scores)[keep], labels[keep],
                          name, image_id)


def predict_cached(detector: BaseDetector, image_paths: Sequence[Path],
                   cache_dir: Optional[str | Path] = None, progress: bool = True) -> list[Detections]:
    """Инференс с кешем на диске (ключ = параметры модели + список изображений).

    Кеш общий для всех ноутбуков: модель, уже запущенная в одном пайплайне, в других
    берётся из кеша. Время инференса тоже сохраняется (detector.last_inference_s).
    """
    if cache_dir is None:
        return detector.predict(list(image_paths), progress)
    ids = hashlib.md5("|".join(map(str, image_paths)).encode()).hexdigest()[:10]
    path = Path(cache_dir) / f"{detector.name}_{detector.cache_key()}_{ids}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            cached = pickle.load(f)
        detector.last_inference_s = cached["inference_s"]
        if progress:
            print(f"[{detector.name}] из кеша ({path.name})")
        return cached["predictions"]
    preds = detector.predict(list(image_paths), progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"predictions": preds, "inference_s": detector.last_inference_s}, f)
    return preds


# Профили синтетических заменителей реальных моделей (режим USE_SYNTHETIC):
# recall по классам случайный из диапазона, small_recall — множитель для маленьких объектов.
SYNTHETIC_PROFILES: dict[str, dict] = {
    "yolov8n": dict(recall_range=(0.60, 0.95), small_recall=0.8, jitter=0.04, fp_per_image=8),
    "ssd300": dict(recall_range=(0.40, 0.95), small_recall=0.3, jitter=0.07, fp_per_image=12),
    "retinanet": dict(recall_range=(0.55, 0.95), small_recall=0.6, jitter=0.05, fp_per_image=10),
}
_DEFAULT_PROFILE = dict(recall_range=(0.5, 0.9), small_recall=0.6, jitter=0.06, fp_per_image=10)


def synthetic_stand_in(cfg: Mapping[str, Any], num_classes: int = 80) -> dict:
    """Конфиг синтетического детектора с тем же именем, что и у реальной модели."""
    name = cfg["name"]
    prof = SYNTHETIC_PROFILES.get(name, _DEFAULT_PROFILE)
    seed = zlib.crc32(name.encode()) % 10_000
    rng = np.random.default_rng(seed)
    recall = {c: float(rng.uniform(*prof["recall_range"])) for c in range(num_classes)}
    return dict(type="synthetic", name=name, recall=recall, small_recall=prof["small_recall"],
                jitter=prof["jitter"], fp_per_image=prof["fp_per_image"],
                num_classes=num_classes, seed=seed)


# =============================================================================
# ultralytics
# =============================================================================
@register_detector("ultralytics")
class UltralyticsDetector(BaseDetector):
    """weights — 'yolov8n.pt' (скачивается автоматически) или путь; nms_iou=0.7 как в `yolo val`.
    Предобученные на COCO модели ultralytics уже выдают классы COCO-80."""

    def __init__(self, name: str = "yolov8n", weights: str = "yolov8n.pt",
                 conf_thr: float = 0.001, nms_iou: float = 0.7, imgsz: int = 640,
                 max_det: int = 300, batch_size: int = 16, device: Optional[str] = None):
        super().__init__(name, conf_thr, batch_size, device)
        from ultralytics import YOLO

        self.weights, self.nms_iou, self.imgsz, self.max_det = weights, nms_iou, imgsz, max_det
        self._model = YOLO(weights)

    def _predict_batch(self, images: Sequence[Any], start_index: int) -> list[Detections]:
        sources = [x if hasattr(x, "shape") else str(x) for x in images]
        results = self._model.predict(source=sources, conf=self.conf_thr, iou=self.nms_iou,
                                      imgsz=self.imgsz, max_det=self.max_det,
                                      device=self.device, verbose=False)
        return [self._to_detections(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                    r.boxes.cls.cpu().numpy(), self.name,
                                    image_id_of(img, start_index + i))
                for i, (img, r) in enumerate(zip(images, results))]


# =============================================================================
# torchvision
# =============================================================================
@register_detector("torchvision")
class TorchvisionDetector(BaseDetector):
    """arch — имя в torchvision.models.get_model; weights='DEFAULT' — предобученные на COCO.
    model_kwargs — параметры конструктора, для SSD например
    {'detections_per_img': 300, 'nms_thresh': 0.45}. Порог score по умолчанию = conf_thr.
    Модели torchvision возвращают классы COCO-91 -> переводятся в COCO-80 (coco91=True)."""

    def __init__(self, name: str = "ssd300", arch: str = "ssd300_vgg16", weights: str = "DEFAULT",
                 conf_thr: float = 0.001, model_kwargs: Optional[dict] = None, coco91: bool = True,
                 batch_size: int = 8, device: Optional[str] = None):
        import torch
        import torchvision

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        super().__init__(name, conf_thr, batch_size, device)
        self.arch, self.weights, self.coco91 = arch, weights, coco91
        self.model_kwargs = dict(model_kwargs or {})
        if not any(k in self.model_kwargs for k in ("score_thresh", "box_score_thresh")):
            self.model_kwargs["box_score_thresh" if "rcnn" in arch else "score_thresh"] = conf_thr
        self._torch = torch
        self._model = torchvision.models.get_model(arch, weights=weights, **self.model_kwargs)
        self._model.eval().to(device)

    def _load(self, image: Any):
        torch = self._torch
        if hasattr(image, "shape"):  # numpy HxWx3 RGB uint8
            t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        else:
            from torchvision.io import ImageReadMode, read_image
            t = read_image(str(image), mode=ImageReadMode.RGB)
        return (t.float() / 255.0).to(self.device)

    def _predict_batch(self, images: Sequence[Any], start_index: int) -> list[Detections]:
        with self._torch.inference_mode():
            outputs = self._model([self._load(im) for im in images])
        label_map = coco91_to_coco80 if self.coco91 else None
        return [self._to_detections(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(),
                                    o["labels"].cpu().numpy(), self.name,
                                    image_id_of(img, start_index + i), label_map)
                for i, (img, o) in enumerate(zip(images, outputs))]


# =============================================================================
# Синтетический детектор
# =============================================================================
@register_detector("synthetic")
class SyntheticDetector(BaseDetector):
    """Генерирует предсказания из разметки с заданными ошибками.

    recall        — вероятность найти объект: число или {class_id: p};
    small_recall  — множитель recall для маленьких объектов (< 32² px), имитирует слабость SSD;
    jitter        — шум координат в долях размера бокса;
    fp_per_image  — среднее число ложных срабатываний на изображение.
    """

    def __init__(self, name: str = "synthetic", recall: Union[float, Mapping[int, float]] = 0.8,
                 small_recall: float = 1.0, jitter: float = 0.05, fp_per_image: float = 3.0,
                 num_classes: int = 80, seed: int = 0, conf_thr: float = 0.0,
                 batch_size: int = 64, device: Optional[str] = None):
        super().__init__(name, conf_thr, batch_size, device)
        self.recall = dict(recall) if isinstance(recall, Mapping) else float(recall)
        self.small_recall, self.jitter = small_recall, jitter
        self.fp_per_image, self.num_classes, self.seed = fp_per_image, num_classes, seed

    def _recall(self, c: int) -> float:
        return self.recall.get(int(c), 0.8) if isinstance(self.recall, dict) else self.recall

    def _predict_batch(self, images: Sequence[Any], start_index: int) -> list[Detections]:
        from PIL import Image

        out = []
        for i, img in enumerate(images):
            path, image_id = Path(img), image_id_of(img, start_index + i)
            with Image.open(path) as im:
                W, H = im.size
            gt = read_yolo_labels(label_path_for(path), W, H, image_id)
            rng = np.random.default_rng([self.seed, zlib.crc32(image_id.encode())])
            boxes, scores, labels = [], [], []
            for b, c in zip(gt.boxes, gt.labels):
                w, h = b[2] - b[0], b[3] - b[1]
                p = self._recall(c) * (self.small_recall if w * h < 32 ** 2 else 1.0)
                if rng.random() > p:
                    continue
                boxes.append(b + rng.normal(0, self.jitter, 4) * np.array([w, h, w, h]))
                scores.append(rng.uniform(0.35, 1.0))
                labels.append(c)
            for _ in range(rng.poisson(self.fp_per_image)):
                x, y = rng.uniform(0, W * 0.8), rng.uniform(0, H * 0.8)
                bw, bh = rng.uniform(10, W * 0.3), rng.uniform(10, H * 0.3)
                boxes.append([x, y, min(x + bw, W), min(y + bh, H)])
                scores.append(rng.uniform(0.01, 0.6))
                labels.append(int(rng.integers(self.num_classes)))
            d = Detections(np.array(boxes).reshape(-1, 4), scores, labels, self.name, image_id)
            out.append(d.filter_score(self.conf_thr))
        return out
