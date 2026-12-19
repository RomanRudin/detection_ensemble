"""Базовые структуры и операции, общие для всего проекта.

* Detections — единый формат предсказаний любой модели;
* IoU / NMS над боксами xyxy;
* перевод классов COCO-91 <-> COCO-80;
* Registry — реестр «имя -> класс» (детекторы, методы объединения).

Соглашения Detections:
    boxes  — (N, 4) xyxy, абсолютные пиксели исходного изображения;
    scores — (N,) уверенность в [0, 1];
    labels — (N,) id в ОБЩЕМ пространстве классов (COCO-80, как у ultralytics).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Mapping, Optional, Sequence

import numpy as np


# =============================================================================
# Detections
# =============================================================================
@dataclass
class Detections:
    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    model_name: str = ""
    image_id: Optional[Hashable] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.labels = np.asarray(self.labels, dtype=np.int64).reshape(-1)
        n = len(self.boxes)
        if len(self.scores) != n or len(self.labels) != n:
            raise ValueError(f"Несовпадение длин: boxes={n}, scores={len(self.scores)}, "
                             f"labels={len(self.labels)}")

    def __len__(self) -> int:
        return len(self.boxes)

    @classmethod
    def empty(cls, model_name: str = "", image_id: Optional[Hashable] = None) -> "Detections":
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0), model_name, image_id)

    def select(self, idx: np.ndarray) -> "Detections":
        """Подмножество по индексам или булевой маске."""
        return Detections(self.boxes[idx], self.scores[idx], self.labels[idx],
                          self.model_name, self.image_id, dict(self.meta))

    def filter_score(self, thr: float) -> "Detections":
        return self.select(self.scores >= thr)

    def sorted(self, max_det: Optional[int] = None) -> "Detections":
        order = np.argsort(-self.scores, kind="stable")
        return self.select(order if max_det is None else order[:max_det])


def concat_detections(dets: Sequence[Detections]) -> tuple[Detections, np.ndarray]:
    """Склеивает предсказания нескольких моделей для одного изображения.
    Возвращает объединённые Detections и model_idx (N,) — индекс модели-источника."""
    if not dets:
        raise ValueError("Пустой список предсказаний")
    boxes = np.concatenate([d.boxes for d in dets])
    scores = np.concatenate([d.scores for d in dets])
    labels = np.concatenate([d.labels for d in dets])
    model_idx = np.concatenate([np.full(len(d), i, dtype=np.int64) for i, d in enumerate(dets)])
    return Detections(boxes, scores, labels, "concat", dets[0].image_id), model_idx


# =============================================================================
# Операции над боксами
# =============================================================================
def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Матрица IoU (N, M) между наборами боксов a (N, 4) и b (M, 4)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Жадный NMS. Возвращает индексы оставленных боксов (по убыванию score)."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = pairwise_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def batched_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                iou_thr: float) -> np.ndarray:
    """NMS отдельно по каждому классу."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    offset = (boxes.max() + 1.0) * np.asarray(labels, dtype=np.float32)
    return nms(boxes + offset[:, None], scores, iou_thr)


# =============================================================================
# Пространства классов: torchvision (COCO-91) -> ultralytics (COCO-80)
# =============================================================================
COCO91_IDS = np.array([
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
], dtype=np.int64)
_COCO91_TO_80 = np.full(92, -1, dtype=np.int64)
_COCO91_TO_80[COCO91_IDS] = np.arange(80)


def coco91_to_coco80(labels: np.ndarray) -> np.ndarray:
    """id COCO-91 -> id COCO-80. Фон и неиспользуемые id -> -1."""
    labels = np.asarray(labels, dtype=np.int64)
    out = np.full_like(labels, -1)
    ok = (labels >= 0) & (labels < len(_COCO91_TO_80))
    out[ok] = _COCO91_TO_80[labels[ok]]
    return out


def coco80_to_coco91(labels: np.ndarray) -> np.ndarray:
    return COCO91_IDS[np.asarray(labels, dtype=np.int64)]


# Названия 80 классов в порядке COCO-80 (как в ultralytics).
COCO80_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
# Другие написания тех же классов (VOC-стиль, варианты в конфигах разных библиотек).
_NAME_ALIASES = {
    "motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch", "tvmonitor": "tv",
    "tv monitor": "tv", "television": "tv", "pottedplant": "potted plant", "diningtable": "dining table",
    "mobile phone": "cell phone", "cellphone": "cell phone", "hair dryer": "hair drier",
    "doughnut": "donut", "sportsball": "sports ball",
}
_NAME_TO_80 = {n: i for i, n in enumerate(COCO80_NAMES)}


def name_to_coco80(name: str) -> int:
    """Название класса -> id COCO-80 (-1, если класса нет в COCO-80)."""
    key = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
    key = _NAME_ALIASES.get(key, key)
    return _NAME_TO_80.get(key, -1)


def make_label_map(id2name: Mapping[int, str]) -> tuple[Callable[[np.ndarray], np.ndarray], list[str]]:
    """По словарю {id модели: название} строит функцию перевода id в COCO-80.

    Сопоставление по названиям не зависит от нумерации конкретной библиотеки
    (COCO-91 с пропусками, 0..79, со смещением на фон и т.п.).
    Возвращает функцию и список названий, которые не удалось сопоставить.
    """
    id2name = {int(k): v for k, v in id2name.items()}
    size = max(id2name, default=-1) + 1
    table = np.full(max(size, 1), -1, dtype=np.int64)
    unmapped = []
    for k, v in id2name.items():
        table[k] = name_to_coco80(v)
        if table[k] < 0 and str(v).strip().lower() not in {"n/a", "background", "__background__", ""}:
            unmapped.append(str(v))

    def mapper(labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels, dtype=np.int64)
        out = np.full_like(labels, -1)
        ok = (labels >= 0) & (labels < len(table))
        out[ok] = table[labels[ok]]
        return out

    return mapper, unmapped


# =============================================================================
# Реестр
# =============================================================================
class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, type] = {}

    def register(self, name: str) -> Callable[[type], type]:
        def deco(cls: type) -> type:
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' уже зарегистрирован")
            cls.registry_name = name
            self._items[name] = cls
            return cls
        return deco

    def build(self, key: str, /, **kwargs: Any) -> Any:
        if key not in self._items:
            raise KeyError(f"Неизвестный {self.kind} '{key}'. Доступны: {self.names()}")
        return self._items[key](**kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items
