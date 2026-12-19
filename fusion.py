"""Методы объединения предсказаний нескольких детекторов.

Зарегистрированные методы (build_fusion(name, **params)):
    "nms"      — склейка пулов всех моделей + повторный NMS (базовая линия);
    "mean"     — простое среднее координат боксов одного объекта;
    "weighted" — среднее с весами моделей с валидации (общими или по классам);
                 с use_scores=True и без весов — классический WBF.
ModelWeights — веса моделей из метрик на калибровочной выборке.
cluster_detections — группировка боксов разных моделей по объекту
                     (основа и для будущей обучаемой мета-модели).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from det_core import Detections, Registry, batched_nms, concat_detections, nms, pairwise_iou

# =============================================================================
# Веса моделей
# =============================================================================
# Веса моделей для ансамбля: общие и/или по классам, из метрик на валидации.
#
# Веса относительные: внутри каждого класса они нормируются так, чтобы у лучшей
# модели вес был 1. Для усреднения боксов важны только отношения весов, а для
# NMS-объединения (где score умножается на вес) это гарантирует score <= 1.

_EPS = 1e-6


class ModelWeights:
    def __init__(
        self,
        global_weights: Mapping[str, float],
        per_class: Optional[Mapping[str, Mapping[int, float]]] = None,
        default: float = 1.0,
    ):
        self.global_weights = {k: float(v) for k, v in global_weights.items()}
        self.per_class = {m: {int(c): float(w) for c, w in d.items()}
                          for m, d in (per_class or {}).items()}
        self.default = float(default)

    def get(self, model_name: str, label: Optional[int] = None) -> float:
        if label is not None:
            w = self.per_class.get(model_name, {}).get(int(label))
            if w is not None:
                return w
        return self.global_weights.get(model_name, self.default)

    def get_many(self, model_names: list[str], model_idx: np.ndarray,
                 labels: np.ndarray) -> np.ndarray:
        """Вес для каждого бокса по индексу его модели и его классу."""
        return np.array([self.get(model_names[m], int(c)) for m, c in zip(model_idx, labels)],
                        dtype=np.float32)

    def __repr__(self) -> str:
        n_cls = {m: len(d) for m, d in self.per_class.items()}
        return f"ModelWeights(global={self.global_weights}, per_class_sizes={n_cls})"

    # --- конструкторы -------------------------------------------------------
    @classmethod
    def uniform(cls, model_names: list[str]) -> "ModelWeights":
        return cls({m: 1.0 for m in model_names})

    @classmethod
    def from_metric(cls, metric: Mapping[str, float], power: float = 1.0) -> "ModelWeights":
        """Общие веса из одной метрики (например, mAP50-95 на валидации).

        power > 1 усиливает разницу между моделями, power < 1 сглаживает,
        power = 0 даёт равные веса.
        """
        w = {m: max(float(v), _EPS) ** power for m, v in metric.items()}
        top = max(w.values())
        return cls({m: v / top for m, v in w.items()})

    @classmethod
    def from_per_class_ap(
        cls,
        per_class_ap: Mapping[str, Mapping[int, float]],
        global_metric: Optional[Mapping[str, float]] = None,
        support: Optional[Mapping[int, int]] = None,
        shrinkage: float = 10.0,
        power: float = 1.0,
    ) -> "ModelWeights":
        """Веса по классам из AP каждой модели на каждом классе.

        per_class_ap[model][class] — AP модели на классе (NaN, если класса нет в валидации).
        global_metric[model]      — общая метрика (по умолчанию среднее per-class AP).
        support[class]            — число GT-объектов класса в валидации.

        На малой валидации per-class AP очень шумный, поэтому он «стягивается»
        к общей метрике модели:
            ap_c' = (n_c * ap_c + k * ap_global) / (n_c + k),  k = shrinkage.
        Без support все классы стягиваются одинаково (n_c = 1).
        """
        models = list(per_class_ap)
        if global_metric is None:
            global_metric = {
                m: float(np.nanmean(list(per_class_ap[m].values()))) for m in models
            }
        classes = sorted({c for m in models for c in per_class_ap[m]})

        shrunk: dict[str, dict[int, float]] = {m: {} for m in models}
        for c in classes:
            n_c = float((support or {}).get(c, 1))
            for m in models:
                ap = per_class_ap[m].get(c, np.nan)
                g = global_metric[m]
                val = g if np.isnan(ap) else (n_c * ap + shrinkage * g) / (n_c + shrinkage)
                shrunk[m][c] = max(val, _EPS) ** power

        per_class: dict[str, dict[int, float]] = {m: {} for m in models}
        for c in classes:
            top = max(shrunk[m][c] for m in models)
            for m in models:
                per_class[m][c] = shrunk[m][c] / top

        glob = cls.from_metric(global_metric, power).global_weights
        return cls(glob, per_class)

    @classmethod
    def from_eval_results(cls, results: Mapping[str, object], per_class: bool = False,
                          metric: str = "map", shrinkage: float = 10.0,
                          power: float = 1.0) -> "ModelWeights":
        """Веса из результатов evaluate_detections на калибровочной выборке.

        results[model_name] — EvalResult; metric — 'map' (50-95) или 'map50'.
        """
        glob = {m: float(getattr(r, metric)) for m, r in results.items()}
        if not per_class:
            return cls.from_metric(glob, power)
        attr = "ap50_per_class" if metric == "map50" else "ap_per_class"
        first = next(iter(results.values()))
        return cls.from_per_class_ap(
            {m: getattr(r, attr) for m, r in results.items()},
            global_metric=glob, support=first.support, shrinkage=shrinkage, power=power,
        )


# =============================================================================
# Кластеризация боксов разных моделей
# =============================================================================
# Группировка боксов разных моделей, которые описывают один и тот же объект.
#
# Выделено в отдельный шаг, потому что кластеры нужны не только усредняющим
# методам: позже из них удобно строить признаки для обучаемой мета-модели
# (скоры каждой модели, IoU между ними, «какая модель промахнулась» и т.д.).

@dataclass
class Cluster:
    boxes: np.ndarray      # (K, 4)
    scores: np.ndarray     # (K,)
    labels: np.ndarray     # (K,)
    model_idx: np.ndarray  # (K,) индекс модели-источника для каждого бокса

    def __len__(self) -> int:
        return len(self.boxes)

    @property
    def anchor_box(self) -> np.ndarray:
        """Бокс с максимальным score (по нему ведётся сопоставление)."""
        return self.boxes[0]

    def models_present(self) -> np.ndarray:
        return np.unique(self.model_idx)


def cluster_detections(
    detections: Sequence[Detections],
    iou_thr: float = 0.55,
    class_agnostic: bool = False,
    skip_score_thr: float = 0.0,
) -> list[Cluster]:
    """Жадная кластеризация боксов всех моделей одного изображения.

    Боксы перебираются по убыванию score. Каждый бокс присоединяется к кластеру,
    у якоря которого (бокса с наибольшим score) IoU >= iou_thr и максимален,
    иначе открывает новый кластер.

    class_agnostic=False — боксы разных классов не объединяются;
    class_agnostic=True  — объединяются (итоговый класс решается голосованием),
                           это помогает, когда модели путают похожие классы.
    """
    merged, model_idx = concat_detections(detections)
    keep = merged.scores >= skip_score_thr
    boxes, scores = merged.boxes[keep], merged.scores[keep]
    labels, model_idx = merged.labels[keep], model_idx[keep]

    groups = [np.arange(len(boxes))] if class_agnostic else \
        [np.flatnonzero(labels == c) for c in np.unique(labels)]

    clusters: list[Cluster] = []
    for idx in groups:
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        members: list[list[int]] = []
        anchors = np.zeros((0, 4), dtype=np.float32)
        for i in idx:
            if len(anchors):
                ious = pairwise_iou(boxes[i:i + 1], anchors)[0]
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    members[j].append(i)
                    continue
            members.append([i])
            anchors = np.vstack([anchors, boxes[i:i + 1]])
        for mem in members:
            mem = np.asarray(mem)
            clusters.append(Cluster(boxes[mem], scores[mem], labels[mem], model_idx[mem]))
    return clusters


# =============================================================================
# Базовый класс и реестр методов
# =============================================================================
# Базовый класс метода объединения и реестр методов.
#
# Новый метод = наследник BaseFusion с @register_fusion("имя").
# После этого его можно создавать из конфига: build_fusion("имя", **params).

FUSION_REGISTRY = Registry("метод объединения")


def register_fusion(name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        cls.name = name
        return FUSION_REGISTRY.register(name)(cls)
    return deco


def _load_trainable() -> None:
    """Обучаемые методы ('tuned', 'calibrated', 'learned') живут в learning.py и
    регистрируются при его импорте; импорт отложенный, чтобы не было циклических зависимостей."""
    import learning  # noqa: F401


def build_fusion(name: str, **kwargs) -> "BaseFusion":
    if name not in FUSION_REGISTRY:
        _load_trainable()
    return FUSION_REGISTRY.build(name, **kwargs)


def available_fusions() -> list[str]:
    _load_trainable()
    return FUSION_REGISTRY.names()


class BaseFusion(ABC):
    name: str = "base"
    trainable: bool = False   # True — метод нужно обучить через fit() перед fuse()

    def __init__(self, max_det: Optional[int] = 300):
        self.max_det = max_det

    # --- основной интерфейс -------------------------------------------------
    @abstractmethod
    def fuse(self, detections: Sequence[Detections]) -> Detections:
        """Объединяет предсказания нескольких моделей для ОДНОГО изображения."""

    def __call__(self, detections: Sequence[Detections]) -> Detections:
        return self.fuse(detections)

    def fuse_batch(self, per_model: Sequence[Sequence[Detections]]) -> list[Detections]:
        """per_model[m][i] — предсказание модели m на изображении i."""
        n_images = {len(p) for p in per_model}
        if len(n_images) != 1:
            raise ValueError(f"Модели вернули разное число изображений: {n_images}")
        out = []
        for i, image_dets in enumerate(zip(*per_model)):
            ids = {d.image_id for d in image_dets}
            if len(ids) > 1:
                raise ValueError(f"Изображение {i}: несовпадение image_id {ids}")
            out.append(self.fuse(image_dets))
        return out

    # --- задел под обучаемые методы -----------------------------------------
    def fit(self, per_model: Sequence[Sequence[Detections]],
            ground_truth: Sequence[Detections]) -> "BaseFusion":
        """Обучение на отложенной выборке. Необучаемые методы ничего не делают."""
        return self

    # --- вспомогательное ----------------------------------------------------
    def _finalize(self, dets: Detections) -> Detections:
        dets.model_name = f"ensemble:{self.name}"
        return dets.sorted(self.max_det)

    @staticmethod
    def _check_unique_names(detections: Sequence[Detections]) -> list[str]:
        names = [d.model_name for d in detections]
        if len(set(names)) != len(names):
            raise ValueError(f"У моделей должны быть уникальные model_name, получено {names}")
        return names


# =============================================================================
# Склейка + NMS
# =============================================================================
# Базовая линия: объединить пулы боксов всех моделей и сделать повторный NMS.

@register_fusion("nms")
class ConcatNMSFusion(BaseFusion):
    """Склейка предсказаний всех моделей + NMS.

    Если заданы weights, score каждого бокса сначала умножается на вес его
    модели (общий или для класса) — так NMS при равных скорах будет оставлять
    бокс более надёжной модели.
    """

    def __init__(
        self,
        iou_thr: float = 0.5,
        skip_score_thr: float = 0.0,
        weights: Optional[ModelWeights] = None,
        class_agnostic: bool = False,
        max_det: Optional[int] = 300,
    ):
        super().__init__(max_det)
        self.iou_thr = iou_thr
        self.skip_score_thr = skip_score_thr
        self.weights = weights
        self.class_agnostic = class_agnostic

    def fuse(self, detections: Sequence[Detections]) -> Detections:
        names = self._check_unique_names(detections)
        merged, model_idx = concat_detections(detections)
        scores = merged.scores.copy()
        if self.weights is not None:
            scores *= self.weights.get_many(names, model_idx, merged.labels)

        keep = scores >= self.skip_score_thr
        boxes, labels, scores = merged.boxes[keep], merged.labels[keep], scores[keep]

        if self.class_agnostic:
            idx = nms(boxes, scores, self.iou_thr)
        else:
            idx = batched_nms(boxes, scores, labels, self.iou_thr)
        out = Detections(boxes[idx], scores[idx], labels[idx], image_id=merged.image_id)
        out.meta["source_model"] = model_idx[keep][idx]
        return self._finalize(out)


# =============================================================================
# Усреднение боксов в кластерах (mean / weighted / WBF)
# =============================================================================
# Объединение через усреднение боксов внутри кластеров.
#
# Общая схема (ClusterFusion):
#     1. cluster_detections — группируем боксы разных моделей по объекту;
#     2. для каждого кластера считаем:
#        * итоговый бокс — взвешенное среднее координат;
#        * итоговый класс — голосование (важно только при class_agnostic=True);
#        * итоговый score — взвешенное среднее по моделям.
#
# Наследники отличаются только тем, как взвешиваются боксы:
#     MeanBoxFusion      — простое арифметическое среднее координат;
#     WeightedBoxFusion  — веса = вес модели с валидации (общий или по классу),
#                          при use_scores=True ещё и умноженный на score бокса
#                          (при равных весах моделей это классический WBF).
#
# Score кластера:
#     по каждой модели берётся её лучший score в кластере s_m, затем
#         score = sum_m w_m * s_m / sum_m w_m.
#     При penalize_missing=True знаменатель идёт по ВСЕМ моделям ансамбля:
#     объект, найденный только одной моделью, получает пониженный score.
#     Это главный источник выигрыша по mAP, т.к. отсеиваются одиночные ложные
#     срабатывания. При False знаменатель только по моделям, нашедшим объект.

class ClusterFusion(BaseFusion):
    def __init__(
        self,
        iou_thr: float = 0.55,
        skip_score_thr: float = 0.0,
        class_agnostic: bool = False,
        penalize_missing: bool = True,
        max_det: Optional[int] = 300,
    ):
        super().__init__(max_det)
        self.iou_thr = iou_thr
        self.skip_score_thr = skip_score_thr
        self.class_agnostic = class_agnostic
        self.penalize_missing = penalize_missing

    # --- точки расширения для наследников -----------------------------------
    def _model_weight(self, model_name: str, label: int) -> float:
        return 1.0

    def _box_weights(self, cluster: Cluster, model_w: np.ndarray) -> np.ndarray:
        """Веса боксов кластера при усреднении координат. model_w — вес модели каждого бокса."""
        raise NotImplementedError

    # --- общая логика -------------------------------------------------------
    def fuse(self, detections: Sequence[Detections]) -> Detections:
        names = self._check_unique_names(detections)
        clusters = cluster_detections(
            detections, self.iou_thr, self.class_agnostic, self.skip_score_thr
        )
        image_id = detections[0].image_id
        if not clusters:
            return self._finalize(Detections.empty(image_id=image_id))

        boxes, scores, labels, n_models = [], [], [], []
        for c in clusters:
            model_w = np.array([self._model_weight(names[m], int(l))
                                for m, l in zip(c.model_idx, c.labels)], dtype=np.float32)
            label = self._vote_label(c, model_w)
            boxes.append(self._reduce_boxes(c, model_w))
            scores.append(self._reduce_score(c, names, label))
            labels.append(label)
            n_models.append(len(c.models_present()))

        out = Detections(np.stack(boxes), np.array(scores), np.array(labels), image_id=image_id)
        out.meta["n_models"] = np.array(n_models)  # сколько моделей нашли объект
        return self._finalize(out)

    def _reduce_boxes(self, c: Cluster, model_w: np.ndarray) -> np.ndarray:
        w = self._box_weights(c, model_w)
        if w.sum() <= 0:
            w = np.ones_like(w)
        return (c.boxes * w[:, None]).sum(0) / w.sum()

    @staticmethod
    def _vote_label(c: Cluster, model_w: np.ndarray) -> int:
        labs = np.unique(c.labels)
        if len(labs) == 1:
            return int(labs[0])
        votes = [(model_w * c.scores)[c.labels == l].sum() for l in labs]
        return int(labs[int(np.argmax(votes))])

    def _reduce_score(self, c: Cluster, names: list[str], label: int) -> float:
        all_models = range(len(names)) if self.penalize_missing else c.models_present()
        num = den = 0.0
        for m in all_models:
            w = self._model_weight(names[m], label)
            mask = c.model_idx == m
            if mask.any():
                num += w * float(c.scores[mask].max())
            den += w
        return num / den if den > 0 else 0.0


@register_fusion("mean")
class MeanBoxFusion(ClusterFusion):
    """Простое среднее координат боксов в кластере; все модели равноправны."""

    def _box_weights(self, cluster: Cluster, model_w: np.ndarray) -> np.ndarray:
        return np.ones(len(cluster), dtype=np.float32)


@register_fusion("weighted")
class WeightedBoxFusion(ClusterFusion):
    """Среднее координат с весами моделей, полученными на валидации.

    weights=None -> все модели с весом 1 (при use_scores=True это обычный WBF).
    """

    def __init__(self, weights: Optional[ModelWeights] = None, use_scores: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.weights = weights
        self.use_scores = use_scores

    def _model_weight(self, model_name: str, label: int) -> float:
        return 1.0 if self.weights is None else self.weights.get(model_name, label)

    def _box_weights(self, cluster: Cluster, model_w: np.ndarray) -> np.ndarray:
        return model_w * cluster.scores if self.use_scores else model_w
