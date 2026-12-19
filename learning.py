"""Обучаемые методы объединения. Обучаются на calib через fit(), затем применяются как обычные.

    "tuned"      — вариант 0: подбор гиперпараметров необучаемого метода (перебор на calib);
    "calibrated" — вариант A: калибровка скоров каждой модели (изотоническая регрессия / Platt),
                   затем базовый метод (по умолчанию WBF);
    "learned"    — вариант B: мета-модель (градиентный бустинг / логистическая регрессия)
                   над кластерами боксов разных моделей заново оценивает каждый объект.

fit(per_model, ground_truth): per_model[m][i] — предсказания модели m на i-м изображении
обучающей части; имена моделей берутся из Detections.model_name.
"""
from __future__ import annotations

import itertools
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from det_core import Detections, box_area, pairwise_iou
from fusion import BaseFusion, ModelWeights, build_fusion, cluster_detections, register_fusion
from metrics import evaluate_detections, prediction_table


# =============================================================================
# Общие вспомогательные функции
# =============================================================================
def _model_names(per_model: Sequence[Sequence[Detections]]) -> list[str]:
    names = [next((p.model_name for p in preds if p.model_name), "") for preds in per_model]
    if "" in names or len(set(names)) != len(names):
        raise ValueError(f"У моделей должны быть уникальные непустые model_name: {names}")
    return names


def _check_aligned(per_model: Sequence[Sequence[Detections]], ground_truth: Sequence[Detections]) -> None:
    for preds in per_model:
        if len(preds) != len(ground_truth):
            raise ValueError("Число изображений в предсказаниях и разметке не совпадает")
        for p, g in zip(preds, ground_truth):
            if p.image_id != g.image_id:
                raise ValueError(f"Несовпадение image_id: {p.image_id} vs {g.image_id}")


def _order_by_names(detections: Sequence[Detections], names: Sequence[str]) -> list[Detections]:
    by_name = {d.model_name: d for d in detections}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(f"Нет предсказаний моделей {missing}; метод обучен на {list(names)}")
    return [by_name[n] for n in names]


def match_to_gt(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, gt: Detections,
                iou_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Жадное сопоставление боксов с разметкой по убыванию score (как в COCO).

    Возвращает is_tp (бокс сопоставлен с ещё свободным GT того же класса при IoU >= iou_thr)
    и iou — IoU с сопоставленным GT (0 для несопоставленных, в т.ч. дубликатов).
    """
    n = len(boxes)
    is_tp, iou_out = np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float32)
    if n == 0 or len(gt) == 0:
        return is_tp, iou_out
    ious = pairwise_iou(boxes, gt.boxes)
    ious = np.where(np.asarray(labels)[:, None] == gt.labels[None, :], ious, 0.0)
    used = np.zeros(len(gt), dtype=bool)
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        cand = np.where(used, -1.0, ious[i])
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            used[j] = True
            is_tp[i], iou_out[i] = True, cand[j]
    return is_tp, iou_out


def _limit_threads(n: Optional[int]):
    """Ограничивает число потоков OpenMP/BLAS (threadpoolctl ставится вместе со scikit-learn).

    На небольших таблицах бустинг в один поток не медленнее, а при конкуренции за ядра
    (несколько процессов, ноутбуки параллельно) потоки OpenMP мешают друг другу —
    обучение замедлялось в десятки раз."""
    from contextlib import nullcontext

    if n is None:
        return nullcontext()
    # Библиотеки с OpenMP должны быть загружены ДО ограничения, иначе threadpoolctl их не видит
    import sklearn.ensemble  # noqa: F401
    import sklearn.linear_model  # noqa: F401
    from threadpoolctl import threadpool_limits

    return threadpool_limits(limits=n)


def _average_precision(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    y = np.asarray(y).astype(int)
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


# =============================================================================
# Вариант 0: подбор гиперпараметров
# =============================================================================
IOU_GRID = [0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
DEFAULT_SEARCH_SPACES: dict[str, dict[str, list]] = {
    "weighted": {"iou_thr": IOU_GRID, "use_scores": [True, False], "penalize_missing": [True, False],
                 "weights": [None, "global", "per_class"], "power": [0.5, 1.0, 2.0, 4.0],
                 "shrinkage": [3, 10, 30]},
    "mean": {"iou_thr": IOU_GRID, "penalize_missing": [True, False]},
    "nms": {"iou_thr": IOU_GRID, "weights": [None, "global"], "power": [0.5, 1.0, 2.0, 4.0]},
}
DEFAULT_CONFIGS: dict[str, dict] = {   # проверяются всегда — это необучаемые методы проекта
    "weighted": {"iou_thr": 0.55, "use_scores": True, "penalize_missing": True, "weights": None},
    "mean": {"iou_thr": 0.55, "penalize_missing": True},
    "nms": {"iou_thr": 0.5, "weights": None},
}
_WEIGHT_KEYS = ("weights", "power", "shrinkage")


def _canonical(cfg: dict) -> dict:
    """Убирает параметры, которые ни на что не влияют (power без весов и т.п.)."""
    cfg = dict(cfg)
    if not cfg.get("weights"):
        cfg.pop("power", None)
        cfg.pop("shrinkage", None)
    elif cfg["weights"] == "global":
        cfg.pop("shrinkage", None)
    return cfg


@register_fusion("tuned")
class TunedFusion(BaseFusion):
    """Вариант 0: перебор гиперпараметров необучаемого метода по mAP на calib.

    base_method  — 'weighted' | 'mean' | 'nms';
    search_space — {параметр: [значения]}; 'weights' / 'power' / 'shrinkage' управляют весами
                   моделей (ModelWeights по calib), остальное передаётся методу;
    n_trials     — сколько случайных конфигураций проверить (плюс конфигурация по умолчанию);
    metric       — 'map' (50-95) или 'map50'.
    После fit(): best_params_, best_score_, default_score_ (конфигурация по умолчанию), trials_.
    """
    trainable = True

    def __init__(self, base_method: str = "weighted", search_space: Optional[Mapping[str, list]] = None,
                 n_trials: int = 30, metric: str = "map", seed: int = 0, max_det: Optional[int] = 300):
        super().__init__(max_det)
        self.base_method, self.n_trials, self.metric, self.seed = base_method, n_trials, metric, seed
        self.search_space = dict(search_space or DEFAULT_SEARCH_SPACES[base_method])
        self._inner: Optional[BaseFusion] = None
        self.best_params_: Optional[dict] = None
        self.trials_: list[dict] = []

    def configs(self) -> list[dict]:
        keys = list(self.search_space)
        uniq = {}
        for values in itertools.product(*self.search_space.values()):
            cfg = _canonical(dict(zip(keys, values)))
            uniq.setdefault(repr(sorted(cfg.items(), key=lambda kv: kv[0])), cfg)
        pool = list(uniq.values())
        rng = np.random.default_rng(self.seed)
        picked = [pool[i] for i in rng.permutation(len(pool))[:self.n_trials]]
        default = _canonical(DEFAULT_CONFIGS.get(self.base_method, {}))
        if default:   # конфигурация по умолчанию всегда первая — с ней сравнивается перебор
            picked = [default] + [c for c in picked if c != default]
        return picked

    def _build(self, cfg: dict, calib_results: Mapping) -> BaseFusion:
        params = {k: v for k, v in cfg.items() if k not in _WEIGHT_KEYS}
        mode = cfg.get("weights")
        if mode:
            power = cfg.get("power", 1.0)
            if mode == "global":
                params["weights"] = ModelWeights.from_eval_results(calib_results, power=power)
            else:
                params["weights"] = ModelWeights.from_eval_results(
                    calib_results, per_class=True, power=power, shrinkage=cfg.get("shrinkage", 10))
        return build_fusion(self.base_method, max_det=self.max_det, **params)

    def fit(self, per_model, ground_truth) -> "TunedFusion":
        _check_aligned(per_model, ground_truth)
        names = _model_names(per_model)
        calib = {m: evaluate_detections(p, ground_truth) for m, p in zip(names, per_model)}
        self.trials_ = []
        for cfg in self.configs():
            fused = self._build(cfg, calib).fuse_batch(per_model)
            score = getattr(evaluate_detections(fused, ground_truth, area_ranges=None), self.metric)
            self.trials_.append({**cfg, "score": score})
        self.default_score_ = self.trials_[0]["score"]
        best = max(self.trials_, key=lambda t: t["score"])
        self.best_params_ = {k: v for k, v in best.items() if k != "score"}
        self.best_score_ = best["score"]
        self._inner = self._build(self.best_params_, calib)
        return self

    def fuse(self, detections: Sequence[Detections]) -> Detections:
        if self._inner is None:
            raise RuntimeError("Метод не обучен: сначала вызовите fit() на calib")
        return self._finalize(self._inner.fuse(detections))


# =============================================================================
# Вариант A: калибровка скоров
# =============================================================================
class _Const:
    def __init__(self, p: float):
        self.p = float(p)

    def predict(self, s: np.ndarray) -> np.ndarray:
        return np.full(len(s), self.p)


class _Isotonic:
    def __init__(self, s: np.ndarray, y: np.ndarray):
        from sklearn.isotonic import IsotonicRegression

        self.m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, y)

    def predict(self, s: np.ndarray) -> np.ndarray:
        return self.m.predict(s)


class _Platt:
    def __init__(self, s: np.ndarray, y: np.ndarray):
        from sklearn.linear_model import LogisticRegression

        self.m = LogisticRegression(C=100.0, max_iter=1000).fit(self._x(s), (y >= 0.5).astype(int))

    @staticmethod
    def _x(s: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=np.float64), 1e-6, 1 - 1e-6)
        return np.log(s / (1 - s))[:, None]

    def predict(self, s: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(self._x(s))[:, 1]


def _fit_calibrator(method: str, s: np.ndarray, y: np.ndarray):
    if len(s) == 0:
        return _Const(0.0)
    if method == "platt" and len(np.unique((y >= 0.5).astype(int))) < 2:
        return _Const(float(np.mean(y)))
    return _Isotonic(s, y) if method == "isotonic" else _Platt(s, y)


class ScoreCalibrator:
    """Калибратор одной модели: общий + по классам, смешанные с общим.

    p(s, c) = w_c * f_c(s) + (1 - w_c) * f(s),  w_c = n_c / (n_c + class_shrinkage),
    где n_c — число предсказаний класса c в обучающей части.
    """

    def __init__(self, method: str = "isotonic", per_class: bool = True,
                 class_shrinkage: float = 50.0, min_class_samples: int = 20):
        if method not in ("isotonic", "platt"):
            raise ValueError("method: 'isotonic' или 'platt'")
        self.method, self.per_class = method, per_class
        self.class_shrinkage, self.min_class_samples = class_shrinkage, min_class_samples

    def fit(self, scores: np.ndarray, labels: np.ndarray, y: np.ndarray) -> "ScoreCalibrator":
        self.global_ = _fit_calibrator(self.method, scores, y)
        self.classes_: dict[int, tuple[Any, int]] = {}
        if self.per_class:
            for c in np.unique(labels):
                m = labels == c
                if m.sum() >= self.min_class_samples:
                    self.classes_[int(c)] = (_fit_calibrator(self.method, scores[m], y[m]), int(m.sum()))
        return self

    def transform(self, scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float64)
        out = self.global_.predict(scores) if len(scores) else np.zeros(0)
        for c, (cal, n) in self.classes_.items():
            m = labels == c
            if m.any():
                w = n / (n + self.class_shrinkage)
                out[m] = w * cal.predict(scores[m]) + (1 - w) * out[m]
        # Изотоническая функция ступенчатая: крошечная добавка исходного score сохраняет порядок
        # боксов внутри ступеньки (иначе одинаковые скоры портят ранжирование и AP).
        return np.clip(out, 0, 1) * (1 - 1e-4) + 1e-4 * scores


@register_fusion("calibrated")
class CalibratedFusion(BaseFusion):
    """Вариант A: калибровка скоров каждой модели по calib, затем базовый метод объединения.

    Калибратор переводит score в вероятность того, что бокс верный (target='tp50':
    IoU >= 0.5 с GT) или в ожидаемый IoU с GT (target='iou', только для isotonic).
    После калибровки скоры разных моделей сравнимы, и NMS / WBF работают корректнее.

    base_method / base_params — метод после калибровки (по умолчанию WBF);
    weights_mode — None | 'global' | 'per_class': веса моделей по calib для базового метода.
    """
    trainable = True

    def __init__(self, base_method: str = "weighted", base_params: Optional[Mapping] = None,
                 weights_mode: Optional[str] = None, method: str = "isotonic", per_class: bool = True,
                 class_shrinkage: float = 50.0, min_class_samples: int = 20, target: str = "tp50",
                 match_iou: float = 0.5, min_score: float = 0.001, max_det: Optional[int] = 300):
        super().__init__(max_det)
        if target not in ("tp50", "iou") or (target == "iou" and method == "platt"):
            raise ValueError("target: 'tp50' или 'iou' (для 'iou' нужен method='isotonic')")
        self.base_method = base_method
        self.base_params = dict(base_params or {"iou_thr": 0.55, "use_scores": True,
                                                 "penalize_missing": True})
        self.weights_mode, self.method, self.per_class = weights_mode, method, per_class
        self.class_shrinkage, self.min_class_samples = class_shrinkage, min_class_samples
        self.target, self.match_iou, self.min_score = target, match_iou, min_score
        self.calibrators_: dict[str, ScoreCalibrator] = {}
        self._inner: Optional[BaseFusion] = None

    def fit(self, per_model, ground_truth) -> "CalibratedFusion":
        _check_aligned(per_model, ground_truth)
        self.names_ = _model_names(per_model)
        for name, preds in zip(self.names_, per_model):
            s, lab, y = [], [], []
            for p, g in zip(preds, ground_truth):
                p = p.filter_score(self.min_score)
                tp, iou = match_to_gt(p.boxes, p.scores, p.labels, g, self.match_iou)
                s.append(p.scores), lab.append(p.labels)
                y.append(tp.astype(float) if self.target == "tp50" else iou)
            self.calibrators_[name] = ScoreCalibrator(
                self.method, self.per_class, self.class_shrinkage, self.min_class_samples
            ).fit(np.concatenate(s), np.concatenate(lab), np.concatenate(y))
        params = dict(self.base_params)
        if self.weights_mode:
            calib = {m: evaluate_detections(p, ground_truth) for m, p in zip(self.names_, per_model)}
            params["weights"] = ModelWeights.from_eval_results(
                calib, per_class=self.weights_mode == "per_class")
        self._inner = build_fusion(self.base_method, max_det=self.max_det, **params)
        return self

    def calibrate(self, det: Detections) -> Detections:
        cal = self.calibrators_.get(det.model_name)
        if cal is None:
            raise ValueError(f"Модель '{det.model_name}' не участвовала в обучении")
        out = det.select(np.arange(len(det)))
        out.scores = cal.transform(det.scores, det.labels).astype(np.float32)
        return out

    def calibrate_predictions(self, predictions: Mapping[str, Sequence[Detections]]) -> dict:
        """{модель: [Detections]} -> то же с откалиброванными скорами (для графиков)."""
        return {m: [self.calibrate(d) for d in preds] for m, preds in predictions.items()}

    def fuse(self, detections: Sequence[Detections]) -> Detections:
        if self._inner is None:
            raise RuntimeError("Метод не обучен: сначала вызовите fit() на calib")
        return self._finalize(self._inner.fuse([self.calibrate(d) for d in detections]))


def reliability_curves(predictions: Mapping[str, Sequence[Detections]], ground_truth: Sequence[Detections],
                       n_bins: int = 10, min_count: int = 10, min_score: float = 0.05):
    """Доля верных предсказаний по корзинам score и ECE (ожидаемая ошибка калибровки) для каждой модели."""
    import pandas as pd

    pt = prediction_table(predictions, ground_truth, score_thr=min_score)
    bins = np.linspace(min_score, 1.0, n_bins + 1)
    curves, ece = {}, {}
    for m in predictions:
        d = pt[pt.model == m]
        if d.empty:
            continue
        g = d.groupby(pd.cut(d.score, bins, include_lowest=True), observed=True).agg(
            score=("score", "mean"), acc=("is_tp", "mean"), n=("is_tp", "size"))
        ece[m] = float((g["n"] * (g["acc"] - g["score"]).abs()).sum() / g["n"].sum())
        g = g[g["n"] >= min_count]
        curves[m] = pd.DataFrame({"score": g["score"].values, "доля верных": g["acc"].values})
    return curves, ece


# =============================================================================
# Вариант B: мета-модель над кластерами (стекинг)
# =============================================================================
FEATURE_GROUPS = ("scores", "agreement", "geometry", "class", "context")
FEATURE_GROUP_NAMES = {
    "scores": "скоры моделей", "agreement": "согласие моделей", "geometry": "размер и форма",
    "class": "надёжность моделей на классе", "context": "контекст изображения",
}


def _class_stats(per_model, ground_truth, idx, names, shrinkage: float = 10.0) -> dict:
    """AP50 каждой модели по классам на подмножестве изображений (стянутый к общей AP50)
    и частота классов — признаки «насколько модель надёжна на этом классе»."""
    gts = [ground_truth[i] for i in idx]
    labels = np.concatenate([g.labels for g in gts]) if gts else np.zeros(0)
    u, cnt = np.unique(labels, return_counts=True)
    support = {int(k): int(v) for k, v in zip(u, cnt)}
    ap, overall = {}, {}
    for name, preds in zip(names, per_model):
        r = evaluate_detections([preds[i] for i in idx], gts, iou_thrs=[0.5], area_ranges=None)
        overall[name] = r.map
        ap[name] = {c: (support.get(c, 0) * a + shrinkage * r.map) / (support.get(c, 0) + shrinkage)
                    for c, a in r.ap_per_class.items()}
    return {"ap": ap, "map": overall, "support": support}


@register_fusion("learned")
class LearnedFusion(BaseFusion):
    """Вариант B: стекинг. Боксы моделей группируются в кластеры (как в WBF); для каждого кластера
    строятся признаки, и мета-модель предсказывает, верный ли это объект. Предсказание становится
    новым score, бокс — взвешенное по score среднее (как в WBF).

    iou_thr     — порог IoU при кластеризации;
    model       — 'gbm' (HistGradientBoosting) | 'logreg' (логистическая регрессия);
    target      — 'tp50' (верен ли объект при IoU >= 0.5) | 'iou' (ожидаемый IoU, только gbm);
    features    — группы признаков из FEATURE_GROUPS (для абляций);
    n_folds     — фолды по изображениям: признаки класса считаются out-of-fold (без утечки),
                  по ним же оценивается качество мета-модели (cv_report_) и важность признаков;
    min_train_score — кластеры со средним score ниже порога не участвуют в обучении,
                  а при применении остаются в конце списка.
    n_threads   — потоков для бустинга (1 — надёжно и быстро на таких объёмах; None — без ограничения).
    После fit(): cv_report_, importance_ (падение AP при перемешивании группы признаков),
    feature_names_.
    """
    trainable = True

    def __init__(self, iou_thr: float = 0.55, model: str = "gbm", target: str = "tp50",
                 features: Sequence[str] = FEATURE_GROUPS, n_folds: int = 4,
                 min_train_score: float = 0.01, model_params: Optional[Mapping] = None,
                 seed: int = 0, n_threads: Optional[int] = 1, max_det: Optional[int] = 300):
        super().__init__(max_det)
        self.n_threads = n_threads
        bad = set(features) - set(FEATURE_GROUPS)
        if bad or not features:
            raise ValueError(f"Неизвестные группы признаков {bad}; доступны {FEATURE_GROUPS}")
        if model not in ("gbm", "logreg") or target not in ("tp50", "iou"):
            raise ValueError("model: 'gbm' | 'logreg'; target: 'tp50' | 'iou'")
        if model == "logreg" and target == "iou":
            raise ValueError("target='iou' поддерживается только для model='gbm'")
        self.iou_thr, self.model, self.target = iou_thr, model, target
        self.features = tuple(g for g in FEATURE_GROUPS if g in features)
        self.n_folds, self.min_train_score, self.seed = n_folds, min_train_score, seed
        self.model_params = dict(model_params or {})
        self._estimator = None

    # --- признаки -------------------------------------------------------------
    def _feature_names(self, names: Sequence[str]) -> list[tuple[str, str]]:
        spec = {
            "scores": [f"score_{m}" for m in names] + [f"present_{m}" for m in names] + ["base_score"],
            "agreement": ["frac_models", "mean_pair_iou", "coord_spread", "boxes_per_model"]
                         + [f"iou_to_fused_{m}" for m in names],
            "geometry": ["log_area", "log_aspect"],
            "class": [f"class_ap50_{m}" for m in names] + ["class_log_support"],
            "context": ["score_rank", "log_n_clusters", "max_iou_same_class_higher"],
        }
        return [(g, f) for g in self.features for f in spec[g]]

    def _image_features(self, dets: Sequence[Detections], names: Sequence[str], stats: dict):
        """Кластеры одного изображения -> (X, boxes, base_scores, labels)."""
        M = len(names)
        clusters = cluster_detections(dets, self.iou_thr)
        n = len(clusters)
        boxes = np.zeros((n, 4), np.float32)
        labels = np.zeros(n, np.int64)
        s = np.zeros((n, M))
        best = np.zeros((n, M, 4))
        n_boxes = np.zeros(n)
        for k, c in enumerate(clusters):
            w = np.maximum(c.scores, 1e-6)
            boxes[k] = (c.boxes * w[:, None]).sum(0) / w.sum()
            labels[k] = c.labels[0]
            n_boxes[k] = len(c)
            for m in range(M):
                mm = c.model_idx == m
                if mm.any():
                    j = np.flatnonzero(mm)[np.argmax(c.scores[mm])]
                    s[k, m], best[k, m] = c.scores[j], c.boxes[j]
        present = s > 0
        base = s.mean(1)   # среднее по ВСЕМ моделям: одиночные срабатывания штрафуются, как в WBF
        cols: dict[str, np.ndarray] = {}
        for m, name in enumerate(names):
            cols[f"score_{name}"], cols[f"present_{name}"] = s[:, m], present[:, m].astype(float)
            cols[f"iou_to_fused_{name}"] = np.array([
                pairwise_iou(best[k, m:m + 1], boxes[k:k + 1])[0, 0] if present[k, m] else 0.0
                for k in range(n)])
            ap = stats["ap"][name]
            cols[f"class_ap50_{name}"] = np.array([ap.get(int(c), stats["map"][name]) for c in labels])
        cols["base_score"] = base
        cols["frac_models"] = present.mean(1)
        pair_iou, spread = np.ones(n), np.zeros(n)
        for k in range(n):
            pm = np.flatnonzero(present[k])
            if len(pm) > 1:
                ious = pairwise_iou(best[k, pm], best[k, pm])
                pair_iou[k] = ious[np.triu_indices(len(pm), 1)].mean()
                size = np.sqrt(max(box_area(boxes[k:k + 1])[0], 1.0))
                spread[k] = best[k, pm].std(0).mean() / size
        cols["mean_pair_iou"], cols["coord_spread"] = pair_iou, spread
        cols["boxes_per_model"] = n_boxes / np.maximum(present.sum(1), 1)
        wh = np.maximum(boxes[:, 2:] - boxes[:, :2], 1.0)
        cols["log_area"] = np.log(wh[:, 0] * wh[:, 1])
        cols["log_aspect"] = np.log(wh[:, 0] / wh[:, 1])
        cols["class_log_support"] = np.array([np.log1p(stats["support"].get(int(c), 0)) for c in labels])
        order = np.argsort(-base, kind="stable")
        rank = np.empty(n)
        rank[order] = np.arange(n)
        cols["score_rank"] = rank / max(n, 1)
        cols["log_n_clusters"] = np.full(n, np.log1p(n))
        ious_all = pairwise_iou(boxes, boxes)
        higher = (base[None, :] > base[:, None]) & (labels[None, :] == labels[:, None])
        cols["max_iou_same_class_higher"] = np.where(higher, ious_all, 0.0).max(1) if n else np.zeros(0)
        X = np.stack([cols[f] for _, f in self.feature_spec_], axis=1) if n else \
            np.zeros((0, len(self.feature_spec_)))
        return X, boxes, base, labels

    # --- модель ---------------------------------------------------------------
    def _new_estimator(self):
        if self.model == "logreg":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            params = {"C": 1.0, "max_iter": 2000, **self.model_params}
            return make_pipeline(StandardScaler(), LogisticRegression(**params))
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        params = {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 30,
                  "l2_regularization": 1.0, "early_stopping": False, "random_state": self.seed,
                  **self.model_params}
        return (HistGradientBoostingClassifier if self.target == "tp50"
                else HistGradientBoostingRegressor)(**params)

    def _fit_estimator(self, X: np.ndarray, y: np.ndarray):
        if self.target == "tp50" and len(np.unique(y)) < 2:
            return _Const(float(np.mean(y)) if len(y) else 0.0)
        return self._new_estimator().fit(X, y)

    @staticmethod
    def _predict(est, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        if isinstance(est, _Const):
            return est.predict(X)
        if hasattr(est, "predict_proba"):
            return est.predict_proba(X)[:, 1]
        return np.clip(est.predict(X), 0, 1)

    # --- обучение ---------------------------------------------------------------
    def fit(self, per_model, ground_truth) -> "LearnedFusion":
        with _limit_threads(self.n_threads):
            return self._fit(per_model, ground_truth)

    def fuse_batch(self, per_model: Sequence[Sequence[Detections]]) -> list[Detections]:
        with _limit_threads(self.n_threads):   # один раз на весь набор изображений
            return super().fuse_batch(per_model)

    def _fit(self, per_model, ground_truth) -> "LearnedFusion":
        _check_aligned(per_model, ground_truth)
        self.names_ = _model_names(per_model)
        self.feature_spec_ = self._feature_names(self.names_)
        self.feature_names_ = [f for _, f in self.feature_spec_]
        n_img = len(ground_truth)
        if n_img < self.n_folds:
            raise ValueError(f"Слишком мало изображений для обучения: {n_img}")
        fold = np.random.default_rng(self.seed).permutation(n_img) % self.n_folds
        fold_stats = [_class_stats(per_model, ground_truth, np.flatnonzero(fold != k), self.names_)
                      for k in range(self.n_folds)]

        X_all, y_all, ytp_all, base_all, f_all = [], [], [], [], []
        for i in range(n_img):
            dets = [preds[i] for preds in per_model]
            X, boxes, base, labels = self._image_features(dets, self.names_, fold_stats[fold[i]])
            tp, iou = match_to_gt(boxes, base, labels, ground_truth[i], 0.5)
            keep = base >= self.min_train_score
            X_all.append(X[keep]), base_all.append(base[keep]), f_all.append(np.full(keep.sum(), fold[i]))
            ytp_all.append(tp[keep].astype(float))
            y_all.append(tp[keep].astype(float) if self.target == "tp50" else iou[keep])
        X = np.concatenate(X_all)
        y, y_tp = np.concatenate(y_all), np.concatenate(ytp_all)
        base, folds = np.concatenate(base_all), np.concatenate(f_all)

        # Out-of-fold предсказания: честная оценка того, насколько мета-модель лучше base_score
        oof = np.zeros(len(y))
        models = []
        for k in range(self.n_folds):
            est = self._fit_estimator(X[folds != k], y[folds != k])
            models.append(est)
            oof[folds == k] = self._predict(est, X[folds == k])
        self.cv_report_ = {
            "кластеров": int(len(y)), "верных": int(y_tp.sum()),
            "AP base_score (oof)": _average_precision(y_tp, base),
            "AP мета-модели (oof)": _average_precision(y_tp, oof),
        }
        # Важность групп признаков: падение out-of-fold AP при перемешивании группы
        rng = np.random.default_rng(self.seed + 1)
        ref = self.cv_report_["AP мета-модели (oof)"]
        self.importance_ = {}
        for g in self.features:
            cols = [j for j, (gg, _) in enumerate(self.feature_spec_) if gg == g]
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, cols] = X[perm][:, cols]
            oof_p = np.zeros(len(y))
            for k, est in enumerate(models):
                oof_p[folds == k] = self._predict(est, Xp[folds == k])
            self.importance_[FEATURE_GROUP_NAMES[g]] = ref - _average_precision(y_tp, oof_p)

        self.stats_ = _class_stats(per_model, ground_truth, np.arange(n_img), self.names_)
        self._estimator = self._fit_estimator(X, y)
        return self

    def fuse(self, detections: Sequence[Detections]) -> Detections:
        if self._estimator is None:
            raise RuntimeError("Метод не обучен: сначала вызовите fit() на calib")
        dets = _order_by_names(detections, self.names_)
        image_id = dets[0].image_id
        X, boxes, base, labels = self._image_features(dets, self.names_, self.stats_)
        if len(X) == 0:
            return self._finalize(Detections.empty(image_id=image_id))
        score = self._predict(self._estimator, X)
        low = base < self.min_train_score   # не участвовали в обучении: оставляем в хвосте списка
        score = np.where(low, base * 1e-3, score)
        out = Detections(boxes, score, labels, image_id=image_id)
        out.meta["base_score"] = base
        return self._finalize(out)


def feature_ablation(params: Mapping, train: tuple, test: tuple,
                     variants: Optional[Mapping[str, Mapping]] = None) -> "pd.DataFrame":
    """Обучает варианты LearnedFusion на train=(per_model, gt) и оценивает на test=(per_model, gt).
    variants: {подпись: изменения параметров}; по умолчанию — исключение групп признаков по одной."""
    import pandas as pd

    if variants is None:
        all_groups = list(params.get("features", FEATURE_GROUPS))
        variants = {"все признаки": {}}
        for g in all_groups:
            variants[f"без: {FEATURE_GROUP_NAMES[g]}"] = {"features": [x for x in all_groups if x != g]}
        variants["только скоры"] = {"features": ["scores"]}
        variants["логистическая регрессия"] = {"model": "logreg", "target": "tp50"}
    rows = {}
    for label, change in variants.items():
        p = {**dict(params), **dict(change)}
        f = build_fusion("learned", **p).fit(*train)
        r = evaluate_detections(f.fuse_batch(test[0]), test[1])
        rows[label] = {**r.row(), "AP мета-модели (oof)": f.cv_report_["AP мета-модели (oof)"]}
    return pd.DataFrame(rows).T
