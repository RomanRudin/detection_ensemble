"""Метрики: mAP в стиле COCO на numpy + вспомогательные функции для ноутбуков
(таблицы, подбор весов, прогон методов объединения, анализ ошибок).

mAP в стиле COCO (pycocotools):

Повторяет логику COCOeval для боксов:
  * IoU-пороги 0.50:0.05:0.95, 101-точечная интерполяция precision;
  * не более max_det детекций на (изображение, класс);
  * классы без GT в выборке не участвуют в среднем, классы с GT без детекций дают AP = 0;
  * mAP по размерам объектов (small < 32², medium < 96², large) с игнорированием,
    как в COCO. Площадь GT считается по боксу (в YOLO-разметке нет масок),
    поэтому small/medium/large могут немного отличаться от официальных.
Отличия от `yolo val`: ultralytics интерполирует иначе, поэтому числа могут
расходиться на ~0.5–1 п. Для сравнения методов между собой это не важно.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

import numpy as np

from det_core import Detections, box_area, pairwise_iou

if TYPE_CHECKING:
    import pandas as pd

    from fusion import ModelWeights

COCO_IOU_THRS = np.linspace(0.5, 0.95, 10)
AREA_RANGES: dict[str, tuple[float, float]] = {
    "all": (0.0, 1e10),
    "small": (0.0, 32.0 ** 2),
    "medium": (32.0 ** 2, 96.0 ** 2),
    "large": (96.0 ** 2, 1e10),
}
_RECALL_PTS = np.linspace(0.0, 1.0, 101)


@dataclass
class EvalResult:
    map: float                       # mAP@[.5:.95]
    map50: float
    map75: float
    ap_per_class: dict[int, float]   # AP@[.5:.95] по классам
    ap50_per_class: dict[int, float]
    support: dict[int, int]          # число GT-объектов класса
    map_by_area: dict[str, float] = field(default_factory=dict)
    n_images: int = 0

    def row(self) -> dict[str, float]:
        r = {"mAP50-95": self.map, "mAP50": self.map50, "mAP75": self.map75}
        for k in ("small", "medium", "large"):
            if k in self.map_by_area:
                r[f"mAP_{k[0]}"] = self.map_by_area[k]
        return r

    def to_dict(self) -> dict:
        return asdict(self)


def ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-точечный AP по кривым recall/precision (detections упорядочены по score)."""
    if len(recall) == 0:
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, _RECALL_PTS, side="left")
    q = np.zeros_like(_RECALL_PTS)
    ok = idx < len(envelope)
    q[ok] = envelope[idx[ok]]
    return float(q.mean())


def _match(ious: np.ndarray, g_ignore: np.ndarray, d_out_of_range: np.ndarray,
           thrs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Жадное сопоставление как в COCOeval.evaluateImg.

    ious (nd, ng): детекции уже отсортированы по убыванию score.
    Возвращает tp (nd, T) и ignore (nd, T).
    """
    nd, ng = ious.shape
    T = len(thrs)
    tp = np.zeros((nd, T), dtype=bool)
    ign = np.zeros((nd, T), dtype=bool)
    for ti, t in enumerate(thrs):
        t = min(float(t), 1 - 1e-10)
        matched = np.zeros(ng, dtype=bool)
        for di in range(nd):
            best = -1
            if ng:
                # Сначала неигнорируемые GT, затем игнорируемые (как в pycocotools).
                for pool in (~g_ignore, g_ignore):
                    cand = np.where(pool & ~matched, ious[di], -1.0)
                    j = int(np.argmax(cand))
                    if cand[j] >= t:
                        best = j
                        break
            if best >= 0:
                matched[best] = True
                tp[di, ti] = not g_ignore[best]
                ign[di, ti] = g_ignore[best]
            else:
                ign[di, ti] = d_out_of_range[di]
    return tp, ign


def evaluate_detections(
    predictions: Sequence[Detections],
    ground_truth: Sequence[Detections],
    iou_thrs: np.ndarray = COCO_IOU_THRS,
    max_det: int = 100,
    area_ranges: Optional[Mapping[str, tuple[float, float]]] = AREA_RANGES,
) -> EvalResult:
    """Оценивает предсказания против GT. Пары ищутся по image_id."""
    iou_thrs = np.asarray(iou_thrs, dtype=np.float64)
    ranges = dict(area_ranges or {"all": AREA_RANGES["all"]})
    if "all" not in ranges:
        ranges = {"all": AREA_RANGES["all"], **ranges}

    pred_by_id: dict = {}
    for p in predictions:
        if p.image_id in pred_by_id:
            raise ValueError(f"Повторяющийся image_id в предсказаниях: {p.image_id}")
        pred_by_id[p.image_id] = p
    gt_ids = [g.image_id for g in ground_truth]
    if len(set(gt_ids)) != len(gt_ids):
        raise ValueError("Повторяющиеся image_id в разметке")

    # acc[(area, cls)] -> списки scores / tp / ignore и число неигнорируемых GT
    acc: dict[tuple[str, int], dict] = {}

    def slot(a: str, c: int) -> dict:
        return acc.setdefault((a, c), {"scores": [], "tp": [], "ign": [], "npig": 0})

    for gt in ground_truth:
        pred = pred_by_id.get(gt.image_id, Detections.empty(image_id=gt.image_id))
        for c in np.union1d(np.unique(gt.labels), np.unique(pred.labels)):
            c = int(c)
            d = pred.select(pred.labels == c)
            d = d.select(np.argsort(-d.scores, kind="mergesort")[:max_det])
            g_boxes = gt.boxes[gt.labels == c]
            ious = pairwise_iou(d.boxes, g_boxes)
            d_area, g_area = box_area(d.boxes), box_area(g_boxes)
            for a, (lo, hi) in ranges.items():
                g_ign = (g_area < lo) | (g_area > hi)
                d_out = (d_area < lo) | (d_area > hi)
                tp, ign = _match(ious, g_ign, d_out, iou_thrs)
                s = slot(a, c)
                s["scores"].append(d.scores)
                s["tp"].append(tp)
                s["ign"].append(ign)
                s["npig"] += int((~g_ign).sum())

    T = len(iou_thrs)
    ap: dict[str, dict[int, np.ndarray]] = {a: {} for a in ranges}
    for (a, c), s in acc.items():
        if s["npig"] == 0:
            continue  # класс без GT в этом диапазоне — не участвует в среднем
        scores = np.concatenate(s["scores"])
        order = np.argsort(-scores, kind="mergesort")
        tp = np.concatenate(s["tp"]).reshape(-1, T)[order]
        ign = np.concatenate(s["ign"]).reshape(-1, T)[order]
        tps = np.cumsum(tp & ~ign, axis=0)
        fps = np.cumsum(~tp & ~ign, axis=0)
        recall = tps / s["npig"]
        precision = tps / np.maximum(tps + fps, np.spacing(1))
        ap[a][c] = np.array([ap_101(recall[:, t], precision[:, t]) for t in range(T)])

    def mean_ap(per_class: dict[int, np.ndarray], t_idx=None) -> float:
        if not per_class:
            return 0.0
        m = np.stack(list(per_class.values()))
        return float(m.mean() if t_idx is None else m[:, t_idx].mean())

    def t_index(v: float) -> Optional[int]:
        hit = np.flatnonzero(np.isclose(iou_thrs, v))
        return int(hit[0]) if len(hit) else None

    i50, i75 = t_index(0.5), t_index(0.75)
    all_ap = ap["all"]
    labels = np.concatenate([g.labels for g in ground_truth]) if ground_truth else np.zeros(0)
    u, cnt = np.unique(labels, return_counts=True)
    return EvalResult(
        map=mean_ap(all_ap),
        map50=mean_ap(all_ap, i50) if i50 is not None else float("nan"),
        map75=mean_ap(all_ap, i75) if i75 is not None else float("nan"),
        ap_per_class={c: float(v.mean()) for c, v in sorted(all_ap.items())},
        ap50_per_class={c: float(v[i50]) for c, v in sorted(all_ap.items())} if i50 is not None else {},
        support={int(k): int(v) for k, v in zip(u, cnt)},
        map_by_area={a: mean_ap(ap[a]) for a in ranges if a != "all" and ap[a]},
        n_images=len(ground_truth),
    )


# =============================================================================
# Вспомогательные функции для ноутбуков
# =============================================================================
MODEL_PREFIX = "[model] "


def size_category(area: np.ndarray) -> np.ndarray:
    """Площадь бокса -> 'small' / 'medium' / 'large' (границы COCO)."""
    area = np.asarray(area)
    return np.where(area < 32 ** 2, "small", np.where(area < 96 ** 2, "medium", "large"))


def results_table(results: Mapping[str, EvalResult]) -> "pd.DataFrame":
    """Таблица метрик; столбец Δ — разница mAP50-95 с лучшей одиночной моделью."""
    import pandas as pd

    df = pd.DataFrame({k: r.row() for k, r in results.items()}).T
    singles = [k for k in results if k.startswith(MODEL_PREFIX)]
    if singles:
        df["Δ vs best model"] = df["mAP50-95"] - df.loc[singles, "mAP50-95"].max()
    return df


def per_class_table(results: Mapping[str, EvalResult], names: Optional[Mapping[int, str]] = None,
                    metric: str = "ap") -> "pd.DataFrame":
    """AP по классам: строки — классы, столбцы — модели/методы, плюс support."""
    import pandas as pd

    attr = "ap50_per_class" if metric == "ap50" else "ap_per_class"
    df = pd.DataFrame({k: getattr(r, attr) for k, r in results.items()})
    first = next(iter(results.values()))
    df.insert(0, "support", pd.Series(first.support))
    if names:
        df.insert(0, "class", [names.get(int(c), str(c)) for c in df.index])
    df.index.name = "class_id"
    return df.sort_values("support", ascending=False)


def compute_weights(calib_results: Mapping[str, EvalResult], metric: str = "map",
                    power: float = 1.0, shrinkage: float = 10.0) -> dict[str, ModelWeights]:
    """Набор весов по калибровочной выборке: 'uniform', 'global', 'per_class'."""
    from fusion import ModelWeights

    names = list(calib_results)
    return {
        "uniform": ModelWeights.uniform(names),
        "global": ModelWeights.from_eval_results(calib_results, metric=metric, power=power),
        "per_class": ModelWeights.from_eval_results(calib_results, per_class=True, metric=metric,
                                                    power=power, shrinkage=shrinkage),
    }


def run_fusions(specs: Sequence[Mapping], predictions: Mapping[str, Sequence[Detections]],
                ground_truth: Sequence[Detections], weights: Optional[Mapping[str, ModelWeights]] = None,
                max_det: int = 100, return_predictions: bool = False,
                train: Optional[tuple] = None):
    """Прогоняет методы объединения и оценивает их.

    specs: [{"label": "WBF + w", "method": "weighted", "weights": "global", "params": {...}}, ...]
    train: (предсказания {модель: [...]}, разметка) части calib — для обучаемых методов,
           которые перед применением обучаются через fit().
    Возвращает {label: EvalResult} (и {label: fused_predictions}, если return_predictions).
    """
    from fusion import build_fusion

    model_names = list(predictions)
    results, fused_all = {}, {}
    for spec in specs:
        label = spec.get("label", spec["method"])
        params = dict(spec.get("params", {}))
        if spec.get("weights"):
            params["weights"] = (weights or {})[spec["weights"]]
        fusion = build_fusion(spec["method"], **params)
        if getattr(fusion, "trainable", False):
            if train is None:
                raise ValueError(f"Метод '{label}' обучаемый: передайте train=(предсказания, разметка)")
            fusion.fit([train[0][m] for m in model_names], train[1])
        fused = fusion.fuse_batch([predictions[m] for m in model_names])
        results[label] = evaluate_detections(fused, ground_truth, max_det=max_det)
        fused_all[label] = fused
    return (results, fused_all) if return_predictions else results


def evaluate_protocol(dataset, predictions: Mapping[str, Sequence[Detections]],
                      specs: Sequence[Mapping], calib_fraction: float = 0.5, seed: int = 0,
                      weights_cfg: Optional[Mapping] = None, max_det: int = 100) -> dict:
    """Полный честный протокол на одном разбиении: веса моделей и обучаемые методы —
    по calib, одиночные модели и все методы — на test."""
    calib_idx, test_idx = dataset.split_indices(calib_fraction, seed)
    sub = lambda seq, idx: [seq[i] for i in idx]  # noqa: E731
    gt_calib, gt_test = sub(dataset.ground_truth, calib_idx), sub(dataset.ground_truth, test_idx)
    calib = {m: evaluate_detections(sub(p, calib_idx), gt_calib, max_det=max_det)
             for m, p in predictions.items()}
    weights = compute_weights(calib, **dict(weights_cfg or {}))
    test_preds = {m: sub(p, test_idx) for m, p in predictions.items()}
    results = {f"{MODEL_PREFIX}{m}": evaluate_detections(p, gt_test, max_det=max_det)
               for m, p in test_preds.items()}
    calib_preds = {m: sub(p, calib_idx) for m, p in predictions.items()}
    results.update(run_fusions(specs, test_preds, gt_test, weights, max_det,
                               train=(calib_preds, gt_calib)))
    return {"results": results, "calib": calib, "weights": weights,
            "calib_idx": calib_idx, "test_idx": test_idx}


def compare_over_seeds(dataset, predictions, specs, seeds: Sequence[int] = (0, 1, 2, 3, 4),
                       calib_fraction: float = 0.5, weights_cfg: Optional[Mapping] = None,
                       metric: str = "mAP50-95", reference: Optional[str] = None) -> "pd.DataFrame":
    """Повторяет протокол на разных разбиениях. На маленьком test одна цифра — шум,
    поэтому смотрим среднее, разброс и как часто метод лучше лучшей одиночной модели.

    reference — метка метода-ориентира (например, та же схема без обучения): дополнительно
    считаются средний выигрыш над ним и число разбиений, где метод его обогнал."""
    import pandas as pd

    rows = []
    for s in seeds:
        res = evaluate_protocol(dataset, predictions, specs, calib_fraction, s, weights_cfg)
        tab = results_table(res["results"])
        for label, r in tab.iterrows():
            row = {"seed": s, "method": label, metric: r[metric],
                   "delta": r.get("Δ vs best model", np.nan)}
            if reference is not None:
                row["delta_ref"] = r[metric] - tab.loc[reference, metric]
            rows.append(row)
    long = pd.DataFrame(rows)
    order = list(dict.fromkeys(long["method"]))
    named = {"mean": (metric, "mean"), "std": (metric, "std"), "delta_mean": ("delta", "mean"),
             "wins": ("delta", lambda d: int((d > 0).sum()))}
    if reference is not None:
        named.update(delta_ref_mean=("delta_ref", "mean"),
                     wins_ref=("delta_ref", lambda d: int((d > 0).sum())))
    agg = long.groupby("method").agg(**named).reindex(order)
    agg["wins"] = agg["wins"].astype(int).astype(str) + f"/{len(seeds)}"
    if reference is not None:
        agg["wins_ref"] = agg["wins_ref"].astype(int).astype(str) + f"/{len(seeds)}"
        agg = agg.rename(columns={"delta_ref_mean": "Δ mean vs " + reference,
                                  "wins_ref": "wins vs " + reference})
    return agg


def iou_sweep(method: str, thresholds: Sequence[float], predictions, ground_truth,
              params: Optional[Mapping] = None, weights=None) -> "pd.DataFrame":
    """mAP метода в зависимости от iou_thr объединения."""
    import pandas as pd
    from fusion import build_fusion

    rows = []
    for t in thresholds:
        p = dict(params or {}, iou_thr=float(t))
        if weights is not None:
            p["weights"] = weights
        fused = build_fusion(method, **p).fuse_batch([predictions[m] for m in predictions])
        rows.append({"iou_thr": float(t), **evaluate_detections(fused, ground_truth).row()})
    return pd.DataFrame(rows)


def coverage_table(predictions: Mapping[str, Sequence[Detections]], ground_truth: Sequence[Detections],
                   iou_thr: float = 0.5, score_thr: float = 0.3) -> "pd.DataFrame":
    """Для каждого GT-объекта: какие модели его нашли (бокс того же класса,
    IoU >= iou_thr, score >= score_thr) и с каким лучшим score."""
    import pandas as pd

    by_model = {m: {p.image_id: p for p in preds} for m, preds in predictions.items()}
    rows = []
    for gt in ground_truth:
        areas, sizes = box_area(gt.boxes), size_category(box_area(gt.boxes))
        for j in range(len(gt)):
            row = {"image_id": gt.image_id, "label": int(gt.labels[j]),
                   "area": float(areas[j]), "size": str(sizes[j])}
            for m, d_by_id in by_model.items():
                d = d_by_id.get(gt.image_id, Detections.empty())
                d = d.select((d.labels == gt.labels[j]) & (d.scores >= score_thr))
                ious = pairwise_iou(gt.boxes[j:j + 1], d.boxes)[0]
                hit = ious >= iou_thr
                row[f"found_{m}"] = bool(hit.any())
                row[f"score_{m}"] = float(d.scores[hit].max()) if hit.any() else 0.0
            rows.append(row)
    df = pd.DataFrame(rows)
    found = [c for c in df.columns if c.startswith("found_")]
    df["n_found"] = df[found].sum(axis=1)
    return df


def coverage_summary(cov: "pd.DataFrame", by: Optional[str] = None) -> "pd.DataFrame":
    """Доли GT-объектов: найдены всеми / только одной моделью / никем; oracle recall."""
    import pandas as pd

    found = [c for c in cov.columns if c.startswith("found_")]
    models = [c[len("found_"):] for c in found]

    def summarize(g: "pd.DataFrame") -> "pd.Series":
        s = {"objects": len(g), "all models": (g["n_found"] == len(models)).mean()}
        for m in models:
            only = g[f"found_{m}"] & (g["n_found"] == 1)
            s[f"only {m}"] = only.mean()
        s["none"] = (g["n_found"] == 0).mean()
        for m in models:
            s[f"recall {m}"] = g[f"found_{m}"].mean()
        s["oracle recall"] = (g["n_found"] > 0).mean()
        return pd.Series(s)

    if by is None:
        return summarize(cov).to_frame("all").T
    return cov.groupby(by).apply(summarize, include_groups=False)


def prediction_table(predictions: Mapping[str, Sequence[Detections]], ground_truth: Sequence[Detections],
                     score_thr: float = 0.3, iou_tp: float = 0.5, iou_confirm: float = 0.55) -> "pd.DataFrame":
    """Для каждого предсказания со score >= score_thr: TP ли оно (IoU >= iou_tp с
    неиспользованным GT того же класса) и подтверждено ли другой моделью
    (её бокс того же класса с IoU >= iou_confirm и score >= score_thr).
    Показывает, насколько «согласие моделей» отделяет верные срабатывания от ложных."""
    import pandas as pd

    gt_by_id = {g.image_id: g for g in ground_truth}
    by_model = {m: {p.image_id: p.filter_score(score_thr) for p in preds}
                for m, preds in predictions.items()}
    rows = []
    for m, d_by_id in by_model.items():
        others = [o for o in by_model if o != m]
        for image_id, d in d_by_id.items():
            gt = gt_by_id.get(image_id)
            if gt is None:
                continue
            d = d.sorted()
            matched = np.zeros(len(gt), dtype=bool)
            ious_gt = pairwise_iou(d.boxes, gt.boxes)
            areas = box_area(d.boxes)
            for i in range(len(d)):
                cand = np.where((gt.labels == d.labels[i]) & ~matched, ious_gt[i], -1.0)
                j = int(np.argmax(cand)) if len(cand) else -1
                tp = j >= 0 and cand[j] >= iou_tp
                if tp:
                    matched[j] = True
                confirmed = False
                for o in others:
                    od = by_model[o].get(image_id, Detections.empty())
                    od = od.select(od.labels == d.labels[i])
                    if len(od) and pairwise_iou(d.boxes[i:i + 1], od.boxes).max() >= iou_confirm:
                        confirmed = True
                rows.append({"model": m, "image_id": image_id, "label": int(d.labels[i]),
                             "score": float(d.scores[i]), "size": str(size_category(areas[i])),
                             "is_tp": bool(tp), "confirmed": confirmed})
    return pd.DataFrame(rows)
