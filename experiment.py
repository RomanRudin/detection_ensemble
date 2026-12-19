"""Шаги пайплайна, которые повторяются во всех ноутбуках-случаях:
данные, запуск моделей, разбиение calib/test, подбор порога, объединение с замером
времени, сохранение и сводка результатов."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from data_utils import (DetectionDataset, download_coco_val2017, load_coco128, load_coco_json,
                        load_yolo_dataset, make_synthetic_yolo_dataset)
from det_core import Detections
from detectors import build_detector, predict_cached, synthetic_stand_in


# =============================================================================
# Данные и модели
# =============================================================================
DATASETS = ("coco128", "coco_val2017", "synthetic")


def get_dataset(dataset: str | bool, root: str | Path, limit: Optional[int] = None,
                split: str = "val", coco_dir: Optional[str | Path] = None) -> DetectionDataset:
    """Набор данных по имени:

    "coco128"      — 128 изображений через ultralytics (из COCO train2017: модели их видели!);
    "coco_val2017" — COCO val2017 (5000 изображений, на них модели не обучались); скачивается
                     в coco_dir (по умолчанию <проект>/datasets/coco), limit берёт первые N;
    "synthetic"    — синтетический датасет для проверки пайплайна без нейросетей.
    (Для совместимости True/False означают "synthetic"/"coco128".)
    """
    if isinstance(dataset, bool):
        dataset = "synthetic" if dataset else "coco128"
    if dataset == "coco128":
        return load_coco128(split, limit=limit)
    if dataset == "coco_val2017":
        img_dir, ann_file = download_coco_val2017(coco_dir or Path(root) / "datasets" / "coco")
        return load_coco_json(img_dir, ann_file, limit=limit)
    if dataset == "synthetic":
        syn_root = Path(root) / "runs" / "synthetic_dataset"
        img_dir = syn_root / "images" / "val"
        if not img_dir.exists():
            make_synthetic_yolo_dataset(syn_root, n_images=128, num_classes=80, size=(640, 480),
                                        max_objects=8)
        return load_yolo_dataset(img_dir, names={c: f"class_{c}" for c in range(80)}, limit=limit)
    raise ValueError(f"Неизвестный набор данных '{dataset}'; доступны {DATASETS}")


def dataset_summary(dataset: DetectionDataset) -> dict:
    support = dataset.class_support()
    return {"изображений": len(dataset), "объектов": sum(support.values()), "классов": len(support)}


def run_models(model_cfgs: Sequence[Mapping[str, Any]], dataset: DetectionDataset,
               cache_dir: Optional[str | Path], use_synthetic: bool = False,
               progress: bool = True) -> tuple[dict[str, list[Detections]], dict[str, float]]:
    """Запускает модели (или берёт из кеша). Возвращает предсказания и мс/изображение."""
    predictions, ms_per_image = {}, {}
    for cfg in model_cfgs:
        cfg = synthetic_stand_in(cfg) if use_synthetic else dict(cfg)
        detector = build_detector(**cfg)
        predictions[detector.name] = predict_cached(detector, dataset.image_paths, cache_dir, progress)
        ms_per_image[detector.name] = 1000 * detector.last_inference_s / max(len(dataset), 1)
        del detector
    return predictions, ms_per_image


def prediction_stats(predictions: Mapping[str, Sequence[Detections]],
                     ms_per_image: Optional[Mapping[str, float]] = None) -> "pd.DataFrame":
    import pandas as pd

    return pd.DataFrame({
        m: {"боксов/изобр.": np.mean([len(p) for p in preds]),
            "боксов/изобр. (score ≥ 0.3)": np.mean([len(p.filter_score(0.3)) for p in preds]),
            "мс/изобр.": (ms_per_image or {}).get(m, np.nan)}
        for m, preds in predictions.items()}).T


# =============================================================================
# Разбиение
# =============================================================================
@dataclass
class Split:
    calib_idx: list[int]
    test_idx: list[int]
    calib: dict[str, list[Detections]]
    test: dict[str, list[Detections]]
    gt_calib: list[Detections]
    gt_test: list[Detections]


def split_predictions(predictions: Mapping[str, Sequence[Detections]], dataset: DetectionDataset,
                      calib_fraction: float = 0.5, seed: int = 0) -> Split:
    """calib — подбор весов и порогов, test — итоговая оценка (в COCO128 train = val)."""
    ci, ti = dataset.split_indices(calib_fraction, seed)
    if not ti:
        raise ValueError("Пустая тестовая выборка: уменьшите calib_fraction")
    sub = lambda seq, idx: [seq[i] for i in idx]  # noqa: E731
    return Split(ci, ti, {m: sub(p, ci) for m, p in predictions.items()},
                 {m: sub(p, ti) for m, p in predictions.items()},
                 sub(dataset.ground_truth, ci), sub(dataset.ground_truth, ti))


# =============================================================================
# Объединение
# =============================================================================
def tune_iou_thr(method: str, params: Mapping[str, Any], predictions_calib, gt_calib,
                 grid: Sequence[float], weights=None) -> tuple[float, "pd.DataFrame"]:
    """Перебор iou_thr объединения на calib; возвращает лучший порог по mAP50-95 и кривую."""
    from metrics import iou_sweep

    base = {k: v for k, v in params.items() if k != "iou_thr"}
    sweep = iou_sweep(method, grid, predictions_calib, gt_calib, params=base, weights=weights)
    best = float(sweep.loc[sweep["mAP50-95"].idxmax(), "iou_thr"])
    return best, sweep


def timed_fuse(fusion, predictions: Mapping[str, Sequence[Detections]]) -> tuple[list[Detections], float]:
    """Объединение с замером времени (мс на изображение)."""
    per_model = [predictions[m] for m in predictions]
    t0 = time.perf_counter()
    fused = fusion.fuse_batch(per_model)
    ms = 1000 * (time.perf_counter() - t0) / max(len(per_model[0]), 1)
    return fused, ms


# =============================================================================
# Сохранение и сводка
# =============================================================================
def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return str(x)


def save_case_result(path: str | Path, *, case_id: str, model_set: str, method: str,
                     models: Sequence[Mapping], fusion_method: str, fusion_params: Mapping,
                     weights_mode: Optional[str], test_table, seed_summary, ensemble_label: str,
                     ms_per_image: Mapping[str, float], fusion_ms: float, protocol: Mapping,
                     per_class=None, learned: Optional[Mapping] = None) -> Path:
    """Сохраняет результат одного случая в JSON (его читает compare_all.ipynb)."""
    params = {k: v for k, v in fusion_params.items() if k != "weights"}
    payload = {
        "case_id": case_id, "model_set": model_set, "method": method,
        "models": [m.get("name") for m in models], "model_configs": list(models),
        "fusion": {"method": fusion_method, "params": params, "weights": weights_mode},
        "ensemble_label": ensemble_label,
        "test": test_table.to_dict(orient="index"),
        "seeds": seed_summary.to_dict(orient="index") if seed_summary is not None else None,
        "per_class": per_class.to_dict(orient="index") if per_class is not None else None,
        "ms_per_image": dict(ms_per_image), "fusion_ms_per_image": fusion_ms,
        "protocol": dict(protocol),
        "learned": dict(learned) if learned else None,   # что выучил обучаемый метод
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_case_results(results_dir: str | Path) -> tuple["pd.DataFrame", list[dict]]:
    """Сводка по всем сохранённым случаям: одна строка на случай."""
    import pandas as pd

    from metrics import MODEL_PREFIX

    raw = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*.json"))]
    rows = []
    for r in raw:
        ens = r["test"][r["ensemble_label"]]
        singles = {k[len(MODEL_PREFIX):]: v for k, v in r["test"].items() if k.startswith(MODEL_PREFIX)}
        best_name = max(singles, key=lambda k: singles[k]["mAP50-95"])
        seeds = (r.get("seeds") or {}).get(r["ensemble_label"], {})
        base_label = (r.get("learned") or {}).get("baseline_label")
        base_map = r["test"][base_label]["mAP50-95"] if base_label in r["test"] else None
        seeds_ref = seeds.get(f"wins vs {base_label}") if base_label else None
        rows.append({
            "case_id": r["case_id"], "model_set": r["model_set"], "method": r["method"],
            "mAP50-95": ens["mAP50-95"], "mAP50": ens["mAP50"],
            "best model": best_name, "best model mAP50-95": singles[best_name]["mAP50-95"],
            "Δ vs best model": ens["mAP50-95"] - singles[best_name]["mAP50-95"],
            "Δ vs без обучения": None if base_map is None else ens["mAP50-95"] - base_map,
            "wins vs без обучения": seeds_ref,
            "seeds mean": seeds.get("mean"), "seeds std": seeds.get("std"),
            "seeds Δ mean": seeds.get("delta_mean"), "wins": seeds.get("wins"),
            "мс/изобр. (модели + fusion)": sum(r["ms_per_image"].values()) + r["fusion_ms_per_image"],
            "iou_thr": r["fusion"]["params"].get("iou_thr"),
            **{f"protocol.{k}": v for k, v in r["protocol"].items()},
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("case_id").sort_values(["model_set", "mAP50-95"], ascending=[True, False])
    return df, raw
