"""Данные, синтетический детектор, обмен файлами между ноутбуками и функции анализа."""
import numpy as np
import pytest

from data_utils import load_predictions, load_yolo_dataset, make_synthetic_yolo_dataset, save_predictions
from detectors import build_detector, predict_cached
from metrics import (
    compare_over_seeds, coverage_summary, coverage_table, evaluate_protocol, iou_sweep,
    per_class_table, prediction_table, results_table,
)

SPECS = [
    {"label": "NMS", "method": "nms", "params": {"iou_thr": 0.5}},
    {"label": "WBF", "method": "weighted", "params": {"iou_thr": 0.5}},
    {"label": "WBF+pc", "method": "weighted", "weights": "per_class", "params": {"iou_thr": 0.5}},
]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    img_dir = make_synthetic_yolo_dataset(tmp_path_factory.mktemp("ds"), n_images=60, num_classes=3)
    ds = load_yolo_dataset(img_dir, names=["cat", "dog", "car"])
    a = build_detector("synthetic", name="A", recall={0: 0.95, 1: 0.3, 2: 0.7}, num_classes=3, seed=1)
    b = build_detector("synthetic", name="B", recall={0: 0.3, 1: 0.95, 2: 0.7}, num_classes=3, seed=2)
    preds = {d.name: d.predict(ds.image_paths, progress=False) for d in (a, b)}
    return ds, preds


def test_dataset_and_split(setup):
    ds, _ = setup
    assert len(ds) == 60 and ds.names[0] == "cat"
    g = ds.ground_truth[0]
    assert g.image_id == "img_0000" and (g.boxes[:, 2] > g.boxes[:, 0]).all()
    a, b = ds.split_indices(0.5, seed=1)
    assert len(a) == 30 and not set(a) & set(b) and ds.split_indices(0.5, seed=1) == (a, b)


def test_synthetic_perfect_detector(setup):
    ds, _ = setup
    det = build_detector("synthetic", name="p", recall=1.0, jitter=0.0, fp_per_image=0)
    for p, g in zip(det.predict(ds.image_paths[:5], progress=False), ds.ground_truth[:5]):
        np.testing.assert_allclose(np.sort(p.boxes, 0), np.sort(g.boxes, 0), atol=1e-3)


def test_cache_and_bundle(setup, tmp_path):
    ds, preds = setup
    det = build_detector("synthetic", name="c", recall=0.5)
    p1 = predict_cached(det, ds.image_paths[:4], tmp_path, progress=False)
    p2 = predict_cached(det, ds.image_paths[:4], tmp_path, progress=False)
    np.testing.assert_array_equal(p1[0].boxes, p2[0].boxes)
    path = save_predictions(tmp_path / "b.pkl", ds, preds, {"x": 1})
    ds2, preds2, meta = load_predictions(path)
    assert ds2.image_ids == ds.image_ids and set(preds2) == {"A", "B"} and meta == {"x": 1}
    with pytest.raises(ValueError):
        save_predictions(tmp_path / "bad.pkl", ds, {"A": preds["A"][::-1]})


def test_protocol_complementary_models(setup):
    ds, preds = setup
    res = evaluate_protocol(ds, preds, SPECS, calib_fraction=0.5, seed=0,
                            weights_cfg={"shrinkage": 5})
    tab = results_table(res["results"])
    assert list(tab.index) == ["[model] A", "[model] B", "NMS", "WBF", "WBF+pc"]
    assert tab.loc["WBF+pc", "Δ vs best model"] > 0 and tab.loc["NMS", "Δ vs best model"] > 0
    w = res["weights"]["per_class"]
    assert w.get("A", 0) > w.get("B", 0) and w.get("B", 1) > w.get("A", 1)
    pc = per_class_table(res["results"], ds.names)
    assert {"class", "support", "WBF+pc"} <= set(pc.columns) and len(pc) == 3


def test_seeds_and_sweep(setup):
    ds, preds = setup
    agg = compare_over_seeds(ds, preds, SPECS[:2], seeds=(0, 1))
    assert set(agg.columns) >= {"mean", "std", "wins"} and agg.loc["NMS", "wins"].endswith("/2")
    sw = iou_sweep("weighted", [0.4, 0.6], preds, ds.ground_truth)
    assert list(sw["iou_thr"]) == [0.4, 0.6] and "mAP50-95" in sw


def test_coverage_and_predictions(setup):
    ds, preds = setup
    cov = coverage_table(preds, ds.ground_truth, score_thr=0.0)
    assert len(cov) == sum(len(g) for g in ds.ground_truth)
    by_label = coverage_summary(cov, by="label")
    # Класс 0 «видит» в основном A, класс 1 — в основном B.
    assert by_label.loc[0, "only A"] > by_label.loc[0, "only B"]
    assert by_label.loc[1, "only B"] > by_label.loc[1, "only A"]
    s = coverage_summary(cov)
    assert s["oracle recall"].iloc[0] >= max(s["recall A"].iloc[0], s["recall B"].iloc[0])
    pt = prediction_table(preds, ds.ground_truth, score_thr=0.3)
    prec = pt.groupby("confirmed")["is_tp"].mean()
    assert prec[True] > prec[False]  # подтверждённые другой моделью точнее
