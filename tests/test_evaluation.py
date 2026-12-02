import numpy as np
import pytest

from det_core import Detections
from fusion import ModelWeights
from metrics import ap_101, evaluate_detections


def D(boxes, scores, labels, image_id, name="m"):
    return Detections(np.array(boxes, float).reshape(-1, 4), scores, labels, name, image_id)


def gt(boxes, labels, image_id):
    return D(boxes, np.ones(len(labels)), labels, image_id, "gt")


def test_perfect_predictions():
    g = [gt([[0, 0, 50, 50], [100, 100, 200, 200]], [0, 1], "a")]
    p = [D([[0, 0, 50, 50], [100, 100, 200, 200]], [0.9, 0.8], [0, 1], "a")]
    r = evaluate_detections(p, g)
    assert r.map == pytest.approx(1.0) and r.map50 == pytest.approx(1.0)
    assert r.ap_per_class == {0: pytest.approx(1.0), 1: pytest.approx(1.0)}
    assert r.support == {0: 1, 1: 1}


def test_no_predictions_and_wrong_class():
    g = [gt([[0, 0, 50, 50]], [0], "a")]
    assert evaluate_detections([Detections.empty(image_id="a")], g).map == 0.0
    assert evaluate_detections([D([[0, 0, 50, 50]], [0.9], [3], "a")], g).map == 0.0


def test_ap_hand_computed():
    # 2 GT; детекции: TP(0.9), FP(0.8), TP(0.7) -> AP = (51 + 50 * 2/3) / 101
    g = [gt([[0, 0, 50, 50], [100, 0, 150, 50]], [0, 0], "a")]
    p = [D([[0, 0, 50, 50], [300, 300, 350, 350], [100, 0, 150, 50]], [0.9, 0.8, 0.7], [0, 0, 0], "a")]
    r = evaluate_detections(p, g)
    assert r.map50 == pytest.approx((51 + 50 * 2 / 3) / 101, rel=1e-6)


def test_iou_thresholds():
    # IoU = 0.64 -> TP на порогах 0.50, 0.55, 0.60 -> mAP50-95 = 0.3
    g = [gt([[0, 0, 100, 100]], [0], "a")]
    p = [D([[0, 0, 100, 64]], [0.9], [0], "a")]
    r = evaluate_detections(p, g)
    assert r.map50 == pytest.approx(1.0)
    assert r.map75 == pytest.approx(0.0)
    assert r.map == pytest.approx(0.3)


def test_duplicate_is_fp_and_order_by_score():
    g = [gt([[0, 0, 50, 50]], [0], "a")]
    good_first = [D([[0, 0, 50, 50], [1, 1, 51, 51]], [0.9, 0.5], [0, 0], "a")]
    dup_first = [D([[300, 300, 350, 350], [0, 0, 50, 50]], [0.9, 0.5], [0, 0], "a")]
    assert evaluate_detections(good_first, g).map50 == pytest.approx(1.0)
    assert evaluate_detections(dup_first, g).map50 == pytest.approx(0.5, abs=0.01)


def test_multi_image_and_missing_prediction():
    g = [gt([[0, 0, 50, 50]], [0], "a"), gt([[0, 0, 50, 50]], [0], "b")]
    p = [D([[0, 0, 50, 50]], [0.9], [0], "a")]  # для "b" предсказаний нет
    r = evaluate_detections(p, g)
    assert r.map50 == pytest.approx(51 / 101, rel=1e-6)  # recall 0.5 с precision 1
    assert r.n_images == 2


def test_area_ranges():
    g = [gt([[0, 0, 10, 10], [100, 100, 300, 300]], [0, 0], "a")]   # small + large
    p = [D([[100, 100, 300, 300]], [0.9], [0], "a")]                 # нашли только large
    r = evaluate_detections(p, g)
    assert r.map_by_area["large"] == pytest.approx(1.0)
    assert r.map_by_area["small"] == pytest.approx(0.0)
    assert "medium" not in r.map_by_area  # нет GT этого размера


def test_ap_101_empty():
    assert ap_101(np.array([]), np.array([])) == 0.0


def test_weights_from_eval_results():
    g = [gt([[0, 0, 50, 50], [100, 100, 200, 200]], [0, 1], "a")]
    good = evaluate_detections([D([[0, 0, 50, 50], [100, 100, 200, 200]], [0.9, 0.9], [0, 1], "a")], g)
    half = evaluate_detections([D([[0, 0, 50, 50]], [0.9], [0], "a")], g)
    w = ModelWeights.from_eval_results({"A": good, "B": half})
    assert w.get("A") == 1.0 and w.get("B") == pytest.approx(0.5)
    wc = ModelWeights.from_eval_results({"A": good, "B": half}, per_class=True, shrinkage=0)
    assert wc.get("B", 0) == pytest.approx(1.0) and wc.get("B", 1) < 1e-3
