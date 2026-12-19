import numpy as np
import pytest

from det_core import COCO91_IDS, Detections, batched_nms, coco80_to_coco91, coco91_to_coco80, pairwise_iou
from fusion import (
    ConcatNMSFusion, MeanBoxFusion, ModelWeights, WeightedBoxFusion,
    available_fusions, build_fusion, cluster_detections,
)


def det(boxes, scores, labels, name):
    return Detections(np.array(boxes, float), np.array(scores, float), np.array(labels), name, 0)


@pytest.fixture
def two_models():
    # Один общий объект (класс 0), плюс по одному «одиночному» боксу у каждой модели.
    a = det([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.4], [0, 1], "yolo")
    b = det([[1, 1, 11, 11], [80, 80, 90, 90]], [0.6, 0.5], [0, 2], "ssd")
    return a, b


def test_iou_basic():
    iou = pairwise_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou[0], [1.0, 1 / 3, 0.0], atol=1e-6)


def test_batched_nms_keeps_other_classes():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], float)
    keep = batched_nms(boxes, np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1]), 0.5)
    assert sorted(keep.tolist()) == [0, 2]


def test_clustering(two_models):
    clusters = cluster_detections(two_models, iou_thr=0.5)
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [1, 1, 2]


def test_mean_fusion_box_and_score(two_models):
    out = MeanBoxFusion(iou_thr=0.5, penalize_missing=True).fuse(two_models)
    top = out.select(np.array([0]))
    np.testing.assert_allclose(top.boxes[0], [0.5, 0.5, 10.5, 10.5])
    assert top.scores[0] == pytest.approx((0.9 + 0.6) / 2)
    # Одиночный бокс штрафуется: 0.5 / 2 моделей
    assert out.scores[out.labels == 2][0] == pytest.approx(0.25)


def test_no_penalty(two_models):
    out = MeanBoxFusion(iou_thr=0.5, penalize_missing=False).fuse(two_models)
    assert out.scores[out.labels == 2][0] == pytest.approx(0.5)


def test_weighted_fusion_global_weights(two_models):
    w = ModelWeights({"yolo": 1.0, "ssd": 0.5})
    out = WeightedBoxFusion(weights=w, use_scores=False, iou_thr=0.5).fuse(two_models)
    box = out.boxes[out.labels == 0][0]
    # (1*0 + 0.5*1) / 1.5 = 1/3
    np.testing.assert_allclose(box, [1 / 3, 1 / 3, 10 + 1 / 3, 10 + 1 / 3], atol=1e-5)
    score = out.scores[out.labels == 0][0]
    assert score == pytest.approx((1.0 * 0.9 + 0.5 * 0.6) / 1.5)


def test_wbf_uses_scores(two_models):
    out = WeightedBoxFusion(iou_thr=0.5).fuse(two_models)  # равные веса -> классический WBF
    box = out.boxes[out.labels == 0][0]
    expected = (0.9 * 0 + 0.6 * 1) / 1.5
    assert box[0] == pytest.approx(expected)


def test_per_class_weights_switch_priority():
    a = det([[0, 0, 10, 10]], [0.8], [5], "yolo")
    b = det([[4, 0, 14, 10]], [0.8], [5], "ssd")
    w = ModelWeights({"yolo": 1.0, "ssd": 1.0}, per_class={"yolo": {5: 0.1}, "ssd": {5: 1.0}})
    out = WeightedBoxFusion(weights=w, iou_thr=0.3).fuse([a, b])
    assert out.boxes[0, 0] > 3.0  # на классе 5 доверяем SSD


def test_class_agnostic_vote():
    a = det([[0, 0, 10, 10]], [0.9], [3], "yolo")
    b = det([[0, 0, 10, 10]], [0.5], [7], "ssd")
    out = WeightedBoxFusion(iou_thr=0.5, class_agnostic=True).fuse([a, b])
    assert len(out) == 1 and out.labels[0] == 3
    out2 = WeightedBoxFusion(iou_thr=0.5, class_agnostic=False).fuse([a, b])
    assert len(out2) == 2


def test_nms_fusion(two_models):
    out = ConcatNMSFusion(iou_thr=0.5).fuse(two_models)
    assert len(out) == 3
    assert out.scores[0] == pytest.approx(0.9)


def test_nms_fusion_weights_change_winner(two_models):
    w = ModelWeights({"yolo": 0.5, "ssd": 1.0})
    out = ConcatNMSFusion(iou_thr=0.5, weights=w).fuse(two_models)
    top = out.boxes[out.labels == 0][0]
    np.testing.assert_allclose(top, [1, 1, 11, 11])  # 0.6*1 > 0.9*0.5


def test_empty_inputs():
    e1, e2 = Detections.empty("a", 0), Detections.empty("b", 0)
    for name in available_fusions():
        f = build_fusion(name)
        if not f.trainable:   # обучаемые методы проверяются в test_learning.py
            assert len(f.fuse([e1, e2])) == 0


def test_registry_and_batch(two_models):
    assert {"nms", "mean", "weighted", "tuned", "calibrated", "learned"} <= set(available_fusions())
    f = build_fusion("weighted", iou_thr=0.5)
    res = f.fuse_batch([[two_models[0]] * 3, [two_models[1]] * 3])
    assert len(res) == 3 and res[0].model_name == "ensemble:weighted"


def test_duplicate_model_names_rejected(two_models):
    a, b = two_models
    b.model_name = "yolo"
    with pytest.raises(ValueError):
        MeanBoxFusion().fuse([a, b])


def test_weights_from_metrics():
    w = ModelWeights.from_metric({"yolo": 0.4, "ssd": 0.2})
    assert w.get("yolo") == 1.0 and w.get("ssd") == pytest.approx(0.5)
    pc = ModelWeights.from_per_class_ap(
        {"yolo": {0: 0.8, 1: 0.1, 2: np.nan}, "ssd": {0: 0.4, 1: 0.6, 2: np.nan}},
        support={0: 1000, 1: 1000}, shrinkage=10,
    )
    assert pc.get("yolo", 0) == 1.0 and pc.get("ssd", 1) == 1.0
    assert pc.get("yolo", 1) < 0.5
    # Класс без данных -> веса по общей метрике (среднее AP: yolo 0.45, ssd 0.5)
    assert pc.get("ssd", 2) == pytest.approx(1.0)
    assert pc.get("yolo", 2) == pytest.approx(0.45 / 0.5)


def test_shrinkage_on_rare_class():
    ap = {"yolo": {0: 1.0}, "ssd": {0: 0.0}}
    g = {"yolo": 0.5, "ssd": 0.5}
    rare = ModelWeights.from_per_class_ap(ap, g, support={0: 1}, shrinkage=10)
    frequent = ModelWeights.from_per_class_ap(ap, g, support={0: 1000}, shrinkage=10)
    assert rare.get("ssd", 0) > frequent.get("ssd", 0)


def test_label_maps():
    assert len(COCO91_IDS) == 80
    labs80 = np.arange(80)
    np.testing.assert_array_equal(coco91_to_coco80(coco80_to_coco91(labs80)), labs80)
    assert coco91_to_coco80(np.array([0, 12]))[0] == -1  # фон и «дыра»
