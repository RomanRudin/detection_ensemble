"""Шаги пайплайна из experiment.py на синтетике."""
import json

import numpy as np
import pytest

from experiment import (get_dataset, load_case_results, prediction_stats, run_models, save_case_result,
                        split_predictions, timed_fuse, tune_iou_thr)
from fusion import build_fusion
from metrics import MODEL_PREFIX, compare_over_seeds, evaluate_detections, results_table

MODELS = [dict(type="ultralytics", name="yolov8n"), dict(type="torchvision", name="ssd300")]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("root")
    ds = get_dataset(True, root, limit=40)
    preds, ms = run_models(MODELS, ds, root / "cache", use_synthetic=True, progress=False)
    return root, ds, preds, ms


def test_stand_ins_and_cache(pipeline):
    root, ds, preds, ms = pipeline
    assert list(preds) == ["yolov8n", "ssd300"] and len(preds["ssd300"]) == 40
    assert all(v > 0 for v in ms.values())
    preds2, ms2 = run_models(MODELS, ds, root / "cache", use_synthetic=True, progress=False)
    np.testing.assert_array_equal(preds["yolov8n"][3].boxes, preds2["yolov8n"][3].boxes)
    assert ms2 == pytest.approx(ms)  # время сохраняется в кеше
    assert len(list((root / "cache").glob("*.pkl"))) == 2
    assert set(prediction_stats(preds, ms).index) == {"yolov8n", "ssd300"}


def test_full_case_and_summary(pipeline, tmp_path):
    root, ds, preds, ms = pipeline
    split = split_predictions(preds, ds, 0.5, seed=0)
    assert len(split.calib_idx) == 20 and len(split.gt_test) == 20
    best, sweep = tune_iou_thr("weighted", {"iou_thr": 0.55}, split.calib, split.gt_calib, [0.4, 0.6])
    assert best in (0.4, 0.6) and len(sweep) == 2
    fused, fms = timed_fuse(build_fusion("weighted", iou_thr=best), split.test)
    assert len(fused) == 20 and fms >= 0
    res = {f"{MODEL_PREFIX}{m}": evaluate_detections(p, split.gt_test) for m, p in split.test.items()}
    res["WBF"] = evaluate_detections(fused, split.gt_test)
    table = results_table(res)
    spec = {"label": "WBF", "method": "weighted", "params": {"iou_thr": best}}
    seeds = compare_over_seeds(ds, preds, [spec], seeds=(0, 1))
    for method in ("wbf", "nms"):
        save_case_result(tmp_path / f"pair__{method}.json", case_id=f"pair__{method}", model_set="pair",
                         method=method, models=MODELS, fusion_method="weighted",
                         fusion_params={"iou_thr": best, "weights": object()}, weights_mode=None,
                         test_table=table, seed_summary=seeds, ensemble_label="WBF",
                         ms_per_image=ms, fusion_ms=fms, protocol={"seed": 0, "n_images": len(ds)})
    data = json.loads((tmp_path / "pair__wbf.json").read_text())
    assert "weights" not in data["fusion"]["params"] and data["test"]["WBF"]["mAP50-95"] > 0
    summary, raw = load_case_results(tmp_path)
    assert len(summary) == 2 and summary["wins"].iloc[0].endswith("/2")
    assert summary["Δ vs best model"].iloc[0] == pytest.approx(
        table.loc["WBF", "mAP50-95"] - table.loc[[f"{MODEL_PREFIX}yolov8n", f"{MODEL_PREFIX}ssd300"],
                                                 "mAP50-95"].max())
