{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# yolov8n+ssd300+retinanet · Среднее с весами моделей по AP каждого класса на валидации\n",
    "\n",
    "**Модели:** `yolov8n`, `ssd300`, `retinanet`\n",
    "\n",
    "Пример тройки: к паре из задачи добавлен RetinaNet — одностадийная модель с якорями и focal loss, заметно сильнее SSD.\n",
    "\n",
    "**Метод:** `weighted` с весами `per_class`\n",
    "\n",
    "Как предыдущий метод, но веса свои для каждого класса: модели больше доверяют на тех классах, где она точнее на calib. AP редких классов стягивается к общей mAP модели (`shrinkage`), иначе на COCO128 веса будут шумом.\n",
    "\n",
    "**Пайплайн:** данные → инференс моделей → разбиение calib/test →\n",
    "веса моделей по calib → подбор `iou_thr` на calib → объединение на test →\n",
    "сравнение с одиночными моделями → устойчивость к разбиению → разбор по классам → примеры → сохранение результата.\n",
    "\n",
    " "
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "import sys\n",
    "from pathlib import Path\n",
    "\n",
    "# Корень проекта — папка с общими модулями (ноутбук можно запускать из любой подпапки)\n",
    "ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / \"experiment.py\").exists())\n",
    "sys.path.insert(0, str(ROOT))\n",
    "\n",
    "import matplotlib.pyplot as plt\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "\n",
    "import viz\n",
    "from experiment import (dataset_summary, get_dataset, prediction_stats, run_models,\n",
    "                        save_case_result, split_predictions, timed_fuse, tune_iou_thr)\n",
    "from fusion import build_fusion\n",
    "from metrics import (MODEL_PREFIX, compare_over_seeds, compute_weights, evaluate_detections,\n",
    "                     per_class_table, results_table)\n",
    "\n",
    "viz.apply_style()\n",
    "pd.set_option(\"display.precision\", 4)"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 0. Конфигурация случая"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "CASE_ID = \"yolov8n+ssd300+retinanet__wval_per_class\"\n",
    "MODEL_SET = \"yolov8n+ssd300+retinanet\"\n",
    "METHOD = \"wval_per_class\"\n",
    "\n",
    "DATASET = \"coco128\"     # \"coco128\" (задание) | \"coco_val2017\" (модели его не видели) | \"synthetic\"\n",
    "LIMIT = None             \n",
    "USE_SYNTHETIC = DATASET == \"synthetic\"    \n",
    "CALIB_FRACTION = 0.5     \n",
    "SEED = 0                \n",
    "SEEDS = [0, 1, 2, 3, 4] \n",
    "\n",
    "CACHE_DIR = ROOT / \"runs\" / \"cache\"\n",
    "RESULTS_DIR = ROOT / \"runs\" / \"results\" / DATASET\n",
    "\n",
    "MODELS = [\n",
    "    {'type': 'ultralytics',\n",
    " 'name': 'yolov8n',\n",
    " 'weights': 'yolov8n.pt',\n",
    " 'conf_thr': 0.001,\n",
    " 'nms_iou': 0.7,\n",
    " 'imgsz': 640},\n",
    "    {'type': 'torchvision',\n",
    " 'name': 'ssd300',\n",
    " 'arch': 'ssd300_vgg16',\n",
    " 'conf_thr': 0.001,\n",
    " 'model_kwargs': {'detections_per_img': 300}},\n",
    "    {'type': 'torchvision',\n",
    " 'name': 'retinanet',\n",
    " 'arch': 'retinanet_resnet50_fpn_v2',\n",
    " 'conf_thr': 0.001,\n",
    " 'model_kwargs': {'detections_per_img': 300}},\n",
    "]\n",
    "\n",
    "FUSION_METHOD = \"weighted\"\n",
    "FUSION_PARAMS = {'iou_thr': 0.55, 'use_scores': False, 'penalize_missing': True, 'class_agnostic': False}\n",
    "WEIGHTS_MODE = 'per_class'   # None | \"global\" | \"per_class\"\n",
    "WEIGHTS_CFG = dict(metric='map', power=1.0, shrinkage=10)\n",
    "ENSEMBLE_LABEL = \"ensemble: Weighted (val AP per class)\"\n",
    "\n",
    "TUNE_IOU = True         # подобрать iou_thr на calib (на test не подбираем — это была бы подгонка)\n",
    "IOU_GRID = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Данные"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "dataset = get_dataset(DATASET, ROOT, LIMIT)\n",
    "dataset_summary(dataset)"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Инференс моделей"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "predictions, ms_per_image = run_models(MODELS, dataset, CACHE_DIR, USE_SYNTHETIC)\n",
    "model_names = list(predictions)\n",
    "colors = viz.assign_colors(model_names)\n",
    "prediction_stats(predictions, ms_per_image)"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Разбиение calib / test\n",
    "\n",
    "В COCO128 train и val — одни и те же изображения, поэтому делим сами; для coco_val2017 — то же\n",
    "разбиение (calib — подбор весов, порогов и обучение, test — итоговая оценка)."
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "split = split_predictions(predictions, dataset, CALIB_FRACTION, SEED)\n",
    "print(f\"calib: {len(split.calib_idx)} изобр., test: {len(split.test_idx)} изобр.\")"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Веса моделей по calib"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "calib_results = {m: evaluate_detections(split.calib[m], split.gt_calib) for m in model_names}\n",
    "all_weights = compute_weights(calib_results, **WEIGHTS_CFG)\n",
    "weights = all_weights[WEIGHTS_MODE]\n",
    "\n",
    "calib_table = results_table({f\"{MODEL_PREFIX}{m}\": r for m, r in calib_results.items()})\n",
    "calib_table[\"вес (global)\"] = [all_weights[\"global\"].get(m) for m in model_names]\n",
    "calib_table"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "# Веса по классам: классы, где модели расходятся сильнее всего (≥ 3 объектов в calib)\n",
    "pcw = pd.DataFrame({m: weights.per_class[m] for m in model_names})\n",
    "pcw[\"support (calib)\"] = pd.Series(calib_results[model_names[0]].support)\n",
    "pcw[\"разброс весов\"] = pcw[model_names].max(axis=1) - pcw[model_names].min(axis=1)\n",
    "pcw.index = [dataset.class_name(c) for c in pcw.index]\n",
    "pcw[pcw[\"support (calib)\"] >= 3].sort_values(\"разброс весов\", ascending=False).head(12)"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Подбор порога IoU объединения на calib"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "if TUNE_IOU:\n",
    "    best_iou, sweep = tune_iou_thr(FUSION_METHOD, FUSION_PARAMS, split.calib, split.gt_calib,\n",
    "                                   IOU_GRID, weights)\n",
    "    best_single_calib = max(evaluate_detections(split.calib[m], split.gt_calib).map for m in model_names)\n",
    "    viz.plot_sweep({ENSEMBLE_LABEL: sweep}, baseline=best_single_calib,\n",
    "                   title=\"mAP50-95 от iou_thr на calib\")\n",
    "    plt.show()\n",
    "    FUSION_PARAMS[\"iou_thr\"] = best_iou\n",
    "print(\"Параметры объединения:\", FUSION_PARAMS)"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Объединение на test"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "fusion = build_fusion(FUSION_METHOD, **FUSION_PARAMS, **({\"weights\": weights} if weights else {}))\n",
    "fused, fusion_ms = timed_fuse(fusion, split.test)\n",
    "print(f\"Объединение: {fusion_ms:.1f} мс/изобр.; в среднем {np.mean([len(f) for f in fused]):.1f} боксов/изобр.\")"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Оценка на test"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "results = {f\"{MODEL_PREFIX}{m}\": evaluate_detections(split.test[m], split.gt_test) for m in model_names}\n",
    "results[ENSEMBLE_LABEL] = evaluate_detections(fused, split.gt_test)\n",
    "table = results_table(results)\n",
    "table"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(table) + 1.6))\n",
    "viz.plot_metric_bars(table, \"mAP50-95\", ax=axes[0])\n",
    "viz.plot_metric_bars(table, \"mAP50\", ax=axes[1])\n",
    "axes[1].set_yticklabels([])\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "size_cols = [c for c in [\"mAP_s\", \"mAP_m\", \"mAP_l\"] if c in table]\n",
    "viz.plot_grouped_bars(table[size_cols].rename(index=lambda s: s.replace(MODEL_PREFIX, \"\")),\n",
    "                      size_cols, title=\"mAP50-95 по размерам объектов (test)\", ylabel=\"mAP50-95\")\n",
    "plt.show()"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Устойчивость к разбиению\n",
    "\n",
    " \n",
    " "
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "spec = {\"label\": ENSEMBLE_LABEL, \"method\": FUSION_METHOD, \"params\": dict(FUSION_PARAMS),\n",
    "        \"weights\": WEIGHTS_MODE}\n",
    "seed_summary = compare_over_seeds(dataset, predictions, [spec], SEEDS, CALIB_FRACTION, WEIGHTS_CFG)\n",
    "viz.plot_seed_summary(seed_summary)\n",
    "plt.show()\n",
    "seed_summary"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 9. По классам: где ансамбль лучше и хуже лучшей модели"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "best_model = table.loc[[f\"{MODEL_PREFIX}{m}\" for m in model_names], \"mAP50-95\"].idxmax()\n",
    "per_class = per_class_table(results, dataset.names)\n",
    "viz.plot_per_class_diff(per_class, ENSEMBLE_LABEL, best_model, min_support=3, top=25)\n",
    "plt.show()"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 10. Пример"
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "k = 0   # номер изображения в test\n",
    "i = split.test_idx[k]\n",
    "panels = [(\"GT\", dataset.ground_truth[i])] + [(m, predictions[m][i]) for m in model_names] \\\n",
    "         + [(ENSEMBLE_LABEL, fused[k])]\n",
    "viz.show_detections(dataset.image_paths[i], panels, dataset.names, score_thr=0.3, ncols=2,\n",
    "                    colors={ENSEMBLE_LABEL: viz.ENSEMBLE_COLOR})\n",
    "plt.show()"
   ],
   "execution_count": null,
   "outputs": []
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 11. Сохранение результата\n",
    "\n",
    " "
   ]
  },
  {
   "cell_type": "code",
   "metadata": {},
   "source": [
    "path = save_case_result(\n",
    "    RESULTS_DIR / f\"{CASE_ID}.json\", case_id=CASE_ID, model_set=MODEL_SET, method=METHOD,\n",
    "    models=MODELS, fusion_method=FUSION_METHOD, fusion_params=FUSION_PARAMS,\n",
    "    weights_mode=WEIGHTS_MODE, test_table=table, seed_summary=seed_summary,\n",
    "    ensemble_label=ENSEMBLE_LABEL, ms_per_image=ms_per_image, fusion_ms=fusion_ms,\n",
    "    per_class=per_class,\n",
    "    protocol={\"dataset\": DATASET, \"limit\": LIMIT, \"calib_fraction\": CALIB_FRACTION,\n",
    "              \"seed\": SEED, \"seeds\": SEEDS, \"n_images\": len(dataset)},\n",
    ")\n",
    "print(\"Сохранено:\", path.relative_to(ROOT))"
   ],
   "execution_count": null,
   "outputs": []
  }
 ],
 "nbformat": 4,
 "nbformat_minor": 5,
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "pygments_lexer": "ipython3"
  }
 }
}