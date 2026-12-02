"""Генерирует ноутбуки-пайплайны: по одному на каждый случай (набор моделей × метод ансамблирования),
ноутбук анализа ошибок на каждый набор моделей и сводный compare_all.ipynb.

    python make_pipelines.py                  # создать недостающие ноутбуки
    python make_pipelines.py --force          # перезаписать все (ручные правки пропадут!)
    python make_pipelines.py --sets yolov8n+ssd300 --methods wbf nms

Чтобы добавить случай: модель — в MODEL_ZOO, набор — в MODEL_SETS, метод — в METHODS.
Каждый ноутбук самодостаточен: весь пайплайн прописан в нём явно, общий код — в .py-модулях.
"""
from __future__ import annotations

import argparse
import json
import pprint
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# =============================================================================
# Модели (параметры адаптеров из detectors.py)
# =============================================================================
MODEL_ZOO: dict[str, dict] = {
    "yolov8n": dict(type="ultralytics", name="yolov8n", weights="yolov8n.pt",
                    conf_thr=0.001, nms_iou=0.7, imgsz=640),
    "ssd300": dict(type="torchvision", name="ssd300", arch="ssd300_vgg16",
                   conf_thr=0.001, model_kwargs={"detections_per_img": 300}),
    "retinanet": dict(type="torchvision", name="retinanet", arch="retinanet_resnet50_fpn_v2",
                      conf_thr=0.001, model_kwargs={"detections_per_img": 300}),
}

# =============================================================================
# Наборы моделей: пары, тройки, ...
# =============================================================================
MODEL_SETS: dict[str, list[str]] = {
    "yolov8n+ssd300": ["yolov8n", "ssd300"],
    "yolov8n+ssd300+retinanet": ["yolov8n", "ssd300", "retinanet"],
}

# =============================================================================
# Методы ансамблирования (fusion.py)
# =============================================================================
METHODS: dict[str, dict] = {
    "nms": dict(
        title="NMS по объединённому пулу",
        label="NMS",
        fusion_method="nms",
        params={"iou_thr": 0.5, "class_agnostic": False, "skip_score_thr": 0.0},
        weights=None,
        description=(
            "Предсказания всех моделей склеиваются в один пул, затем выполняется повторный NMS "
            "по каждому классу. Из пересекающихся боксов остаётся бокс с наибольшим score, "
            "координаты не усредняются. Базовая линия из постановки задачи."),
    ),
    "mean": dict(
        title="Среднее координат боксов",
        label="Mean",
        fusion_method="mean",
        params={"iou_thr": 0.55, "penalize_missing": True, "class_agnostic": False},
        weights=None,
        description=(
            "Боксы разных моделей, описывающие один объект (IoU ≥ iou_thr, один класс), "
            "группируются; итоговый бокс — арифметическое среднее их координат. Score — среднее "
            "лучших score моделей; при `penalize_missing=True` модель, не нашедшая объект, "
            "даёт 0, поэтому одиночные срабатывания штрафуются."),
    ),
    "wbf": dict(
        title="Weighted Boxes Fusion",
        label="WBF",
        fusion_method="weighted",
        params={"iou_thr": 0.55, "use_scores": True, "penalize_missing": True, "class_agnostic": False},
        weights=None,
        description=(
            "Как среднее координат, но каждый бокс входит в среднее с весом, равным его score "
            "(классический WBF). Все модели равноправны."),
    ),
    "wval": dict(
        title="Среднее с весами моделей по mAP на валидации",
        label="Weighted (val mAP)",
        fusion_method="weighted",
        params={"iou_thr": 0.55, "use_scores": False, "penalize_missing": True, "class_agnostic": False},
        weights="global",
        description=(
            "Координаты усредняются с весами моделей, пропорциональными их mAP50-95 на calib-выборке "
            "(у лучшей модели вес 1). Score объекта — взвешенное среднее score моделей. "
            "`use_scores=True` превращает метод во взвешенный WBF."),
    ),
    "wval_per_class": dict(
        title="Среднее с весами моделей по AP каждого класса на валидации",
        label="Weighted (val AP per class)",
        fusion_method="weighted",
        params={"iou_thr": 0.55, "use_scores": False, "penalize_missing": True, "class_agnostic": False},
        weights="per_class",
        description=(
            "Как предыдущий метод, но веса свои для каждого класса: модели больше доверяют на тех "
            "классах, где она точнее на calib. AP редких классов стягивается к общей mAP модели "
            "(`shrinkage`), иначе на COCO128 веса будут шумом."),
    ),
}

IOU_GRID = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]


# =============================================================================
# Сборка ноутбуков
# =============================================================================
def notebook(cells: list[tuple[str, str]]) -> dict:
    out = []
    for kind, src in cells:
        lines = [l + "\n" for l in src.strip("\n").split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        cell = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": lines}
        if kind != "md":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "pygments_lexer": "ipython3"}}}


def fmt(obj) -> str:
    return pprint.pformat(obj, width=92, sort_dicts=False)


def models_literal(names: list[str]) -> str:
    return "[\n" + "".join(f"    {fmt(MODEL_ZOO[n])},\n" for n in names) + "]"


SETUP = '''
import sys
from pathlib import Path

# Корень проекта — папка с общими модулями (ноутбук можно запускать из любой подпапки)
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "experiment.py").exists())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import viz
{imports}

viz.apply_style()
pd.set_option("display.precision", 4)
'''


def case_notebook(set_name: str, method_id: str) -> dict:
    m = METHODS[method_id]
    models = MODEL_SETS[set_name]
    case_id = f"{set_name}__{method_id}"
    weighted = m["weights"] is not None
    label = f"ensemble: {m['label']}"

    cells = [
        ("md", f"""
# {set_name} · {m['title']}

**Модели:** {", ".join(f"`{n}`" for n in models)}
**Метод:** `{m['fusion_method']}`{f" с весами `{m['weights']}`" if weighted else ""}

{m['description']}

**Пайплайн:** данные → инференс моделей → разбиение calib/test →
{"веса моделей по calib → " if weighted else ""}подбор `iou_thr` на calib → объединение на test →
сравнение с одиночными моделями → устойчивость к разбиению → разбор по классам → примеры → сохранение результата.

Модели, уже запущенные в других ноутбуках, берутся из общего кеша `runs/cache`.
"""),
        ("code", SETUP.format(imports="""from experiment import (dataset_summary, get_dataset, prediction_stats, run_models,
                        save_case_result, split_predictions, timed_fuse, tune_iou_thr)
from fusion import build_fusion
from metrics import (MODEL_PREFIX, compare_over_seeds, compute_weights, evaluate_detections,
                     per_class_table, results_table)""")),
        ("md", "## 0. Конфигурация случая"),
        ("code", f'''
CASE_ID = "{case_id}"
MODEL_SET = "{set_name}"
METHOD = "{method_id}"

USE_SYNTHETIC = False   # True — проверить пайплайн без нейросетей (синтетические данные и модели)
LIMIT = None            # например 16 — быстрый прогон на части изображений
CALIB_FRACTION = 0.5    # доля изображений для подбора весов и порогов; остальное — test
SEED = 0                # одинаковый во всех ноутбуках, чтобы случаи были сравнимы
SEEDS = [0, 1, 2, 3, 4] # разбиения для проверки устойчивости

CACHE_DIR = ROOT / "runs" / "cache"
RESULTS_DIR = ROOT / "runs" / ("results_synthetic" if USE_SYNTHETIC else "results")

MODELS = {models_literal(models)}

FUSION_METHOD = "{m['fusion_method']}"
FUSION_PARAMS = {fmt(m['params'])}
WEIGHTS_MODE = {fmt(m['weights'])}   # None | "global" | "per_class"
WEIGHTS_CFG = {"dict(metric='map', power=1.0, shrinkage=10)" if weighted else "None"}
ENSEMBLE_LABEL = "{label}"

TUNE_IOU = True         # подобрать iou_thr на calib (на test не подбираем — это была бы подгонка)
IOU_GRID = {IOU_GRID}
'''),
        ("md", "## 1. Данные"),
        ("code", '''
dataset = get_dataset(USE_SYNTHETIC, ROOT, LIMIT)
dataset_summary(dataset)
'''),
        ("md", "## 2. Инференс моделей"),
        ("code", '''
predictions, ms_per_image = run_models(MODELS, dataset, CACHE_DIR, USE_SYNTHETIC)
model_names = list(predictions)
colors = viz.assign_colors(model_names)
prediction_stats(predictions, ms_per_image)
'''),
        ("md", "## 3. Разбиение calib / test\n\nВ COCO128 train и val — одни и те же изображения, поэтому делим сами."),
        ("code", '''
split = split_predictions(predictions, dataset, CALIB_FRACTION, SEED)
print(f"calib: {len(split.calib_idx)} изобр., test: {len(split.test_idx)} изобр.")
'''),
    ]

    if weighted:
        cells += [
            ("md", "## 4. Веса моделей по calib"),
            ("code", '''
calib_results = {m: evaluate_detections(split.calib[m], split.gt_calib) for m in model_names}
all_weights = compute_weights(calib_results, **WEIGHTS_CFG)
weights = all_weights[WEIGHTS_MODE]

calib_table = results_table({f"{MODEL_PREFIX}{m}": r for m, r in calib_results.items()})
calib_table["вес (global)"] = [all_weights["global"].get(m) for m in model_names]
calib_table
'''),
        ]
        if m["weights"] == "per_class":
            cells += [("code", '''
# Веса по классам: классы, где модели расходятся сильнее всего (≥ 3 объектов в calib)
pcw = pd.DataFrame({m: weights.per_class[m] for m in model_names})
pcw["support (calib)"] = pd.Series(calib_results[model_names[0]].support)
pcw["разброс весов"] = pcw[model_names].max(axis=1) - pcw[model_names].min(axis=1)
pcw.index = [dataset.class_name(c) for c in pcw.index]
pcw[pcw["support (calib)"] >= 3].sort_values("разброс весов", ascending=False).head(12)
''')]
    else:
        cells += [
            ("md", "## 4. Веса моделей\n\nЭтот метод весов не использует: все модели равноправны."),
            ("code", "weights = None"),
        ]

    cells += [
        ("md", "## 5. Подбор порога IoU объединения на calib"),
        ("code", '''
if TUNE_IOU:
    best_iou, sweep = tune_iou_thr(FUSION_METHOD, FUSION_PARAMS, split.calib, split.gt_calib,
                                   IOU_GRID, weights)
    best_single_calib = max(evaluate_detections(split.calib[m], split.gt_calib).map for m in model_names)
    viz.plot_sweep({ENSEMBLE_LABEL: sweep}, baseline=best_single_calib,
                   title="mAP50-95 от iou_thr на calib")
    plt.show()
    FUSION_PARAMS["iou_thr"] = best_iou
print("Параметры объединения:", FUSION_PARAMS)
'''),
        ("md", "## 6. Объединение на test"),
        ("code", '''
fusion = build_fusion(FUSION_METHOD, **FUSION_PARAMS, **({"weights": weights} if weights else {}))
fused, fusion_ms = timed_fuse(fusion, split.test)
print(f"Объединение: {fusion_ms:.1f} мс/изобр.; в среднем {np.mean([len(f) for f in fused]):.1f} боксов/изобр.")
'''),
        ("md", "## 7. Оценка на test"),
        ("code", '''
results = {f"{MODEL_PREFIX}{m}": evaluate_detections(split.test[m], split.gt_test) for m in model_names}
results[ENSEMBLE_LABEL] = evaluate_detections(fused, split.gt_test)
table = results_table(results)
table
'''),
        ("code", '''
fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(table) + 1.6))
viz.plot_metric_bars(table, "mAP50-95", ax=axes[0])
viz.plot_metric_bars(table, "mAP50", ax=axes[1])
axes[1].set_yticklabels([])
plt.tight_layout()
plt.show()

size_cols = [c for c in ["mAP_s", "mAP_m", "mAP_l"] if c in table]
viz.plot_grouped_bars(table[size_cols].rename(index=lambda s: s.replace(MODEL_PREFIX, "")),
                      size_cols, title="mAP50-95 по размерам объектов (test)", ylabel="mAP50-95")
plt.show()
'''),
        ("md", """
## 8. Устойчивость к разбиению

На ~64 тестовых изображениях одна цифра ненадёжна. Весь протокол (веса по calib → оценка на test)
повторяется на нескольких разбиениях; `wins` — в скольких из них ансамбль обогнал лучшую модель.
"""),
        ("code", '''
spec = {"label": ENSEMBLE_LABEL, "method": FUSION_METHOD, "params": dict(FUSION_PARAMS),
        "weights": WEIGHTS_MODE}
seed_summary = compare_over_seeds(dataset, predictions, [spec], SEEDS, CALIB_FRACTION, WEIGHTS_CFG)
viz.plot_seed_summary(seed_summary)
plt.show()
seed_summary
'''),
        ("md", "## 9. По классам: где ансамбль лучше и хуже лучшей модели"),
        ("code", '''
best_model = table.loc[[f"{MODEL_PREFIX}{m}" for m in model_names], "mAP50-95"].idxmax()
per_class = per_class_table(results, dataset.names)
viz.plot_per_class_diff(per_class, ENSEMBLE_LABEL, best_model, min_support=3, top=25)
plt.show()
'''),
        ("md", "## 10. Пример"),
        ("code", '''
k = 0   # номер изображения в test
i = split.test_idx[k]
panels = [("GT", dataset.ground_truth[i])] + [(m, predictions[m][i]) for m in model_names] \\
         + [(ENSEMBLE_LABEL, fused[k])]
viz.show_detections(dataset.image_paths[i], panels, dataset.names, score_thr=0.3, ncols=2,
                    colors={ENSEMBLE_LABEL: viz.ENSEMBLE_COLOR})
plt.show()
'''),
        ("md", "## 11. Сохранение результата\n\nСводка по всем случаям — в `compare_all.ipynb`."),
        ("code", '''
path = save_case_result(
    RESULTS_DIR / f"{CASE_ID}.json", case_id=CASE_ID, model_set=MODEL_SET, method=METHOD,
    models=MODELS, fusion_method=FUSION_METHOD, fusion_params=FUSION_PARAMS,
    weights_mode=WEIGHTS_MODE, test_table=table, seed_summary=seed_summary,
    ensemble_label=ENSEMBLE_LABEL, ms_per_image=ms_per_image, fusion_ms=fusion_ms,
    per_class=per_class,
    protocol={"use_synthetic": USE_SYNTHETIC, "limit": LIMIT, "calib_fraction": CALIB_FRACTION,
              "seed": SEED, "seeds": SEEDS, "n_images": len(dataset)},
)
print("Сохранено:", path.relative_to(ROOT))
'''),
    ]
    return notebook(cells)


def analysis_notebook(set_name: str) -> dict:
    models = MODEL_SETS[set_name]
    cells = [
        ("md", f"""
# {set_name} · Анализ ошибок моделей

**Модели:** {", ".join(f"`{n}`" for n in models)}

Отвечает на вопросы, от которых зависит выбор метода объединения и будущей обучаемой надстройки:
* на каких классах и размерах объектов каждая модель сильнее;
* насколько модели **дополняют** друг друга — что находит только одна из них (потолок выигрыша ансамбля);
* отделяет ли **согласие моделей** верные срабатывания от ложных;
* сопоставимы ли скоры моделей (калибровка).

Анализ по умолчанию делается только на calib, чтобы выводы не подгонялись под test.
"""),
        ("code", SETUP.format(imports="""from experiment import dataset_summary, get_dataset, run_models, split_predictions
from metrics import (MODEL_PREFIX, coverage_summary, coverage_table, evaluate_detections,
                     per_class_table, prediction_table, results_table)""")),
        ("md", "## 0. Конфигурация"),
        ("code", f'''
MODEL_SET = "{set_name}"
USE_SYNTHETIC = False
LIMIT = None
CALIB_FRACTION, SEED = 0.5, 0
ANALYSIS_ON = "calib"   # "calib" | "all"
SCORE_THR = 0.3         # порог «модель нашла объект» для покрытия и согласия
CACHE_DIR = ROOT / "runs" / "cache"

MODELS = {models_literal(models)}
'''),
        ("md", "## 1. Данные и инференс"),
        ("code", '''
dataset = get_dataset(USE_SYNTHETIC, ROOT, LIMIT)
predictions, ms_per_image = run_models(MODELS, dataset, CACHE_DIR, USE_SYNTHETIC)
model_names = list(predictions)
colors = viz.assign_colors(model_names)

if ANALYSIS_ON == "calib":
    split = split_predictions(predictions, dataset, CALIB_FRACTION, SEED)
    preds, gts = split.calib, split.gt_calib
else:
    preds, gts = predictions, dataset.ground_truth
print(f"Анализ на {len(gts)} изображениях ({ANALYSIS_ON})")
'''),
        ("md", "## 2. Метрики по классам и размерам"),
        ("code", '''
results = {m: evaluate_detections(preds[m], gts) for m in model_names}
table = results_table({f"{MODEL_PREFIX}{m}": r for m, r in results.items()})
size_cols = [c for c in ["mAP_s", "mAP_m", "mAP_l"] if c in table]
viz.plot_grouped_bars(table[size_cols].rename(index=lambda s: s.replace(MODEL_PREFIX, "")),
                      size_cols, title="mAP50-95 по размерам объектов", ylabel="mAP50-95")
plt.show()
table
'''),
        ("code", '''
per_class = per_class_table(results, dataset.names)
for a_i, a in enumerate(model_names):
    for b in model_names[a_i + 1:]:
        viz.plot_per_class_diff(per_class, a, b, min_support=3, top=20)
        plt.show()
        ok = per_class[per_class["support"] >= 3]
        print(f"{b} лучше {a} на {(ok[b] > ok[a]).sum()} из {len(ok)} классов (support ≥ 3)")
'''),
        ("md", """
## 3. Покрытие: кто находит объекты

Объект найден моделью, если у неё есть бокс того же класса с IoU ≥ 0.5 и score ≥ `SCORE_THR`.
**Oracle recall** — доля объектов, найденных хотя бы одной моделью: верхняя граница recall ансамбля.
"""),
        ("code", '''
cov = coverage_table(preds, gts, iou_thr=0.5, score_thr=SCORE_THR)
summary = pd.concat([coverage_summary(cov),
                     coverage_summary(cov, by="size").reindex(["small", "medium", "large"]).dropna()])
viz.plot_coverage(summary, model_names, title=f"Кто находит GT-объекты (score ≥ {SCORE_THR}, IoU ≥ 0.5)")
plt.show()
summary
'''),
        ("code", '''
# Классы, где модели чаще всего находят то, что пропускают остальные
by_cls = coverage_summary(cov, by="label")
by_cls.index = [dataset.class_name(c) for c in by_cls.index]
only_cols = [f"only {m}" for m in model_names]
by_cls[by_cls["objects"] >= 5].sort_values(only_cols[-1], ascending=False)[["objects", *only_cols, "oracle recall"]].head(10)
'''),
        ("md", """
## 4. Согласие моделей

Для каждого предсказания со score ≥ `SCORE_THR`: верное ли оно и подтверждено ли хотя бы одной другой
моделью (бокс того же класса с IoU ≥ 0.55). Если подтверждённые заметно точнее — штраф за одиночные
боксы (`penalize_missing`) оправдан.
"""),
        ("code", '''
pt = prediction_table(preds, gts, score_thr=SCORE_THR)
prec = pt.groupby(["model", "confirmed"])["is_tp"].mean().unstack().reindex(model_names)
prec.columns = ["подтверждено" if c else "не подтверждено" for c in prec.columns]
viz.plot_grouped_bars(prec.T, model_names, title="Доля верных предсказаний: согласие моделей",
                      ylabel="доля верных", colors={c: viz.color_for(c) for c in prec.columns})
plt.show()

agree = pt.groupby("model").agg(предсказаний=("is_tp", "size"), подтверждено=("confirmed", "mean"))
agree["доля TP без подтверждения"] = [(~pt[(pt.model == m) & pt.is_tp]["confirmed"]).mean()
                                      for m in agree.index]
agree.reindex(model_names)
'''),
        ("md", """
## 5. Калибровка скоров

Доля верных предсказаний в зависимости от score. Если при одинаковом score точность моделей сильно
различается, скоры стоит откалибровать до объединения.
"""),
        ("code", '''
pt_all = prediction_table(preds, gts, score_thr=0.05)
bins = np.linspace(0.05, 1.0, 11)
curves = {}
for m in model_names:
    d = pt_all[pt_all.model == m]
    g = d.groupby(pd.cut(d.score, bins), observed=True)["is_tp"].agg(["mean", "size"])
    g = g[g["size"] >= 10]
    curves[m] = pd.DataFrame({"score": [iv.mid for iv in g.index], "доля верных": g["mean"].values})
ax = viz.plot_sweep(curves, x="score", y="доля верных", title="Калибровка: доля верных от score")
ax.plot([0, 1], [0, 1], color=viz.NEUTRAL, linestyle=":", linewidth=1)
plt.show()
'''),
        ("md", """
## Выводы

* **Oracle recall ≫ recall лучшей модели** — модели дополняют друг друга, ансамбль имеет смысл.
* **Сильные стороны устойчиво различаются по классам** — кандидат метод `wval_per_class`.
* **Подтверждённые предсказания заметно точнее** — работает штраф за одиночные боксы (Mean / WBF).
* **Скоры плохо откалиброваны** — сначала калибровка, потом объединение.
"""),
    ]
    return notebook(cells)


def compare_notebook() -> dict:
    cells = [
        ("md", """
# Сводка по всем случаям

Читает результаты, сохранённые ноутбуками `pipelines/<набор>/<метод>.ipynb`, и сравнивает
наборы моделей и методы ансамблирования. Сравнивать можно только случаи с одинаковым протоколом
(seed, доля calib, число изображений) — это проверяется ниже.
"""),
        ("code", SETUP.format(imports="from experiment import load_case_results\nfrom metrics import MODEL_PREFIX")),
        ("code", '''
USE_SYNTHETIC = False
RESULTS_DIR = ROOT / "runs" / ("results_synthetic" if USE_SYNTHETIC else "results")

summary, raw = load_case_results(RESULTS_DIR)
if summary.empty:
    raise SystemExit(f"В {RESULTS_DIR} нет результатов: сначала запустите ноутбуки в pipelines/")
print(f"Случаев: {len(summary)}; наборов моделей: {summary['model_set'].nunique()}")
'''),
        ("code", '''
# Проверка, что все случаи посчитаны по одному протоколу
proto_cols = [c for c in summary.columns if c.startswith("protocol.") and c != "protocol.seeds"]
mixed = [c for c in proto_cols if summary[c].astype(str).nunique() > 1]
print("Протокол одинаковый" if not mixed else f"ВНИМАНИЕ: различается {mixed} — сравнение некорректно")
'''),
        ("md", "## Итоговая таблица (test, SEED из конфигурации)"),
        ("code", '''
cols = ["model_set", "method", "mAP50-95", "mAP50", "Δ vs best model", "best model",
        "seeds mean", "seeds std", "seeds Δ mean", "wins", "iou_thr", "мс/изобр. (модели + fusion)"]
summary[cols]
'''),
        ("code", '''
# mAP50-95 по методам для каждого набора моделей
pivot = summary.pivot_table(index="method", columns="model_set", values="mAP50-95")
pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]   # лучшие методы слева
viz.assign_colors(list(pivot.index))
ax = viz.plot_grouped_bars(pivot, list(pivot.columns), title="mAP50-95 на test по наборам моделей",
                           ylabel="mAP50-95")
best_single = summary.groupby("model_set")["best model mAP50-95"].first().reindex(pivot.columns)
for x, v in enumerate(best_single.values):
    ax.hlines(v, x - 0.42, x + 0.42, color=viz.TEXT_2, linestyle="--", linewidth=1)
ax.set_ylim(0, pivot.values.max() * 1.15)
plt.show()
print("Пунктир — лучшая одиночная модель набора:", best_single.round(4).to_dict())
'''),
        ("md", "## Устойчивость: среднее по разбиениям и число побед над лучшей моделью"),
        ("code", '''
seeds = summary.pivot_table(index="method", columns="model_set", values="seeds Δ mean")
wins = summary.pivot_table(index="method", columns="model_set", values="wins", aggfunc="first")
display(seeds.style.format("{:+.4f}").set_caption("Средний Δ mAP50-95 к лучшей модели"))
display(wins.style.set_caption("Победы над лучшей моделью"))
'''),
        ("md", "## Качество и стоимость"),
        ("code", '''
baselines = {}
for r in raw:
    for k, v in r["test"].items():
        if k.startswith(MODEL_PREFIX):
            name = k[len(MODEL_PREFIX):]
            baselines[name] = (r["ms_per_image"][name], v["mAP50-95"])
viz.assign_colors(list(summary["model_set"].unique()))
viz.plot_cost_vs_quality(summary.reset_index(), baselines=baselines)
plt.show()
'''),
        ("md", """
## Выводы

* Лучший метод для каждого набора и выигрыш над лучшей одиночной моделью — в итоговой таблице.
* Выигрыш, который держится на всех разбиениях (`wins` = 5/5), надёжнее одной цифры на test.
* Третья модель оправдана, если прирост качества стоит дополнительного времени инференса (график выше).
"""),
    ]
    return notebook(cells)


def write(path: Path, nb: dict, force: bool) -> bool:
    if path.exists() and not force:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="*", default=list(MODEL_SETS), help="наборы моделей")
    ap.add_argument("--methods", nargs="*", default=list(METHODS), help="методы ансамблирования")
    ap.add_argument("--force", action="store_true", help="перезаписать существующие ноутбуки")
    ap.add_argument("--out", default=str(ROOT), help="корень проекта")
    args = ap.parse_args()

    out = Path(args.out)
    created = skipped = 0
    unknown = [s for s in args.sets if s not in MODEL_SETS] + [m for m in args.methods if m not in METHODS]
    if unknown:
        raise SystemExit(f"Неизвестные наборы/методы: {unknown}")
    for s in args.sets:
        jobs = [(out / "pipelines" / s / "00_analysis.ipynb", analysis_notebook(s))]
        for mid in args.methods:
            i = list(METHODS).index(mid) + 1   # номер закреплён за методом
            jobs.append((out / "pipelines" / s / f"{i:02d}_{mid}.ipynb", case_notebook(s, mid)))
        for path, nb in jobs:
            ok = write(path, nb, args.force)
            created += ok
            skipped += not ok
    ok = write(out / "compare_all.ipynb", compare_notebook(), args.force)
    created += ok
    skipped += not ok
    print(f"Создано ноутбуков: {created}, пропущено существующих: {skipped} (--force для перезаписи)")


if __name__ == "__main__":
    main()
