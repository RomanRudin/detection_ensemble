# Ансамбли детекторов на COCO128

Каждый ноутбук — полный пайплайн одного случая: **конкретный набор моделей × конкретный метод
ансамблирования**. Общий код вынесен в `.py`-модули.

## Структура

```
pipelines/
  yolov8n+ssd300/                    пара из задания
    00_analysis.ipynb                анализ ошибок моделей набора
    01_nms.ipynb                     склейка пулов + повторный NMS (базовая линия)
    02_mean.ipynb                    среднее координат
    03_wbf.ipynb                     Weighted Boxes Fusion (веса = score)
    04_wval.ipynb                    среднее с весами моделей по mAP на валидации
    05_wval_per_class.ipynb          то же, веса по AP каждого класса
  yolov8n+ssd300+retinanet/          тройка — те же 6 ноутбуков
compare_all.ipynb                    сводка по всем случаям: таблица, устойчивость, качество/время

det_core.py      Detections, IoU, NMS, перевод классов COCO-91 → COCO-80
data_utils.py    загрузка COCO128 / YOLO-датасетов, разбиение, синтетический датасет
detectors.py     адаптеры моделей (ultralytics, torchvision, synthetic), общий кеш предсказаний
fusion.py        методы объединения nms / mean / weighted, веса моделей ModelWeights
metrics.py       mAP в стиле COCO + таблицы, перебор seed и порогов, покрытие, согласие моделей
experiment.py    шаги пайплайна: данные, запуск моделей, calib/test, подбор порога, сохранение и сводка
viz.py           графики
make_pipelines.py  генератор ноутбуков (наборы моделей и методы задаются в нём)
tests/           pytest
```

## Что делает ноутбук случая

0. конфигурация: модели, метод и его параметры, протокол;
1. данные (COCO128 скачивается автоматически);
2. инференс моделей — общий кеш `runs/cache`, каждая модель запускается один раз на весь проект;
3. разбиение calib / test (в COCO128 train и val совпадают);
4. веса моделей по calib (только у взвешенных методов);
5. подбор `iou_thr` объединения на calib;
6. объединение на test (с замером времени);
7. сравнение с одиночными моделями на test, в т.ч. по размерам объектов;
8. устойчивость: весь протокол на 5 разбиениях;
9. AP по классам: где ансамбль лучше/хуже лучшей модели;
10. пример изображения;
11. сохранение результата в `runs/results/<случай>.json` для `compare_all.ipynb`.

## Запуск

```bash
pip install -r requirements.txt
jupyter lab
```

Ноутбуки случаев независимы, порядок любой. `compare_all.ipynb` — после них.
RetinaNet на CPU медленная (~1–2 с/изобр.), для первого знакомства хватит пары.

**Проверка без нейросетей:** `USE_SYNTHETIC = True` в конфигурации ноутбука — синтетический датасет
и «модели» с заданными слабостями. Результаты пишутся отдельно, в `runs/results_synthetic`.

## Новые случаи

В `make_pipelines.py`:

```python
MODEL_ZOO["fasterrcnn"] = dict(type="torchvision", name="fasterrcnn",
                               arch="fasterrcnn_resnet50_fpn_v2", conf_thr=0.001)
MODEL_SETS["yolov8n+fasterrcnn"] = ["yolov8n", "fasterrcnn"]
METHODS["wbf_wval"] = dict(title="WBF с весами моделей", label="WBF (val mAP)",
                           fusion_method="weighted", weights="global",
                           params={"iou_thr": 0.55, "use_scores": True, "penalize_missing": True},
                           description="...")
```

```bash
python make_pipelines.py            # создаёт только недостающие ноутбуки
python make_pipelines.py --force    # перезаписывает все (ручные правки пропадут)
```

Новый тип модели — наследник `BaseDetector` в `detectors.py`; новый алгоритм объединения —
наследник `BaseFusion` в `fusion.py` (обучаемый — через `fit()` на calib).

## Тесты

```bash
python -m pytest -q
```

Подсчёт mAP повторяет логику pycocotools, но площадь GT считается по боксу; с `yolo val` числа
могут расходиться на ~0.5–1 п. Для сравнения случаев между собой это не важно.
