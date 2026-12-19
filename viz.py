"""Визуализация для ноутбуков: боксы на изображениях и графики сравнения методов.

Цвет закреплён за сущностью (моделью / группой методов), а не за порядком:
одна и та же модель имеет один цвет на всех графиках.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from det_core import Detections

# Категориальная палитра в фиксированном порядке (проверена на различимость при дальтонизме).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GT_COLOR = "#191919"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#bdbdbd"
DIVERGING = ("#257de0", "#ec4647")  # «лучше A» / «лучше B»

ENSEMBLE_COLOR = PALETTE[2]  # зарезервирован за группой «ансамбль» / «все модели»
_ENTITY_PALETTE = [c for c in PALETTE if c != ENSEMBLE_COLOR]
_entity_colors: dict[str, str] = {}


def color_for(entity: str) -> str:
    """Постоянный цвет сущности: первый запрошенный -> слот 1, второй -> слот 2 и т.д.
    Вызовите assign_colors(model_names) в начале ноутбука, чтобы модели получили первые слоты."""
    if entity not in _entity_colors:
        if len(_entity_colors) >= len(_ENTITY_PALETTE):
            return NEUTRAL  # лишняя сущность не получает сгенерированный цвет
        _entity_colors[entity] = _ENTITY_PALETTE[len(_entity_colors)]
    return _entity_colors[entity]


def reset_colors() -> None:
    """Сбросить закрепление цветов (например, перед графиком с другими сущностями)."""
    _entity_colors.clear()


def assign_colors(entities: Sequence[str]) -> dict[str, str]:
    return {e: color_for(e) for e in entities}


def _legend_top(ax, handles=None, ncols: Optional[int] = None, fontsize: int = 8) -> None:
    """Легенда в одну строку над областью графика (не перекрывает данные)."""
    if handles is None:
        handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles, ncols=ncols or len(handles), loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=fontsize, handlelength=1.6, columnspacing=1.2)


def _model_vs_ensemble_handles(names: Sequence[str]):
    from matplotlib.patches import Patch

    return [Patch(color=color_for(n), label=n) for n in names] + \
           [Patch(color=ENSEMBLE_COLOR, label="ансамбль")]


def apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
        "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7,
    })


# =============================================================================
# Боксы на изображении
# =============================================================================
def show_detections(image_path, panels: Sequence[tuple[str, Detections]],
                    names: Optional[Mapping[int, str]] = None, score_thr: float = 0.3,
                    max_boxes: int = 30, ncols: Optional[int] = None, panel_size: float = 4.5,
                    colors: Optional[Mapping[str, str]] = None):
    """Несколько панелей с одним изображением: [('GT', gt), ('yolov8n', pred), ...].
    Панель 'GT' рисуется тёмным цветом, остальные — цветом своей модели/метода."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    img = np.asarray(Image.open(image_path).convert("RGB"))
    ncols = ncols or len(panels)
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows * 0.8),
                             squeeze=False)
    for ax, (title, det) in zip(axes.flat, panels):
        is_gt = title.lower() == "gt"
        color = GT_COLOR if is_gt else (colors or {}).get(title, color_for(title))
        d = det if is_gt else det.filter_score(score_thr)
        d = d.sorted(max_boxes)
        ax.imshow(img)
        ax.grid(False)
        ax.set_xticks([]), ax.set_yticks([])
        for b, s, c in zip(d.boxes, d.scores, d.labels):
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   edgecolor=color, linewidth=1.8))
            txt = (names or {}).get(int(c), str(int(c))) + ("" if is_gt else f" {s:.2f}")
            ax.text(b[0], b[1], txt, fontsize=7, color=TEXT, va="bottom",
                    bbox=dict(facecolor="white", edgecolor=color, linewidth=1, pad=1.2, alpha=0.9))
        suffix = "" if is_gt else f"  (score ≥ {score_thr})"
        ax.set_title(f"{title}: {len(d)} бокс(ов){suffix}", fontsize=9)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# =============================================================================
# Графики сравнения
# =============================================================================
def plot_metric_bars(table, metric: str = "mAP50-95", model_prefix: str = "[model] ",
                     ax=None, title: Optional[str] = None):
    """Горизонтальные столбцы метрики. Одиночные модели — цветом своей модели,
    методы ансамбля — общим цветом ансамбля; пунктир — лучшая одиночная модель."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    vals = table[metric].astype(float)
    is_model = np.array([str(i).startswith(model_prefix) for i in vals.index])
    bar_colors = [color_for(str(i)[len(model_prefix):]) if im else ENSEMBLE_COLOR
                  for i, im in zip(vals.index, is_model)]
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.42 * len(vals) + 1.2))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals.values, height=0.62, color=bar_colors, edgecolor="white", linewidth=2)
    ax.set_yticks(y, [str(i).replace(model_prefix, "") for i in vals.index])
    ax.grid(axis="y", visible=False)
    span = vals.max() - min(vals.min(), 0)
    for yi, v in zip(y, vals.values):
        ax.text(v + span * 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    if is_model.any():
        best = vals[is_model].max()
        ax.axvline(best, color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_xlim(0, vals.max() * 1.12)
    ax.set_xlabel(metric)
    _legend_top(ax, _model_vs_ensemble_handles([str(i)[len(model_prefix):] for i in vals.index[is_model]]))
    ax.set_title(title or f"{metric} на тестовой выборке", pad=26)
    return ax


def plot_grouped_bars(table, columns: Sequence[str], ax=None, title: str = "",
                      ylabel: str = "", colors: Optional[Mapping[str, str]] = None):
    """Группы по столбцам (например mAP_s/m/l), внутри — строки таблицы (модели)."""
    import matplotlib.pyplot as plt

    rows = list(table.index)
    colors = colors or assign_colors([str(r) for r in rows])
    if ax is None:
        width = min(15.0, max(6.0, 0.32 * len(rows) * len(columns) + 2.5))
        _, ax = plt.subplots(figsize=(width, 3.8))
    x = np.arange(len(columns))
    w = 0.8 / len(rows)
    for i, r in enumerate(rows):
        vals = table.loc[r, list(columns)].astype(float).values
        ax.bar(x + (i - (len(rows) - 1) / 2) * w, vals, width=w, label=str(r),
               color=colors[str(r)], edgecolor="white", linewidth=2)
    long_labels = len(columns) > 3 and max(len(str(c)) for c in columns) > 12
    ax.set_xticks(x, columns, rotation=20 if long_labels else 0, ha="right" if long_labels else "center")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    _legend_top(ax, ncols=min(len(rows), 6))
    ax.set_title(title, pad=26 if len(rows) <= 6 else 40)
    return ax


def plot_per_class_diff(per_class, col_a: str, col_b: str, min_support: int = 3,
                        top: int = 25, ax=None, label_col: str = "class"):
    """Разница AP (col_a − col_b) по классам: синие — лучше col_a, красные — лучше col_b."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    df = per_class[per_class["support"] >= min_support].copy()
    df["diff"] = df[col_a] - df[col_b]
    df = df.reindex(df["diff"].abs().sort_values(ascending=False).index)[:top]
    df = df.sort_values("diff")
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.3 * len(df) + 1.4))
    y = np.arange(len(df))
    ax.barh(y, df["diff"], height=0.65, color=np.where(df["diff"] >= 0, *DIVERGING),
            edgecolor="white", linewidth=1.5)
    labels = df[label_col] if label_col in df else df.index.astype(str)
    ax.set_yticks(y, [f"{l} (n={int(n)})" for l, n in zip(labels, df["support"])], fontsize=8)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"AP({col_a}) − AP({col_b})")
    _legend_top(ax, [Patch(color=DIVERGING[0], label=f"лучше {col_a}"),
                     Patch(color=DIVERGING[1], label=f"лучше {col_b}")])
    ax.set_title(f"Классы с наибольшей разницей AP (support ≥ {min_support})", pad=26)
    return ax


def plot_sweep(curves: Mapping[str, "object"], x: str = "iou_thr", y: str = "mAP50-95",
               ax=None, title: str = "", baseline: Optional[float] = None,
               baseline_label: str = "лучшая модель"):
    """Линии y(x) для нескольких методов: curves = {label: DataFrame}."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.6))
    for label, df in curves.items():
        c = color_for(label)
        ax.plot(df[x], df[y], marker="o", color=c, label=label,
                markeredgecolor="white", markeredgewidth=2)
    if baseline is not None:
        ax.axhline(baseline, color=TEXT_2, linestyle="--", linewidth=1, label=baseline_label)
    ax.set_xlabel(x), ax.set_ylabel(y)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax.set_title(title or f"{y} в зависимости от {x}")
    return ax


def plot_seed_summary(agg, ax=None, model_prefix: str = "[model] ", metric_label: str = "mAP50-95"):
    """Среднее ± std по нескольким разбиениям calib/test."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.42 * len(agg) + 1.2))
    y = np.arange(len(agg))[::-1]
    is_model = np.array([str(i).startswith(model_prefix) for i in agg.index])
    for yi, (m, s, im) in zip(y, zip(agg["mean"], agg["std"].fillna(0), is_model)):
        c = color_for(str(agg.index[len(agg) - 1 - yi])[len(model_prefix):]) if im else ENSEMBLE_COLOR
        ax.errorbar(m, yi, xerr=s, fmt="o", color=c, ecolor=c, capsize=3, markersize=7,
                    markeredgecolor="white", markeredgewidth=2)
    ax.set_yticks(y, [str(i).replace(model_prefix, "") for i in agg.index])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"{metric_label}, среднее ± std")
    _legend_top(ax, _model_vs_ensemble_handles(
        [str(i)[len(model_prefix):] for i, im in zip(agg.index, is_model) if im]))
    ax.set_title("Устойчивость к разбиению calib/test", pad=26)
    return ax


def plot_coverage(summary, models: Sequence[str], ax=None, title: str = ""):
    """Сложенные доли GT-объектов: найдены всеми / только одной моделью / никем."""
    import matplotlib.pyplot as plt

    parts = ["all models"] + [f"only {m}" for m in models] + ["none"]
    names = {"all models": "все модели", "none": "никто"}
    colors = {"all models": ENSEMBLE_COLOR, "none": NEUTRAL}
    colors.update({f"only {m}": color_for(m) for m in models})
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.5 * len(summary) + 1.4))
    y = np.arange(len(summary))[::-1]
    left = np.zeros(len(summary))
    for p in parts:
        v = summary[p].astype(float).values
        ax.barh(y, v, left=left, height=0.6, color=colors[p], edgecolor="white", linewidth=2,
                label=names.get(p, p.replace("only ", "только ")))
        for yi, l, vi in zip(y, left, v):
            if vi >= 0.06:
                ax.text(l + vi / 2, yi, f"{vi:.0%}", ha="center", va="center", fontsize=8,
                        color=TEXT, bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.8))
        left += v
    ax.set_yticks(y, [f"{i} (n={int(n)})" for i, n in zip(summary.index, summary["objects"])])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    _legend_top(ax)
    ax.set_title(title or "Кто находит GT-объекты", pad=26)
    return ax


def _spread(values: Sequence[float], min_gap: float) -> list[float]:
    """Разносит подписи по вертикали, чтобы соседние не перекрывались."""
    order = np.argsort(values)
    pos = np.asarray(values, dtype=float)[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def plot_cost_vs_quality(summary, x: str = "мс/изобр. (модели + fusion)", y: str = "mAP50-95",
                         group: str = "model_set", label: str = "method", ax=None,
                         baselines: Optional[Mapping[str, tuple[float, float]]] = None):
    """Точки случаев: время на изображение против качества; цвет — набор моделей.
    baselines = {имя модели: (мс/изобр., mAP)} — одиночные модели для сравнения."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.8))
    for g, d in summary.groupby(group, sort=False):
        c = color_for(str(g))
        ax.scatter(d[x], d[y], s=60, color=c, edgecolor="white", linewidth=2, label=str(g), zorder=3)
        best = d[y].idxmax()
        ax.annotate(str(d.loc[best, label]), (d.loc[best, x], d.loc[best, y]), fontsize=8,
                    color=TEXT, xytext=(6, 4), textcoords="offset points")
    if baselines:
        names = list(baselines)
        bx = np.array([baselines[n][0] for n in names], dtype=float)
        by = np.array([baselines[n][1] for n in names], dtype=float)
        ax.scatter(bx, by, s=55, marker="D", color=NEUTRAL, edgecolor="white", linewidth=2,
                   zorder=3, label="одиночные модели")
        all_y = np.concatenate([summary[y].astype(float).values, by])
        gap = 0.045 * (all_y.max() - all_y.min() or 1.0)
        x_text = bx.max() + 0.06 * (max(summary[x].max(), bx.max()) - min(summary[x].min(), bx.min()) or 1.0)
        for n, xi, yi, yt in zip(names, bx, by, _spread(by, gap)):
            ax.annotate(n, (xi, yi), xytext=(x_text, yt), fontsize=8, color=TEXT_2, va="center",
                        arrowprops=dict(arrowstyle="-", color=NEUTRAL, linewidth=0.8))
    ax.set_xlabel(x), ax.set_ylabel(y)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, title="набор моделей",
              title_fontsize=8, alignment="left")
    ax.set_title("Качество и время на изображение (подписан лучший метод набора)")
    return ax


def plot_reliability(before: Mapping[str, "object"], after: Mapping[str, "object"], ax=None,
                     x: str = "score", y: str = "доля верных", title: str = "Калибровка скоров"):
    """Кривые калибровки до (пунктир) и после (сплошная) калибровки; цвет — модель."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, linestyle=":", linewidth=1)
    for name in after:
        c = color_for(name)
        if name in before:
            b = before[name]
            ax.plot(b[x], b[y], color=c, linestyle="--", linewidth=1.5, marker="o", markersize=5,
                    markerfacecolor="white")
        a = after[name]
        ax.plot(a[x], a[y], color=c, marker="o", markeredgecolor="white", markeredgewidth=2, label=name)
    handles = [Line2D([], [], color=color_for(n), marker="o", label=n) for n in after]
    handles += [Line2D([], [], color=TEXT_2, linestyle="--", label="до калибровки"),
                Line2D([], [], color=TEXT_2, label="после калибровки"),
                Line2D([], [], color=NEUTRAL, linestyle=":", label="идеальная калибровка")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel(x), ax.set_ylabel(y)
    ax.set_title(title)
    return ax


def plot_importance(importance, ax=None, title: str = "Важность групп признаков",
                    xlabel: str = "падение AP при перемешивании группы"):
    """Горизонтальные столбцы важности (Series: название -> значение), по убыванию сверху вниз."""
    import matplotlib.pyplot as plt

    imp = importance.sort_values()
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.45 * len(imp) + 1.2))
    y = np.arange(len(imp))
    ax.barh(y, imp.values, height=0.6, color=ENSEMBLE_COLOR, edgecolor="white", linewidth=2)
    ax.set_yticks(y, imp.index)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.grid(axis="y", visible=False)
    span = max(abs(imp.values).max(), 1e-9)
    for yi, v in zip(y, imp.values):
        ax.text(v + span * 0.01 if v >= 0 else v - span * 0.01, yi, f"{v:.4f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
    ax.set_xlim(min(0, imp.min()) - span * 0.15, imp.max() + span * 0.2)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return ax
