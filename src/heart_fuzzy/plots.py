"""Rapor grafikleri. Metrik hesaplamaz; results.json içeriğini ve modelleri çizer."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .data import FEATURE_LABELS, FEATURE_NAMES
from .fis import MamdaniFIS
from .membership import memberships
from .optimize import fis_from_tuned
from .rules import TERMS

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MODELS = {"logreg_tuned": ("Lojistik regresyon (ayarlı eşik)", BLUE),
          "fis_opt": ("Optimize FIS", ORANGE)}


def membership_figure(results, cfg):
    """Elle kurulmuş (kesikli) ve optimize (düz) üyelik fonksiyonları."""
    hand, tuned = MamdaniFIS.from_config(cfg), fis_from_tuned(cfg, results["holdout_tuned"])
    fig = _figure(15, 3.9)
    axes = fig.subplots(1, len(FEATURE_NAMES), sharey=True)
    for ax, name in zip(axes, FEATURE_NAMES):
        limits = [(p.low, p.high) for p in (hand.params[name], tuned.params[name])]
        low, high = min(p[0] for p in limits), max(p[1] for p in limits)
        x = np.linspace(max(0, low - 0.35 * (high - low)), high + 0.35 * (high - low), 400)
        for fis, style, width in ((hand, (0, (4, 2.5)), 1.3), (tuned, "-", 2)):
            for degrees, color in zip(memberships(x, fis.params[name]), (BLUE, AQUA, ORANGE)):
                ax.plot(x, degrees, color=color, linestyle=style, linewidth=width)
        _style(ax, _title(name), FEATURE_LABELS[name][1])
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(0, 1.04)
    axes[0].set_ylabel("Üyelik derecesi", color=MUTED)
    handles = [Line2D([], [], color=c, linewidth=2, label=t) for t, c in zip(TERMS, (BLUE, AQUA, ORANGE))]
    handles += [Line2D([], [], color=MUTED, linestyle=(0, (4, 2.5)), linewidth=1.3, label="elle kurulmuş"),
                Line2D([], [], color=MUTED, linewidth=2, label="optimize (70/30 eğitim verisi)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, labelcolor=INK)
    return fig


def roc_figure(results, cfg):
    """Kat dışı skorlarla ortalama ROC; noktalar modellerin seçtiği eşiklerdeki CV ortalamasıdır."""
    curves = results["curves"]
    fig = _figure(6.4, 5.8)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(0.80, 0.75, "rastgele tahmin", color=MUTED, fontsize=9, ha="left", va="top")
    for name, (label, color) in MODELS.items():
        cv = results["cv"][name]
        ax.plot(curves["roc_false_alarm_rates"], curves["models"][name]["roc"], color=color,
                linewidth=2, label=f"{label}, AUC {_tr(cv['auc']['mean'], 3)}")
        x, y = cv["false_alarm_rate"]["mean"], cv["recall"]["mean"]
        ax.plot(x, y, "o", color=color, markersize=11, markeredgecolor="white", markeredgewidth=2, zorder=5)
        ax.annotate(f"seçilen eşik ort. {_tr(np.mean(results['cv_thresholds'][name]), 1)}", (x, y),
                    xytext=(12, -14), textcoords="offset points", color=INK, fontsize=9)
    _style(ax, "ROC eğrisi (5x5 CV, kat dışı skorlar)", "Yanlış alarm oranı")
    ax.set_ylabel("Recall", color=MUTED)
    ax.set(xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)
    return fig


def threshold_figure(results, cfg):
    """Eşik yükseldikçe recall ve yanlış alarm oranı birlikte düşer."""
    curves = results["curves"]
    fig = _figure(11, 4.6)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (name, (label, color)) in zip(axes, MODELS.items()):
        model = curves["models"][name]
        ax.plot(curves["thresholds"], model["recall"], color=color, linewidth=2, label="recall")
        ax.plot(curves["thresholds"], model["false_alarm_rate"], color=color, linewidth=2,
                linestyle=(0, (2, 1.5)), label="yanlış alarm oranı")
        chosen = float(np.mean(results["cv_thresholds"][name]))
        ax.axvline(chosen, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.text(chosen + 0.8, 1.0, f"seçilen eşik ort. {_tr(chosen, 1)}", color=MUTED, fontsize=9, va="top")
        _style(ax, label, "Eşik (skor bu değere ulaşırsa hasta riskli sayılır)")
        ax.set(xlim=(curves["thresholds"][0], curves["thresholds"][-1]), ylim=(0, 1.04))
        ax.legend(loc="lower left", frameon=False, labelcolor=INK)
    axes[0].set_ylabel("Oran", color=MUTED)
    return fig


def surface_figure(results, cfg):
    """Optimize FIS'in kalp hızı x ST depresyonu yüzeyi; diğer girdiler medyanda."""
    fis = fis_from_tuned(cfg, results["holdout_tuned"])
    medians = results["data"]["medians"]
    heart_rate, st = np.meshgrid(np.linspace(80, 200, 121), np.linspace(0, 5, 101))
    X = np.tile([medians[name] for name in FEATURE_NAMES], (heart_rate.size, 1))
    X[:, FEATURE_NAMES.index("thalach")] = heart_rate.ravel()
    X[:, FEATURE_NAMES.index("oldpeak")] = st.ravel()
    scores = fis.score(X).reshape(heart_rate.shape)

    fig = _figure(7.4, 5.4)
    ax = fig.subplots()
    filled = ax.contourf(heart_rate, st, scores, levels=np.arange(0, 101, 10), cmap="Blues")
    line = ax.contour(heart_rate, st, scores, levels=[fis.threshold], colors=INK, linewidths=1.5)
    ax.clabel(line, fmt=lambda value: f"eşik {_tr(value, 1)}", fontsize=9)
    bar = fig.colorbar(filled, ax=ax, label="Risk skoru (0-100)")
    bar.outline.set_visible(False)
    others = ", ".join(f"{FEATURE_LABELS[n][0]} {medians[n]:g}" for n in ("age", "trestbps", "chol"))
    _style(ax, f"Kural yüzeyi, optimize FIS ({others})", _axis("thalach"))
    ax.set_ylabel(_axis("oldpeak"), color=MUTED)
    ax.grid(False)
    return fig


FIGURES = {"uyelik_fonksiyonlari": membership_figure, "roc": roc_figure,
           "esik": threshold_figure, "kural_yuzeyi": surface_figure}


def save_all(results, cfg, out_dir):
    """Dört grafiği PNG olarak yazar ve dosya yollarını döndürür."""
    paths = []
    for name, draw in FIGURES.items():
        path = Path(out_dir) / f"{name}.png"
        draw(results, cfg).savefig(path, dpi=160, facecolor="white")
        paths.append(path)
    return paths


def _figure(width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _style(ax, title, xlabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines:
        ax.spines[side].set_visible(side == "bottom")
        ax.spines[side].set_color(GRID)


def _title(name):
    label = FEATURE_LABELS[name][0]
    return label[0].upper() + label[1:]


def _axis(name):
    return f"{_title(name)} ({FEATURE_LABELS[name][1]})"


def _tr(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")
