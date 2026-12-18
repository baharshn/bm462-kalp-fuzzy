"""Modelleri karşılaştırır; sonuçları results/results.json'a, grafikleri results/*.png'ye yazar.

Kullanım: python scripts/run_experiment.py
"""
import copy
import json
import sys
from dataclasses import astuple
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heart_fuzzy.baseline import LogRegModel, TunedLogRegModel  # noqa: E402
from heart_fuzzy import plots  # noqa: E402
from heart_fuzzy.data import load_dataset  # noqa: E402
from heart_fuzzy.evaluate import (cross_validate, evaluate_holdout, mean_roc,  # noqa: E402
                                  recall_at_fpr, three_zones, threshold_curves,
                                  wilcoxon_test, zone_limits)
from heart_fuzzy.fis import MamdaniFIS  # noqa: E402
from heart_fuzzy.optimize import OptimizedFIS  # noqa: E402

LABELS = {"logreg": "Lojistik regresyon", "logreg_tuned": "LR (ayarlı eşik)",
          "logreg_tuned_free": "Ek: LR sınırsız eşik",
          "fis": "Elle kurulmuş FIS", "fis_opt": "Optimize FIS"}
COMPARISONS = [("fis_opt", "logreg"), ("fis_opt", "logreg_tuned"),
               ("fis_opt", "fis"), ("fis", "logreg"),
               ("fis_opt", "logreg_tuned_free")]
TESTED_METRICS = ("accuracy", "recall", "f1", "auc")
FALSE_ALARM_RATES = (0.2, 0.3, 0.4)
ROC_GRID = np.linspace(0, 1, 101).tolist()
THRESHOLDS = list(range(20, 71))


def run(cfg, n_jobs=-1):
    """Tüm deneyi çalıştırır; JSON'a yazılabilir bir sözlük döndürür."""
    X, y, names = load_dataset()

    def optimized(fold):
        # Prototipteki gibi her kat kendi DE seed'ini alır.
        fold_cfg = copy.deepcopy(cfg)
        fold_cfg["optimize"]["seed"] += fold
        return OptimizedFIS.from_config(fold_cfg)

    factories = {
        "logreg": lambda fold: LogRegModel(),
        "logreg_tuned": lambda fold: TunedLogRegModel(cfg["optimize"]["threshold"]),
        "logreg_tuned_free": lambda fold: TunedLogRegModel(),  # ek analiz
        "fis": lambda fold: MamdaniFIS.from_config(cfg),
        "fis_opt": optimized,
    }
    models = {name: factory(0) for name, factory in factories.items()}
    holdout = evaluate_holdout(models, X, y, **cfg["holdout"])
    cv = cross_validate(factories, X, y, **cfg["cross_validation"], n_jobs=n_jobs)

    limits = zone_limits(cfg["risk"])

    tuned = models["fis_opt"]
    return {
        "data": {"patients": len(y), "sick": int(y.sum()),
                 "medians": dict(zip(names, np.median(X, axis=0).tolist()))},
        "holdout": holdout,
        "holdout_tuned": {
            "membership": {name: list(astuple(p)) for name, p in tuned.params.items()},
            "threshold": tuned.threshold,
        },
        "cv": {
            name: {
                metric: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v}
                for metric, v in result["metrics"].items()
            } for name, result in cv.items()
        },
        "cv_thresholds": {name: result["thresholds"] for name, result in cv.items()},
        # Kat dışı skorlar her tekrarda tüm hastalar üzerinde birleştirilir.
        "recall_at_fpr": {
            name: {str(rate): {"mean": float(np.mean(v)), "std": float(np.std(v)), "repeats": v}
                   for rate in FALSE_ALARM_RATES
                   for v in [recall_at_fpr(y, cv[name]["scores"], rate)]}
            for name in ("logreg", "fis_opt")
        },
        "curves": {
            "roc_false_alarm_rates": ROC_GRID,
            "thresholds": THRESHOLDS,
            "models": {
                name: {"roc": mean_roc(y, cv[name]["scores"], ROC_GRID),
                       **threshold_curves(y, cv[name]["scores"], THRESHOLDS)}
                for name in ("logreg_tuned", "fis_opt")
            },
        },
        "wilcoxon": {
            f"{a}-{b}": {m: wilcoxon_test(cv[a]["metrics"][m], cv[b]["metrics"][m])
                         for m in TESTED_METRICS}
            for a, b in COMPARISONS
        },
        "three_zones": {
            "limits": limits,
            "models": {name: three_zones(y, result["scores"], *limits)
                       for name, result in cv.items()},
        },
    }


def report(results):
    print("70/30 ayrımı")
    for name, m in results["holdout"].items():
        print(f"  {LABELS[name]:20} doğruluk {m['accuracy']:.3f}  recall {m['recall']:.3f}  "
              f"F1 {m['f1']:.3f}  AUC {m['auc']:.3f}  kaçırılan {m['fn']}  yanlış alarm {m['fp']}")
    print("\nÇapraz doğrulama (ortalama ± std)")
    for name, values in results["cv"].items():
        print(f"  {LABELS[name]:20} " + "  ".join(
            f"{metric} {v['mean']:.3f}±{v['std']:.3f}" for metric, v in values.items()))
    print("\nSeçilen eşik (katlar: ortalama, en düşük - en yüksek)")
    for name, t in results["cv_thresholds"].items():
        print(f"  {LABELS[name]:20} {np.mean(t):.1f}  ({min(t):.1f} - {max(t):.1f})")
    print("\nAynı yanlış alarm oranında recall (5 tekrarın ortalaması ± std)")
    for name, rates in results["recall_at_fpr"].items():
        print(f"  {LABELS[name]:20} " + "  ".join(
            f"%{100 * float(rate):.0f}: {v['mean']:.3f}±{v['std']:.3f}" for rate, v in rates.items()))
    print("\nWilcoxon (ortalama fark, p)")
    for pair, tests in results["wilcoxon"].items():
        print(f"  {pair:25} " + "  ".join(
            f"{metric} {t['mean_diff']:+.3f} (p={t['p']:.4f})" for metric, t in tests.items()))
    lower, upper = results["three_zones"]["limits"]
    print(f"\nÜç bölge (düşük < {lower} <= belirsiz < {upper} <= yüksek): hasta payı, hastalık oranı")
    for name, zones in results["three_zones"]["models"].items():
        print(f"  {LABELS[name]:20} " + "  ".join(
            f"{zone} {z['share']:.1%}, " + ("-" if z["sick_rate"] is None else f"{z['sick_rate']:.1%}")
            for zone, z in zones.items()))


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    results = run(cfg)
    path = ROOT / "results" / "results.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report(results)
    paths = plots.save_all(results, cfg, path.parent)
    print("\nYazıldı:", *[path, *paths], sep="\n  ")


if __name__ == "__main__":
    main()
