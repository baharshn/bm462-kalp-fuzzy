"""Üç modeli karşılaştırır ve tüm sonuçları results/results.json dosyasına yazar.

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

from heart_fuzzy.baseline import LogRegModel  # noqa: E402
from heart_fuzzy.data import load_dataset  # noqa: E402
from heart_fuzzy.evaluate import (cross_validate, evaluate_holdout, three_zones,  # noqa: E402
                                  wilcoxon_test)
from heart_fuzzy.fis import MamdaniFIS  # noqa: E402
from heart_fuzzy.optimize import OptimizedFIS  # noqa: E402

LABELS = {"logreg": "Lojistik regresyon", "fis": "Elle kurulmuş FIS", "fis_opt": "Optimize FIS"}
COMPARISONS = [("fis_opt", "logreg"), ("fis_opt", "fis"), ("fis", "logreg")]
TESTED_METRICS = ("accuracy", "recall", "f1", "auc")


def run(cfg, n_jobs=-1):
    """Tüm deneyi çalıştırır; JSON'a yazılabilir bir sözlük döndürür."""
    X, y, _ = load_dataset()

    def optimized(fold):
        # Prototipteki gibi her kat kendi DE seed'ini alır.
        fold_cfg = copy.deepcopy(cfg)
        fold_cfg["optimize"]["seed"] += fold
        return OptimizedFIS.from_config(fold_cfg)

    factories = {
        "logreg": lambda fold: LogRegModel(),
        "fis": lambda fold: MamdaniFIS.from_config(cfg),
        "fis_opt": optimized,
    }
    models = {name: factory(0) for name, factory in factories.items()}
    holdout = evaluate_holdout(models, X, y, **cfg["holdout"])
    cv = cross_validate(factories, X, y, **cfg["cross_validation"], n_jobs=n_jobs)

    # Bölge sınırları: risk terimlerinin kesiştiği noktalar (düşük/orta ve orta/yüksek).
    low, mid, high = cfg["risk"]
    limits = [(low + mid) / 2, (mid + high) / 2]

    tuned = models["fis_opt"]
    return {
        "data": {"patients": len(y), "sick": int(y.sum())},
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
    print("\nWilcoxon (ortalama fark, p)")
    for pair, tests in results["wilcoxon"].items():
        print(f"  {pair:16} " + "  ".join(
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
    print(f"\nYazıldı: {path}")


if __name__ == "__main__":
    main()
