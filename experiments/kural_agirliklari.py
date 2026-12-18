"""Deney: 20 kurala 0,3-1,0 arası ağırlık verip MF sınırları ve eşikle birlikte ayarlamak.

Kullanım: python experiments/kural_agirliklari.py
5x2 CV (5 tekrar, 2 kat) ile mevcut optimize sistem (16 parametre) ile karşılaştırır.
"""
import sys
from pathlib import Path

import numpy as np
import yaml
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heart_fuzzy.data import load_dataset  # noqa: E402
from heart_fuzzy.evaluate import metrics  # noqa: E402
from heart_fuzzy.fis import MamdaniFIS  # noqa: E402
from heart_fuzzy.optimize import OptimizedFIS, _auc, _bounds, _decode, _f1  # noqa: E402

WEIGHT_RANGE = (0.3, 1.0)
N_REPEATS, N_SPLITS, CV_SEED = 5, 2, 7
METRICS = ("accuracy", "recall", "precision", "f1", "auc")


class WeightedFIS(MamdaniFIS):
    """Her kuralın ateşlenme gücü kendi ağırlığıyla çarpılır; gerisi MamdaniFIS ile aynıdır."""

    @classmethod
    def from_config(cls, cfg):
        model = super().from_config(cfg)
        model.cfg = cfg
        model.weights = np.ones(len(model.rules))
        return model

    def rule_strengths(self, X):
        return super().rule_strengths(X) * self.weights[:, None]

    def fit(self, X, y):
        opt = self.cfg["optimize"]
        mf_bounds = _bounds(self.cfg)
        n_mf = len(mf_bounds)

        def loss(vector):
            self._set(vector, n_mf)
            scores = self.score(X)
            return 1 - (_f1(y, scores >= self.threshold) + _auc(y, scores)) / 2

        result = differential_evolution(
            loss, mf_bounds + [WEIGHT_RANGE] * len(self.rules), seed=opt["seed"],
            maxiter=opt["maxiter"], popsize=opt["popsize"], tol=opt["tol"],
            mutation=tuple(opt["mutation"]), recombination=opt["recombination"], polish=False)
        self._set(result.x, n_mf)
        return self

    def _set(self, vector, n_mf):
        self.params, self.threshold = _decode(vector[:n_mf])
        self.weights = vector[n_mf:]


def run_fold(cls, cfg, X, y, train, test):
    model = cls.from_config(cfg).fit(X[train], y[train])
    result = metrics(y[test], model.predict(X[test]), model.score(X[test]))
    return [result[name] for name in METRICS]


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    X, y, _ = load_dataset()
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=CV_SEED)
    folds = list(cv.split(X, y))

    results = {}
    for label, cls in (("Elle kurulmuş", MamdaniFIS), ("Optimize (16 parametre)", OptimizedFIS),
                       ("Optimize + ağırlık (36)", WeightedFIS)):
        results[label] = np.array(Parallel(n_jobs=-1)(
            delayed(run_fold)(cls, cfg, X, y, train, test) for train, test in folds))

    print(f"{'':26}" + "".join(f"{name:>16}" for name in METRICS))
    for label, values in results.items():
        print(f"{label:26}" + "".join(
            f"{m:>9.3f} ±{s:.3f}" for m, s in zip(values.mean(axis=0), values.std(axis=0))))
    diff = results["Optimize + ağırlık (36)"] - results["Optimize (16 parametre)"]
    print(f"{'Fark (36 - 16)':26}" + "".join(
        f"{m:>+9.3f} ±{s:.3f}" for m, s in zip(diff.mean(axis=0), diff.std(axis=0))))


if __name__ == "__main__":
    main()
