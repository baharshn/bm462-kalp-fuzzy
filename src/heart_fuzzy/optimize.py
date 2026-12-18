"""Üyelik sınırlarını ve karar eşiğini diferansiyel evrimle (DE) ayarlar."""
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import rankdata

from .data import FEATURE_NAMES
from .fis import MamdaniFIS
from .membership import MFParams
from .rules import RULES


class OptimizedFIS(MamdaniFIS):
    """fit() ile sınırlarını ve eşiğini verilen eğitim verisinden ayarlayan FIS."""

    @classmethod
    def from_config(cls, cfg):
        model = super().from_config(cfg)
        model.cfg = cfg
        return model

    def fit(self, X, y):
        self.params, self.threshold = tune_fis(X, y, self.cfg, self.rules)
        return self


def fis_from_tuned(cfg, tuned):
    """results.json'daki ayarlanmış sınırlardan ve eşikten FIS kurar."""
    params = {name: MFParams(*tuned["membership"][name]) for name in FEATURE_NAMES}
    return MamdaniFIS(params, MFParams(*cfg["risk"]), tuned["threshold"])


def tune_fis(X, y, cfg, rules=RULES):
    """(girdi adı -> MFParams, eşik) döndürür. Yalnızca eğitim verisiyle çağrılmalıdır.

    En büyütülen ölçüt, eğitim verisindeki (F1 + AUC) / 2'dir.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    risk = MFParams(*cfg["risk"])
    opt = cfg["optimize"]

    def loss(vector):
        params, threshold = _decode(vector)
        scores = MamdaniFIS(params, risk, threshold, rules).score(X)
        return 1 - training_objective(y, scores, threshold)

    result = differential_evolution(
        loss, _bounds(cfg), seed=opt["seed"], maxiter=opt["maxiter"], popsize=opt["popsize"],
        tol=opt["tol"], mutation=tuple(opt["mutation"]), recombination=opt["recombination"],
        polish=False)
    return _decode(result.x)


# Arama vektörü: her girdi için (low, mid - low, high - mid), en sonda eşik.
# Genişlikler pozitif olduğundan low < mid < high her zaman sağlanır.

def _bounds(cfg):
    opt = cfg["optimize"]
    narrow, wide = opt["width_scale"]
    bounds = []
    for name in FEATURE_NAMES:
        low, mid, high = cfg["membership"][name]
        shift = opt["low_shift"] * (high - low)
        bounds += [(low - shift, low + shift),
                   (narrow * (mid - low), wide * (mid - low)),
                   (narrow * (high - mid), wide * (high - mid))]
    return bounds + [tuple(opt["threshold"])]


def _decode(vector):
    limits = np.cumsum(np.reshape(vector[:-1], (-1, 3)), axis=1).tolist()
    params = {name: MFParams(*row) for name, row in zip(FEATURE_NAMES, limits)}
    return params, float(vector[-1])


# DE amaç fonksiyonunu binlerce kez çağırır; sklearn metrikleri burada yavaş kalır.

def training_objective(y, scores, threshold):
    """En büyütülen ölçüt: (F1 + AUC) / 2. Eşik ayarlayan tüm modeller bunu kullanır."""
    return (_f1(y, scores >= threshold) + _auc(y, scores)) / 2


def _f1(y, predicted):
    tp = np.sum(predicted & (y == 1))
    return 2 * tp / (predicted.sum() + np.sum(y == 1))


def _auc(y, scores):
    n_pos = np.sum(y == 1)
    n_neg = len(y) - n_pos
    rank_sum = rankdata(scores)[y == 1].sum()
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
