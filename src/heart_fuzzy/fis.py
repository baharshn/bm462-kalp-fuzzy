"""Mamdani bulanık çıkarım sistemi: min (VE), max (birleştirme), centroid (durulaştırma)."""
import numpy as np

from .data import FEATURE_NAMES
from .membership import MFParams, memberships
from .rules import RULES, TERMS, rule_text

RISK_GRID = np.linspace(0, 100, 201)  # centroid'in hesaplandığı noktalar
NEUTRAL_SCORE = 50.0                  # hiçbir kural ateşlenmezse
# Yuvarlama hatası (49,99999999999999 gibi) eşikteki hastaların kararını değiştirmesin.
SCORE_DECIMALS = 9


class MamdaniFIS:
    def __init__(self, params, risk, threshold, rules=RULES):
        """params: girdi adı -> MFParams; risk: çıktının MFParams'ı."""
        self.params = params
        self.risk = risk
        self.threshold = threshold
        self.rules = rules

    @classmethod
    def from_config(cls, cfg):
        """Elle kurulmuş sistemi config.yaml içeriğinden oluşturur."""
        params = {name: MFParams(*limits) for name, limits in cfg["membership"].items()}
        return cls(params, MFParams(*cfg["risk"]), cfg["threshold"])

    def fit(self, X, y):
        """Elle kurulmuş sistem veriden öğrenmez; ortak arayüz için vardır."""
        return self

    def score(self, X):
        """(n, 5) girdiden (n,) risk skoru, 0-100. Sütun sırası FEATURE_NAMES'tir."""
        strengths = self.rule_strengths(X)
        output = memberships(RISK_GRID, self.risk)  # (3, ızgara)

        shape = np.zeros((strengths.shape[1], len(RISK_GRID)))  # (n, ızgara)
        for i, term in enumerate(TERMS):
            fired = [s for s, (_, risk) in zip(strengths, self.rules) if risk == term]
            if fired:
                clipped = np.minimum(np.max(fired, axis=0)[:, None], output[i])
                shape = np.maximum(shape, clipped)

        area = shape.sum(axis=1)
        centroid = np.divide(shape @ RISK_GRID, area,
                             out=np.full(len(area), NEUTRAL_SCORE), where=area > 0)
        return np.round(centroid, SCORE_DECIMALS)

    def predict(self, X):
        return (self.score(X) >= self.threshold).astype(int)

    def explain(self, x):
        """Tek hastanın (5 değer) skorunu ve ateşlenen kurallarını güçlüden zayıfa açıklar.

        conflict: düşük ve yüksek risk kuralları eşit güçte, yani kanıtlar çelişiyor.
        """
        strengths = self.rule_strengths([x])[:, 0]
        fired = [{"rule": rule_text(rule), "risk": rule[1], "strength": float(s)}
                 for rule, s in zip(self.rules, strengths) if s > 0]
        fired.sort(key=lambda item: -item["strength"])
        low, high = (max((r["strength"] for r in fired if r["risk"] == term), default=0.0)
                     for term in ("düşük", "yüksek"))
        return {
            "score": float(self.score([x])[0]),
            "rules": fired,
            "conflict": low > 0 and abs(low - high) < 1e-9,
        }

    def rule_strengths(self, X):
        """Her kuralın her hasta için ateşlenme gücü: (kural sayısı, n)."""
        X = np.asarray(X, dtype=float)
        degrees = {name: memberships(X[:, j], self.params[name])
                   for j, name in enumerate(FEATURE_NAMES)}
        return np.array([
            np.min([degrees[name][TERMS.index(term)] for name, term in antecedents], axis=0)
            for antecedents, _ in self.rules
        ])
