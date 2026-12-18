"""Karşılaştırma modelleri: ölçeklenmiş 5 girdiyle lojistik regresyon."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .optimize import training_objective


class LogRegModel:
    def __init__(self, threshold=50):
        self.threshold = threshold  # 0-100 ölçeğinde; 50 = 0,5 olasılık
        self._pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    def fit(self, X, y):
        """Ölçekleme dahil her şey yalnızca verilen (eğitim) verisinden öğrenilir."""
        self._pipeline.fit(X, y)
        return self

    def score(self, X):
        """Hastalık olasılığı x 100: (n,) risk skoru."""
        return 100 * self._pipeline.predict_proba(X)[:, 1]

    def predict(self, X):
        return (self.score(X) >= self.threshold).astype(int)


class TunedLogRegModel(LogRegModel):
    """Eşiğini optimize FIS ile aynı amaç fonksiyonuyla, yalnızca eğitim verisinden seçer."""

    def __init__(self, threshold_range=(0, 100)):
        super().__init__()
        self.threshold_range = threshold_range

    def fit(self, X, y):
        super().fit(X, y)
        scores = self.score(X)
        # Ardışık skorların orta noktaları ve aralığın uçları, olası tüm farklı kararları kapsar.
        lower, upper = self.threshold_range
        unique = np.unique(scores)
        middles = (unique[:-1] + unique[1:]) / 2
        candidates = np.unique([lower, *middles[(middles > lower) & (middles < upper)], upper])
        values = [training_objective(y, scores, t) for t in candidates]
        self.threshold = float(candidates[np.argmax(values)])  # eşitlikte en düşük eşik
        return self
