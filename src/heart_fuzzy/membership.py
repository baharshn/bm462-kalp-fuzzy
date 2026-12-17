"""Üyelik fonksiyonları: düşük ve yüksek terimler omuz, orta terim üçgen biçimindedir."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MFParams:
    """Tek bir girdinin üç terimini belirleyen sınırlar (low < mid < high).

    Düşük terim low'a kadar 1'dir ve mid'de 0'a iner; orta terimin tepesi mid'dedir;
    yüksek terim mid'de 0'dan başlar ve high'dan sonra 1'dir.
    """
    low: float
    mid: float
    high: float

    def __post_init__(self):
        if not self.low < self.mid < self.high:
            raise ValueError(f"low < mid < high olmalı: {self}")


def memberships(x, params):
    """n değerin (düşük, orta, yüksek) derecelerini (3, n) matrisi olarak döndürür."""
    x = np.asarray(x, dtype=float)
    falling = (params.mid - x) / (params.mid - params.low)
    rising = (x - params.mid) / (params.high - params.mid)
    low = np.clip(falling, 0, 1)
    high = np.clip(rising, 0, 1)
    mid = np.clip(1 - np.maximum(falling, rising), 0, 1)
    return np.vstack([low, mid, high])
