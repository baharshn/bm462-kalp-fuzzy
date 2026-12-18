"""Veri yükleme: PMLB heart-c (UCI Cleveland) dosyasını okur, doğrular, hedefi çevirir."""
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "heart_c.tsv.gz"
TARGET = "target"

# Modelin girdileri (sıra X'in sütun sırasıdır) ve kabul edilen fizyolojik aralıklar.
# Aralıklar model ayarı değildir; yalnızca bozuk veya yanlış birimli veriyi yakalar.
VALID_RANGES = {
    "age": (18, 100),        # yıl
    "trestbps": (60, 260),   # mmHg
    "chol": (80, 700),       # mg/dl
    "thalach": (40, 230),    # atım/dk
    "oldpeak": (0, 10),      # mm
}
FEATURE_NAMES = list(VALID_RANGES)

# Grafiklerde ve açıklamalarda kullanılan adlar ve birimler
FEATURE_LABELS = {
    "age": ("yaş", "yıl"),
    "trestbps": ("tansiyon", "mmHg"),
    "chol": ("kolesterol", "mg/dl"),
    "thalach": ("maks. kalp hızı", "atım/dk"),
    "oldpeak": ("ST depresyonu", "mm"),
}


def load_dataset(path=DEFAULT_PATH):
    """(X, y, feature_names) döndürür: X (n, 5) float, y (n,) int ve 1 = hasta.

    Dosya sekmeyle ayrılmıştır; gzip sıkıştırması uzantıdan (.gz) anlaşılır.
    Veri beklenen biçimde değilse ValueError verir.
    """
    df = pd.read_csv(path, sep="\t")
    _validate(df)
    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    # PMLB kopyasında hedef ters kodludur (1 = sağlıklı); 1 = hasta olacak şekilde çevrilir.
    y = 1 - df[TARGET].to_numpy(dtype=int)
    _check_direction(X, y)
    return X, y, list(FEATURE_NAMES)


def _validate(df):
    columns = FEATURE_NAMES + [TARGET]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik sütunlar: {missing} (dosya sekmeyle ayrılmış olmalı)")

    not_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not_numeric:
        raise ValueError(f"Sayısal olmayan sütunlar: {not_numeric}")

    with_nan = [c for c in columns if df[c].isna().any()]
    if with_nan:
        raise ValueError(f"Boş değer içeren sütunlar: {with_nan}")

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError(f"'{TARGET}' hem 0 hem 1 içermeli, başka değer içermemeli")

    for name, (low, high) in VALID_RANGES.items():
        n_bad = int((~df[name].between(low, high)).sum())
        if n_bad:
            raise ValueError(f"'{name}': {n_bad} değer [{low}, {high}] aralığı dışında")


def _check_direction(X, y):
    """Hastalarda ortalama kalp hızı düşük, ST depresyonu yüksek olmalı; değilse hedef ters."""
    diff = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
    if diff[FEATURE_NAMES.index("thalach")] >= 0 or diff[FEATURE_NAMES.index("oldpeak")] <= 0:
        raise ValueError("Hedef yönü beklenenin tersi: ham dosyada 1 = sağlıklı olmalı")
