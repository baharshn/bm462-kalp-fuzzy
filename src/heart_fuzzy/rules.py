"""Uzman kural tabanı: ([(girdi, terim), ...], risk terimi). Öncüller VE ile bağlanır."""
from .data import FEATURE_LABELS

# Sıra, memberships() çıktısının satır sırasıdır.
TERMS = ("düşük", "orta", "yüksek")

RULES = [
    # Yüksek risk
    ([("oldpeak", "yüksek")], "yüksek"),
    ([("oldpeak", "orta"), ("thalach", "düşük")], "yüksek"),
    ([("thalach", "düşük"), ("age", "yüksek")], "yüksek"),
    ([("age", "yüksek"), ("chol", "yüksek")], "yüksek"),
    ([("age", "yüksek"), ("trestbps", "yüksek")], "yüksek"),
    ([("chol", "yüksek"), ("trestbps", "yüksek")], "yüksek"),
    ([("age", "orta"), ("chol", "yüksek"), ("oldpeak", "orta")], "yüksek"),
    ([("age", "yüksek"), ("oldpeak", "orta")], "yüksek"),
    ([("trestbps", "yüksek"), ("oldpeak", "orta")], "yüksek"),
    # Orta risk
    ([("thalach", "düşük"), ("oldpeak", "düşük")], "orta"),
    ([("age", "orta"), ("thalach", "orta")], "orta"),
    ([("age", "orta"), ("trestbps", "yüksek")], "orta"),
    ([("age", "yüksek"), ("chol", "orta")], "orta"),
    ([("oldpeak", "orta"), ("thalach", "orta")], "orta"),
    ([("age", "yüksek"), ("thalach", "orta")], "orta"),
    # Düşük risk
    ([("age", "düşük"), ("thalach", "yüksek")], "düşük"),
    ([("age", "düşük"), ("oldpeak", "düşük")], "düşük"),
    ([("oldpeak", "düşük"), ("thalach", "yüksek")], "düşük"),
    ([("chol", "düşük"), ("trestbps", "düşük"), ("oldpeak", "düşük")], "düşük"),
    ([("age", "düşük"), ("chol", "düşük")], "düşük"),
]


def rule_text(rule):
    """Kuralı okunabilir cümle olarak döndürür: EĞER yaş yüksek VE ... İSE risk yüksek."""
    antecedents, risk = rule
    conditions = " VE ".join(f"{FEATURE_LABELS[name][0]} {term}" for name, term in antecedents)
    return f"EĞER {conditions} İSE risk {risk}"
