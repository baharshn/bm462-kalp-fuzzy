"""Değerlendirme: metrikler, 70/30 ayrımı, çapraz doğrulama, Wilcoxon ve üç bölgeli analiz."""
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

CV_METRICS = ("accuracy", "recall", "false_alarm_rate", "precision", "f1", "auc")


def metrics(y, predicted, scores):
    """1 = hasta için metrikler; fn kaçırılan hasta sayısıdır."""
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel().tolist()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "auc": float(roc_auc_score(y, scores)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def evaluate_holdout(models, X, y, test_size, seed):
    """Her modeli aynı eğitim kümesiyle eğitir, aynı test kümesinde ölçer.

    models: ad -> fit/score/predict arayüzünü uygulayan model. Ad -> metrikler döndürür.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = metrics(y_test, model.predict(X_test), model.score(X_test))
    return results


def cross_validate(factories, X, y, n_splits, n_repeats, seed, n_jobs=1):
    """Tekrarlı tabakalı CV. Her kat için yeni model kurulur ve yalnızca o katın eğitimiyle fit edilir.

    factories: ad -> (kat numarası -> yeni model). Her model için şunları döndürür:
    metrics: metrik adı -> kat başına değerler (katlar tüm modellerde aynıdır);
    scores: (n_repeats, n) matrisi, her hastanın test katındayken aldığı skor;
    thresholds: kat başına karar eşiği.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    folds = list(cv.split(X, y))
    results = {}
    for name, factory in factories.items():
        outputs = Parallel(n_jobs=n_jobs)(
            delayed(_run_fold)(factory(i), X[train], y[train], X[test], y[test])
            for i, (train, test) in enumerate(folds))
        scores = np.empty((n_repeats, len(y)))
        for i, ((_, test), (_, fold_scores, _)) in enumerate(zip(folds, outputs)):
            scores[i // n_splits, test] = fold_scores
        results[name] = {
            "metrics": {m: [fold[m] for fold, _, _ in outputs] for m in CV_METRICS},
            "scores": scores,
            "thresholds": [float(threshold) for _, _, threshold in outputs],
        }
    return results


def _run_fold(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    scores = model.score(X_test)
    return metrics(y_test, model.predict(X_test), scores), scores, model.threshold


def recall_at_fpr(y, scores, max_fpr):
    """Yanlış alarm oranı max_fpr'yi aşmadan ulaşılabilen en yüksek recall (tekrar başına).

    scores: (tekrar, n). Ara değerleme yapılmaz; her değer gerçek bir eşiğe karşılık gelir.
    """
    recalls = []
    for row in np.atleast_2d(scores):
        fpr, tpr, _ = roc_curve(y, row, drop_intermediate=False)
        recalls.append(float(tpr[fpr <= max_fpr + 1e-12].max()))
    return recalls


def mean_roc(y, scores, fpr_grid):
    """Tekrarların ROC eğrilerinin, verilen yanlış alarm oranlarındaki ortalama recall'u."""
    curves = []
    for row in np.atleast_2d(scores):
        fpr, tpr, _ = roc_curve(y, row)
        curves.append(np.interp(fpr_grid, fpr, tpr))
    return np.mean(curves, axis=0).tolist()


def threshold_curves(y, scores, thresholds):
    """Her eşik için recall ve yanlış alarm oranı (tekrarların ortalaması)."""
    scores, y = np.atleast_2d(scores), np.asarray(y)
    alarm = [scores >= t for t in thresholds]
    return {"recall": [float(a[:, y == 1].mean()) for a in alarm],
            "false_alarm_rate": [float(a[:, y == 0].mean()) for a in alarm]}


def zone_limits(risk):
    """Üç bölgenin sınırları: risk terimlerinin kesiştiği noktalar (config.yaml'daki risk)."""
    low, mid, high = risk
    return (low + mid) / 2, (mid + high) / 2


def wilcoxon_test(a, b):
    """Aynı katlardaki a ve b değerleri için ortalama fark (a - b) ve iki yönlü p değeri."""
    # Yuvarlama, eşit farkların kayan nokta hatasıyla farklı sıralanmasını önler.
    diff = np.round(np.subtract(a, b), 12)
    p = float(wilcoxon(diff).pvalue) if diff.any() else 1.0
    return {"mean_diff": float(diff.mean()), "p": p}


def three_zones(y, scores, lower, upper):
    """Skorları düşük (< lower), belirsiz ve yüksek (>= upper) bölgelere ayırır.

    scores: (tekrar, n); hasta sayıları tekrarların ortalamasıdır. sick_rate bölgedeki hasta oranıdır.
    """
    scores = np.atleast_2d(scores)
    sick = np.broadcast_to(np.asarray(y) == 1, scores.shape)
    low, high = scores < lower, scores >= upper
    zones = {}
    for name, inside in (("low", low), ("uncertain", ~low & ~high), ("high", high)):
        total, n_sick = int(inside.sum()), int((inside & sick).sum())
        zones[name] = {
            "patients": total / len(scores),
            "sick": n_sick / len(scores),
            "share": total / scores.size,
            "sick_rate": n_sick / total if total else None,
        }
    return zones
