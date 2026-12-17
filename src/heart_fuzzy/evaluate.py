"""Değerlendirme: metrikler ve tabakalı eğitim/test ayrımıyla karşılaştırma."""
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split


def metrics(y, predicted, scores):
    """1 = hasta için metrikler; fn kaçırılan hasta sayısıdır."""
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel().tolist()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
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
