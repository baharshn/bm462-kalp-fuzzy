"""
Bulanık Mantık ile Kalp Hastalığı Risk Tahmini
Veri: UCI Heart Disease (Cleveland), PMLB kopyası (303 hasta)
Sistemler:
  1) Lojistik regresyon (baseline, aynı 5 girdi)
  2) Mamdani, elle kurulmuş (klinik eşikler + uzman kuralları)
  3) Mamdani, üyelik fonksiyonları optimize edilmiş (differential evolution, yalnızca eğitim verisiyle)
Kullanım: python3 -I fuzzy_heart.py <heart_c.csv> <cikti_klasoru>
"""
import sys, json, time
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.stats import rankdata, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.metrics import roc_curve

DATA = sys.argv[1] if len(sys.argv) > 1 else "heart_c.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "out"

FEATS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
NAMES = ["Yaş", "Dinlenme tansiyonu", "Kolesterol", "Maks. kalp hızı", "ST depresyonu"]
TERMS = [["genç", "orta", "ileri"],
         ["normal", "sınırda", "yüksek"],
         ["normal", "sınırda", "yüksek"],
         ["düşük", "orta", "yüksek"],
         ["düşük", "orta", "yüksek"]]
AGE, BP, CHOL, HR, ST = range(5)

# Başlangıç üyelik fonksiyonu parametreleri (l, m, h): klinik eşiklerden, veriye bakılmadan
INIT = np.array([[45, 55, 65],
                 [120, 130, 140],
                 [200, 220, 240],
                 [120, 145, 170],
                 [0.5, 1.5, 2.5]], float)

# Uzman kuralları (değişken, terim) çiftleri -> risk terimi (0 düşük, 1 orta, 2 yüksek)
RULES = [
    ([(ST, 2)], 2),
    ([(ST, 1), (HR, 0)], 2),
    ([(HR, 0), (AGE, 2)], 2),
    ([(AGE, 2), (CHOL, 2)], 2),
    ([(AGE, 2), (BP, 2)], 2),
    ([(CHOL, 2), (BP, 2)], 2),
    ([(AGE, 1), (CHOL, 2), (ST, 1)], 2),
    ([(AGE, 2), (ST, 1)], 2),
    ([(BP, 2), (ST, 1)], 2),
    ([(HR, 0), (ST, 0)], 1),
    ([(AGE, 1), (HR, 1)], 1),
    ([(AGE, 1), (BP, 2)], 1),
    ([(AGE, 2), (CHOL, 1)], 1),
    ([(ST, 1), (HR, 1)], 1),
    ([(AGE, 2), (HR, 1)], 1),
    ([(AGE, 0), (HR, 2)], 0),
    ([(AGE, 0), (ST, 0)], 0),
    ([(ST, 0), (HR, 2)], 0),
    ([(CHOL, 0), (BP, 0), (ST, 0)], 0),
    ([(AGE, 0), (CHOL, 0)], 0),
]

U = np.linspace(0, 100, 201)
OUTMF = np.vstack([np.clip((50 - U) / 25, 0, 1),
                   np.clip(np.minimum((U - 25) / 25, (75 - U) / 25), 0, 1),
                   np.clip((U - 50) / 25, 0, 1)])


def mem(x, l, m, h):
    low = np.clip((m - x) / (m - l), 0, 1)
    high = np.clip((x - m) / (h - m), 0, 1)
    mid = np.clip(np.minimum((x - l) / (m - l), (h - x) / (h - m)), 0, 1)
    return np.vstack([low, mid, high])


def score(X, P):
    """Mamdani çıkarım: min (VE), max (toplama), centroid (durulaştırma). Çıktı 0-100 risk skoru."""
    M = [mem(X[:, j], *P[j]) for j in range(5)]
    n = len(X)
    S = np.zeros((n, 3))
    for ants, c in RULES:
        s = np.min([M[v][t] for v, t in ants], axis=0)
        S[:, c] = np.maximum(S[:, c], s)
    mu = np.minimum(S[:, :, None], OUTMF[None, :, :]).max(axis=1)
    den = mu.sum(1)
    return np.where(den > 0, (mu * U).sum(1) / np.where(den > 0, den, 1), 50.0)


def auc_fast(y, s):
    r = rankdata(s)
    npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def metrics(y, pred, s):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y)
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(acc=acc, rec=rec, prec=prec, f1=f1, auc=float(auc_fast(y, s)), tp=tp, tn=tn, fp=fp, fn=fn)


def decode(v):
    P = np.zeros((5, 3))
    for j in range(5):
        l = v[3 * j]; m = l + v[3 * j + 1]; h = m + v[3 * j + 2]
        P[j] = [l, m, h]
    return P, v[15]


def bounds():
    b = []
    for j in range(5):
        l0, m0, h0 = INIT[j]
        span = h0 - l0
        b.append((l0 - 0.25 * span, l0 + 0.25 * span))
        b.append((0.4 * (m0 - l0), 1.8 * (m0 - l0)))
        b.append((0.4 * (h0 - m0), 1.8 * (h0 - m0)))
    b.append((40, 60))
    return b


def tune(X, y, seed):
    def obj(v):
        P, thr = decode(v)
        s = score(X, P)
        m = metrics(y, (s >= thr).astype(int), s)
        return 1 - (m["f1"] + m["auc"]) / 2
    r = differential_evolution(obj, bounds(), seed=seed, maxiter=40, popsize=10,
                               tol=1e-6, polish=False, mutation=(0.5, 1.0), recombination=0.7)
    return decode(r.x)


def run_models(Xtr, ytr, Xte, yte, seed):
    res = {}
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    p = lr.predict_proba(Xte)[:, 1]
    res["LR"] = metrics(yte, (p >= 0.5).astype(int), p)
    s = score(Xte, INIT)
    res["Mamdani_el"] = metrics(yte, (s >= 50).astype(int), s)
    P, thr = tune(Xtr, ytr, seed)
    s = score(Xte, P)
    res["Mamdani_opt"] = metrics(yte, (s >= thr).astype(int), s)
    return res, (P, thr, lr)


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA)
    # PMLB kopyasında hedef ters kodlanmış: 1 = hastalık yok. Hastalık = 1 olacak şekilde çevrilir.
    y = (1 - df["target"]).values.astype(int)
    X = df[FEATS].values.astype(float)
    print("n =", len(y), "hasta =", int(y.sum()), "sağlıklı =", int((1 - y).sum()))
    print("Yön kontrolü (hastalarda kalp hızı düşük, ST depresyonu yüksek olmalı):")
    print(df.assign(hasta=y).groupby("hasta")[["thalach", "oldpeak", "age"]].mean().round(2).to_string())

    out = {"n": int(len(y)), "pos": int(y.sum())}

    # ---- 1) Ayrılmış test kümesi (70/30, stratified) ----
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    t0 = time.time()
    res, (P, thr, lr) = run_models(Xtr, ytr, Xte, yte, seed=0)
    print("\n== Ayrılmış test (train=%d, test=%d) ==  süre %.1fs" % (len(ytr), len(yte), time.time() - t0))
    for k, v in res.items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    out["holdout"] = {"ntrain": int(len(ytr)), "ntest": int(len(yte)), "res": res,
                      "P": P.tolist(), "thr": float(thr)}
    # Eğitim kümesi sonuçları (aşırı uyum kontrolü)
    s_tr = score(Xtr, P)
    out["holdout"]["train_opt"] = metrics(ytr, (s_tr >= thr).astype(int), s_tr)
    out["holdout"]["train_hand"] = metrics(ytr, (score(Xtr, INIT) >= 50).astype(int), score(Xtr, INIT))
    ptr = lr.predict_proba(Xtr)[:, 1]
    out["holdout"]["train_lr"] = metrics(ytr, (ptr >= 0.5).astype(int), ptr)
    print("Eğitim (opt):", {a: round(b, 3) for a, b in out["holdout"]["train_opt"].items() if isinstance(b, float)})

    # ---- 2) Tekrarlı 5-katlı çapraz doğrulama (5 tekrar = 25 test katı) ----
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)
    allm = {k: {m: [] for m in ["acc", "rec", "prec", "f1", "auc"]} for k in ["LR", "Mamdani_el", "Mamdani_opt"]}
    t0 = time.time()
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        r, _ = run_models(X[tr], y[tr], X[te], y[te], seed=i)
        for k in allm:
            for m in allm[k]:
                allm[k][m].append(r[k][m])
    print("\n== Tekrarlı 5-katlı CV (25 test katı) ==  süre %.1fs" % (time.time() - t0))
    summ = {}
    for k in allm:
        summ[k] = {m: (float(np.mean(v)), float(np.std(v))) for m, v in allm[k].items()}
        print(k, {m: "%.3f±%.3f" % summ[k][m] for m in summ[k]})
    out["cv"] = summ
    out["cv_raw"] = allm
    # Eşleştirilmiş fark testi (Wilcoxon)
    tests = {}
    for a, b in [("Mamdani_opt", "LR"), ("Mamdani_opt", "Mamdani_el")]:
        for m in ["acc", "rec", "f1", "auc"]:
            d = np.array(allm[a][m]) - np.array(allm[b][m])
            try:
                p = float(wilcoxon(d).pvalue)
            except ValueError:
                p = 1.0
            tests[f"{a}-{b}-{m}"] = (float(d.mean()), p)
    out["tests"] = tests
    for k, v in tests.items():
        print(k, "ort.fark=%.3f  p=%.4f" % v)

    # ---- Referans: 13 özellikli lojistik regresyon (yalnızca bilgi için) ----
    X13 = df[[c for c in df.columns if c != "target"]].values.astype(float)
    accs = []
    for tr, te in rskf.split(X13, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X13[tr], y[tr])
        accs.append((m.predict(X13[te]) == y[te]).mean())
    out["lr13_acc"] = (float(np.mean(accs)), float(np.std(accs)))
    print("\nReferans LR (13 özellik) CV acc: %.3f±%.3f" % out["lr13_acc"])

    json.dump(out, open(f"{OUT_DIR}/results.json", "w"), indent=1, ensure_ascii=False)

    # ---- Grafikler ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.2))
    for j, ax in enumerate(axs):
        lo, hi = INIT[j][0] - 0.8 * (INIT[j][2] - INIT[j][0]), INIT[j][2] + 0.8 * (INIT[j][2] - INIT[j][0])
        xs = np.linspace(max(lo, 0), hi, 300)
        for Pm, ls in [(INIT, "--"), (P, "-")]:
            Mm = mem(xs, *Pm[j])
            for t in range(3):
                ax.plot(xs, Mm[t], ls, color=["#1f77b4", "#2ca02c", "#d62728"][t],
                        label=TERMS[j][t] if ls == "-" else None, lw=1.6)
        ax.set_title(NAMES[j], fontsize=10); ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=7, loc="center right")
    fig.suptitle("Üyelik fonksiyonları: kesikli = elle kurulmuş, düz = optimize edilmiş", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/uyelik_fonksiyonlari.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    pl = lr.predict_proba(Xte)[:, 1]
    for nm, sc, c in [("Lojistik regresyon", pl, "#1f77b4"), ("Mamdani (elle)", score(Xte, INIT), "#ff7f0e"),
                      ("Mamdani (optimize)", score(Xte, P), "#2ca02c")]:
        fpr, tpr, _ = roc_curve(yte, sc); ax.plot(fpr, tpr, label=nm, color=c)
    ax.plot([0, 1], [0, 1], ":", color="gray"); ax.set_xlabel("Yanlış pozitif oranı"); ax.set_ylabel("Duyarlılık (recall)")
    ax.set_title("ROC eğrisi (ayrılmış test kümesi)"); ax.legend(fontsize=8)
    ax = axs[1]
    gx, gy = np.meshgrid(np.linspace(70, 200, 60), np.linspace(0, 5, 60))
    med = np.median(X, axis=0)
    G = np.tile(med, (gx.size, 1)); G[:, 3] = gx.ravel(); G[:, 4] = gy.ravel()
    z = score(G, P).reshape(gx.shape)
    cs = ax.contourf(gx, gy, z, levels=15, cmap="RdYlGn_r"); plt.colorbar(cs, ax=ax, label="Risk skoru (0-100)")
    ax.set_xlabel("Maks. kalp hızı"); ax.set_ylabel("ST depresyonu"); ax.set_title("Kural yüzeyi (diğer girdiler medyanda)")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/roc_ve_kural_yuzeyi.png", dpi=150); plt.close(fig)

    print("\nOptimize MF parametreleri (l, m, h):")
    for j in range(5):
        print(NAMES[j], "başlangıç", INIT[j].round(2).tolist(), "-> optimize", P[j].round(2).tolist())
    print("Eşik: %.1f" % thr)


if __name__ == "__main__":
    main()
