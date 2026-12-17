# Kalp hastalığı bulanık mantık projesi – açıklama ve geliştirme planı

Dec 15, 2026 · @bahar

Bu plan, BM462 projesini 3 günde, test edilmiş ve modüler bir Python paketi olarak bitirmek içindir.

## 1. Proje ne yapıyor?

Sistem, bir hastanın 5 klinik ölçümünü alıp 0–100 arası bir kalp hastalığı risk skoru üretir. Skor eşiği geçerse hasta "riskli" kabul edilir. Aynı işi lojistik regresyon da yapar. Projenin iddiası şudur: bulanık sistem hastaları daha az kaçırır (recall daha yüksektir) ve her kararını okunabilir kurallarla açıklar.

Örnek hasta: yaş 62, tansiyon 150 mmHg, kolesterol 260 mg/dl, maksimum kalp hızı 120, ST depresyonu 2,0 mm.

1. **Bulanıklaştırma (fuzzification):** Her ölçüm "ne kadar düşük / orta / yüksek" derecelerine çevrilir. Yaş 62 için "orta" derecesi 0,3, "ileri" derecesi 0,7 olur. Kesin sınır yoktur, değer iki terime birden kısmen aittir.
2. **Kuralların ateşlenmesi:** "EĞER yaş ileri VE kolesterol yüksek İSE risk yüksek" kuralında VE işlemi için min alınır: min(0,7; 1,0) = 0,7. Yani kural 0,7 güçle çalışır. 20 kuralın hepsi böyle hesaplanır.
3. **Birleştirme:** Aynı sonucu (düşük / orta / yüksek risk) veren kuralların en güçlüsü (max) alınır.
4. **Durulaştırma (defuzzification):** Ortaya çıkan risk şeklinin ağırlık merkezi (centroid) hesaplanır. Bu hasta için skor yaklaşık 75–80 olur, yani hasta riskli kabul edilir.
5. **Açıklama:** Sistem hangi kuralların en güçlü çalıştığını listeler. Bu örnekte "yaş ileri + kolesterol yüksek" ve "ST depresyonu orta + kalp hızı düşük" kuralları öne çıkar.

**İyileştirme nereden geliyor?** Önce üyelik fonksiyonlarının sınırları klinik değerlerle elle kurulur, örneğin kolesterol için 200 ve 240 mg/dl. Sonra bu sınırlar ve karar eşiği, yalnızca eğitim verisi kullanılarak diferansiyel evrim algoritmasıyla otomatik ayarlanır. Karşılaştırmada üç model yer alır: lojistik regresyon, elle kurulmuş bulanık sistem ve optimize bulanık sistem.

Önceki prototipte optimize sistem recall değerini %64,6'dan %79,7'ye çıkardı. Doğruluk ise yaklaşık 3,5 puan düştü. Sunumda bu takası açıkça savunacağız: kalp hastalığı taramasında bir hastayı kaçırmak, sağlıklı birine ek test yaptırmaktan daha pahalıdır.

## 2. Mimari

Veri akışı (test verisi hiçbir modelin ayarına girmeden karşılaştırmaya ulaşır):

```
config.yaml ──> data.py (CSV yükle, hedefi çevir 1 = hasta, doğrula)
                   │
                   v
        evaluate.py · katlara ayırma (5x5 tabakalı CV)
          │                 │                    │
          v                 v                    v
   baseline.py       fis.py (elle)      optimize.py + fis.py
   Lojistik reg.     Klinik eşikler,    DE yalnızca eğitim
                     20 kural           katında
          │                 │                    │
          └─────────────────┼────────────────────┘
                            v
        evaluate.py · karşılaştırma (accuracy, recall, F1, AUC + Wilcoxon)
                            │
          ┌─────────────────┼────────────────────┐
          v                 v                    v
   results.json         plots.py         streamlit_app.py
```

Her model aynı küçük arayüzü uygular: `fit(X_train, y_train)` ve `score(X) → 0–100`. Böylece değerlendirme kodu hangi modeli çalıştırdığını bilmez, üçünü aynı döngüde aynı katlarla test eder. Optimizasyon her katın içinde yeniden çalışır. Bu yüzden test verisi, ne üyelik fonksiyonlarının ne de eşiğin ayarına girer.

## 3. Klasör yapısı

```
bm462-kalp-fuzzy/
├── config.yaml              # tek ayar kaynağı (seed, MF başlangıçları, DE ayarları)
├── requirements.txt         # sabit sürümler
├── data/heart_c.tsv.gz
├── src/heart_fuzzy/
│   ├── __init__.py
│   ├── data.py              # load_dataset() -> X, y, feature_names
│   ├── membership.py        # MFParams dataclass, shoulder/triangle MF
│   ├── rules.py             # RULES: kural tabanı veri olarak (liste)
│   ├── fis.py               # MamdaniFIS: fuzzify, infer, defuzzify, explain
│   ├── baseline.py          # LogRegModel (aynı arayüz)
│   ├── optimize.py          # tune_fis(X, y, cfg) -> MFParams, eşik
│   ├── evaluate.py          # metrics(), cross_validate(), wilcoxon
│   └── plots.py
├── scripts/run_experiment.py  # tek komut: python scripts/run_experiment.py
├── app/streamlit_app.py     # demo arayüzü
├── tests/
│   ├── test_membership.py
│   ├── test_fis.py
│   └── test_no_leakage.py
└── results/                 # üretilen json + png (git'e girmez)
```

| Dosya | Tek sorumluluğu | Dışarı verdiği |
| --- | --- | --- |
| `data.py` | Veriyi okur, hedefi 1 = hasta olacak şekilde çevirir, sütun ve aralık kontrolü yapar | `X` (n×5), `y`, özellik adları |
| `membership.py` | Omuz ve üçgen üyelik fonksiyonları, vektörize NumPy | `memberships(x, params) -> (3, n)` |
| `rules.py` | 20 kuralı `(öncüller, sonuç)` listesi olarak tutar, mantık içermez | `RULES` |
| `fis.py` | Mamdani çıkarımı: min-VE, max-birleştirme, centroid | `MamdaniFIS.fit/score/explain` |
| `baseline.py` | StandardScaler + LogisticRegression boru hattı | `LogRegModel.fit/score` |
| `optimize.py` | 15 MF parametresi + eşiği diferansiyel evrimle ayarlar | Ayarlanmış `MamdaniFIS` |
| `evaluate.py` | Katlar, metrikler, istatistiksel test | `results.json` |
| `plots.py` | Grafikleri çizer, hesap yapmaz | PNG dosyaları |

## 4. Sağlamlık kuralları

Hızlı kodlarken bu altı kurala uyarsak kod dağılmaz.

1. **Ortak arayüz.** Her model `fit(X, y) -> self` ve `score(X) -> np.ndarray (0–100)` metotlarını uygular. `predict(X)` ise `score >= threshold` olarak tanımlanır. Değerlendirme kodu modelin türüne bakmaz.
2. **Kurallar veri olsun, kod olmasın.** Kural tabanı `rules.py` içinde `([("st", "yüksek")], "yüksek")` biçiminde bir listedir. Kural eklemek için tek satır yazılır, çıkarım motoruna dokunulmaz.
3. **Tek ayar kaynağı.** Seed, MF başlangıç değerleri, DE sınırları ve iterasyon sayısı yalnızca `config.yaml` dosyasında durur. Kodun içinde sihirli sayı olmaz.
4. **Vektörize hesap.** Çıkarım tüm hastalar için NumPy matrisleriyle tek seferde yapılır, hasta başına döngü kurulmaz. DE yaklaşık 4.000 kez skor hesaplar. Döngüyle bu dakikalar sürer, vektörize hesapla saniyeler sürer.
5. **Veri sızıntısı yok.** Ölçekleme, MF optimizasyonu ve eşik seçimi her katta yalnızca o katın eğitim verisiyle yapılır. Bunu `test_no_leakage.py` doğrular: optimizasyona verilen indekslerle test indeksleri kesişirse test başarısız olur.
6. **Tekrarlanabilirlik.** Her rastgele işlem (`StratifiedKFold`, DE) config'teki seed'i kullanır. Aynı komut her çalıştırmada aynı `results.json` dosyasını üretmelidir.

**Yazılacak testler (pytest):**

- Üyelik dereceleri her zaman \[0, 1\] aralığındadır. "Orta" teriminin tepe noktasında derece 1 olur.
- Monotonluk: diğer girdiler sabitken ST depresyonu artarsa risk skoru düşmez. Kalp hızı artarsa risk skoru artmaz.
- Bilinen hasta: Bölüm 1'deki örnek hasta riskli çıkar, genç ve sağlıklı bir örnek düşük risk çıkar.
- Hiçbir kural ateşlenmezse skor 50 döner ve sıfıra bölme hatası oluşmaz.
- Aynı seed ile iki çalıştırma birebir aynı metrikleri verir.

## 5. Hızlı kodlama planı (tek kişi)

Kasım'da yazılan `fuzzy_heart.py` prototipi zaten çalışıyor. Sıfırdan yazmıyoruz, onu modüllere bölüyoruz. Tek kişi çalışırken en büyük risk, her şey yarım kalıp hiçbir şeyin uçtan uca çalışmaması. Bu yüzden sıra şu: önce en sade hâliyle uçtan uca çalışan bir sürüm, sonra iyileştirme, en son görsel taraf. Her günün sonunda elinde teslim edilebilir bir şey olur.

| Gün | Sırayla yapılacaklar | Gün sonu çıktısı |
| --- | --- | --- |
| 1 – Çekirdek | 1) Repo iskeleti, `config.yaml`, `requirements.txt` · 2) `data.py` · 3) `membership.py` + testi · 4) `rules.py` + `fis.py` + testi · 5) `baseline.py` · 6) `evaluate.py` içinde `metrics()` ve basit 70/30 ayrımı | Elle kurulmuş FIS ve LR aynı test kümesinde karşılaştırılıyor |
| 2 – İyileştirme | 1) `optimize.py` (DE) · 2) `cross_validate()` ile 5×5 CV, optimizasyon her katın içinde · 3) Wilcoxon testi + `results.json` · 4) `test_no_leakage.py` ve tekrarlanabilirlik testi · 5) `scripts/run_experiment.py` | Tek komut üç modelin tüm sonuçlarını üretiyor |
| 3 – Sunum | 1) `plots.py` (MF, ROC, kural yüzeyi) · 2) `explain()` metodu · 3) `streamlit_app.py` · 4) README · 5) Sonuçları rapora aktarma | Demo, grafikler ve rapor hazır |

**Tek kişi için çalışma kuralları:**

- Bir modül bitmeden sonrakine geçme. Her modülü testiyle birlikte bitir, sonra commit at. Böylece hata çıktığında hangi adımda olduğunu bilirsin.
- 1\. günün sonunda sistem uçtan uca çalışmıyorsa 2. güne geçme. Optimizasyon, çalışan bir temelin üstüne kurulur.
- Zaman daralırsa kesilecekler sırasıyla şunlar: önce Streamlit demosu, sonra kural yüzeyi grafiği, sonra Wilcoxon testi. Çekirdek, CV tablosu ve üyelik fonksiyonu grafikleri kesilmez, çünkü rapor bunlara dayanıyor.
- Her akşam `python scripts/run_experiment.py` çalıştırıp sonuçları prototiple karşılaştır. Beklenen değerler CV'de LR recall yaklaşık %65, optimize FIS recall yaklaşık %80. Birkaç puandan fazla sapma varsa önce hedef çevirmeyi kontrol et. PMLB kopyasında hedef ters kodlu, 1 = sağlıklı.

## 6. Teslim kontrol listesi

- [ ] `pip install -r requirements.txt && python scripts/run_experiment.py` temiz bir ortamda hatasız çalışıyor
- [ ] `pytest` testlerinin hepsi geçiyor
- [ ] Aynı seed ile iki çalıştırma aynı `results.json` dosyasını üretiyor
- [ ] Raporda üç modelin CV tablosu ve recall/accuracy takasının gerekçesi var
- [ ] Üyelik fonksiyonu (elle ve optimize), ROC ve kural yüzeyi grafikleri rapora eklendi
- [ ] Streamlit demosu bir örnek hasta için skoru ve ateşlenen kuralları gösteriyor
- [ ] README dosyasında kurulum, tek komut ve veri kaynağı (UCI + PMLB) yazıyor
- [ ] Sunumda "bulanık sistem doğrulukta neden geride?" sorusuna hazırız: beş girdi kullanıyoruz, amaç recall ve açıklanabilirlik
