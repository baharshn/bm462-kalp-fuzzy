# Bulanık mantıkla kalp hastalığı risk tahmini

BM462 dersi projesi. Beş klinik ölçümden (yaş, tansiyon, kolesterol, maksimum kalp hızı, ST depresyonu)
0–100 arası bir risk skoru üreten Mamdani bulanık çıkarım sistemi. Her karar, ateşlenen kurallarla
açıklanır. Elle kurulmuş ve diferansiyel evrimle ayarlanmış sürümleri lojistik regresyonla karşılaştırılır.

Tıbbi teşhis aracı değildir.

## Kurulum

Python 3.11 ile (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Deneyi çalıştırma

```powershell
python scripts/run_experiment.py
```

Yaklaşık bir dakika sürer. Tüm sonuçları `results/results.json` dosyasına, grafikleri `results/*.png`
dosyalarına yazar. Ayarlar ve seed'ler `config.yaml` içindedir; aynı ayarlarla aynı sonuçlar çıkar.

Kural ağırlıkları denemesi: `python experiments/kural_agirliklari.py`

## Demo

```powershell
streamlit run app/streamlit_app.py
```

Optimize sistem `results/results.json` dosyasından okunur; önce deneyi çalıştırın. Dosya yoksa demo
yalnızca elle kurulmuş sistemi gösterir.

## Testler

```powershell
pip install -r requirements-dev.txt
pytest
```

## Sonuçlar (5x5 çapraz doğrulama)

| Model | Doğruluk | Recall | F1 | AUC |
| --- | --- | --- | --- | --- |
| Lojistik regresyon (eşik 50) | %72,1 | %64,6 | 0,677 | 0,787 |
| Lojistik regresyon (ayarlı eşik) | %70,8 | %66,6 | 0,673 | 0,787 |
| Elle kurulmuş FIS | %68,7 | %76,8 | 0,691 | 0,777 |
| Optimize FIS | %67,9 | %79,4 | 0,692 | 0,767 |

Bulanık sistem daha az hasta kaçırır, ama daha çok yanlış alarm verir. Aynı yanlış alarm oranında lojistik
regresyona karşı genel bir üstünlüğü yoktur. Ayrıntılar ve sınırlılıklar: `docs/rapor_notlari.md`.

## Veri

`data/heart_c.tsv.gz`: 303 hasta, UCI Heart Disease (Cleveland) verisinin PMLB kopyası.

- UCI: <https://archive.ics.uci.edu/dataset/45/heart+disease>
- PMLB: <https://github.com/EpistasisLab/pmlb>

**Hedef ters kodludur:** ham dosyada 1 = sağlıklı. `data.py` bunu `y = 1 - target` ile çevirir; kodun geri
kalanında 1 = hasta.

## Yapı

| Yol | İçerik |
| --- | --- |
| `src/heart_fuzzy/` | Veri, üyelik fonksiyonları, kurallar, çıkarım, optimizasyon, değerlendirme, grafikler |
| `scripts/run_experiment.py` | Tüm deneyi çalıştırır |
| `app/streamlit_app.py` | Demo |
| `experiments/` | Ana sonuçlara girmeyen denemeler |
| `reference/fuzzy_heart.py` | İlk prototip |
| `PLAN.md`, `docs/rapor_notlari.md` | Plan ve rapor notları |
