# Rapor notları

Sayılar, aksi yazılmadıkça elle kurulmuş FIS (20 kural) ve tüm veri (303 hasta) içindir.

- **Monotonluk:** Veri kümesindeki hastalarda uçlarda yön korunur (ihlal yok). Ara değerlerde
  centroid yöntemi tam monotonluğu garanti etmez: ST depresyonunda 139 hastada (en fazla 9,0 puan),
  kalp hızında 171 hastada (en fazla 16,0 puan) ters sapma var.
- **Yuvarlama:** Skor 9 ondalığa yuvarlanır; böylece tam 50 alan hastalar aynı kararı alır.
- **Çelişki:** 18 hasta tam 50 alıyor. Hepsinde düşük ve yüksek risk kuralları eşit güçte; hiçbiri
  "kural ateşlenmedi" durumu değil. Sistem bunu belirsiz ("kanıtlar çelişiyor") olarak raporlar
  (`explain()` ile, henüz yazılmadı).
- **Kapsam:** 243 terim birleşiminin 4'ü kural dışı (yaş orta, ST orta, kalp hızı yüksek, tansiyon ve
  kolesterol yüksek değil). Gerçek verideki hiçbir hasta kuralsız kalmıyor; üyelikler örtüştüğü için
  her hastada en az bir kural 0,4 veya daha güçlü ateşleniyor. Yalnızca baskın terimlere bakılırsa
  3 hasta bu birleşimlere denk geliyor. 21. kural denendi; sürümler arası fark CV değişkenliği içinde
  kaldığı ve seçim yanlılığından kaçınmak için eklenmedi.
- **Doğrulama:** `fis.py` scikit-fuzzy ile karşılaştırıldı; kural güçleri aynı, en büyük skor farkı
  0,15 puan (303 gerçek ve 520 rastgele hasta).
- **Kural ağırlıkları:** Denendi (`experiments/kural_agirliklari.py`; 20 kurala 0,3–1,0 arası ağırlık,
  toplam 36 parametre, 5x2 CV). Kullanılmadı: recall'u artırdığına dair kanıt yok ve 20 ek parametre
  getiriyor.

  | 5x2 CV ortalaması | Doğruluk | Recall | F1 | AUC |
  | --- | --- | --- | --- | --- |
  | Elle kurulmuş | %68,6 | %76,8 | 0,690 | 0,777 |
  | Optimize (16 parametre) | %68,2 | %77,5 | 0,687 | 0,774 |
  | Optimize + ağırlık (36) | %69,6 | %75,2 | 0,691 | 0,777 |
  | Fark (36 − 16), ± katlar arası std | +1,4 ± 2,3 puan | −2,3 ± 7,1 puan | +0,004 | +0,003 |

  Farklar katlar arası değişkenlikten küçük. CV bölmesi değişince recall farkının işareti de değişiyor
  (iki ek 5x2 bölmede −0,1 ve +1,9 puan); önceki denemedeki "yaklaşık 4 puan düşüş" doğrulanmadı.
- **Çapraz doğrulama:** 5x5 CV (25 test katı); optimizasyon her katta yalnızca o katın eğitim verisiyle
  yapılır (`tests/test_no_leakage.py`). Kaynak: `python scripts/run_experiment.py` → `results/results.json`.

  | Model | Doğruluk | Recall | Precision | F1 | AUC |
  | --- | --- | --- | --- | --- | --- |
  | Lojistik regresyon | %72,1 | %64,6 | %71,7 | 0,677 | 0,787 |
  | Elle kurulmuş FIS | %68,7 | %76,8 | %62,9 | 0,691 | 0,777 |
  | Optimize FIS | %67,9 | %79,4 | %61,7 | 0,692 | 0,767 |

- **Wilcoxon (eşleştirilmiş katlar):** Optimize FIS − LR: recall +14,8 puan (p < 0,001), doğruluk −4,2 puan
  (p = 0,001), AUC −0,019 (p = 0,025), F1 farkı anlamlı değil (p = 0,11). Optimize − elle kurulmuş:
  recall +2,6 puan (p = 0,017), AUC −0,010 (p = 0,048), doğruluk ve F1 farkı anlamlı değil.
  - Sınırlılık: tekrarlı CV katları bağımsız değildir ve çok sayıda test yapıldı; p değerleri olduğundan
    küçük çıkabilir. 0,05'e yakın sonuçlar kesin kanıt sayılmamalı.
- **Recall kazancının kaynağı:** Kazanç büyük ölçüde karar eşiğinden gelebilir, AUC'de FIS önde değil.
  LR'nin eşiği 50'den 35'e inince aynı CV'de recall %76,2, doğruluk %67,7 oluyor; 30'da %81,7 ve %65,8.
  FIS'in LR'ye göre savunulacak asıl üstünlüğü okunabilir kurallar ve açıklanabilirlik.
  (LR eşikleri CV sonuçları üzerinde tarandı; yalnızca fikir verir.)
- **Üç bölgeli analiz:** Skor < 37,5 düşük, 37,5–62,5 belirsiz, ≥ 62,5 yüksek. Sınırlar risk terimlerinin
  kesişim noktalarıdır, veriye bakılarak seçilmedi. CV test skorları, 5 tekrarın ortalaması:

  | Model | Düşük: hasta payı / hastalık oranı | Belirsiz | Yüksek | Düşük bölgede kalan hasta (138'den) |
  | --- | --- | --- | --- | --- |
  | Lojistik regresyon | %46,3 / %25,5 | %24,0 / %41,2 | %29,7 / %80,2 | 35,8 |
  | Elle kurulmuş FIS | %29,0 / %19,3 | %31,7 / %37,5 | %39,3 / %71,4 | 17,0 |
  | Optimize FIS | %33,6 / %20,4 | %29,2 / %41,0 | %37,2 / %71,8 | 20,8 |

  Düşük bölge güvenli bir "elenebilir" bölgesi değil: FIS'te bile yaklaşık her beş kişiden biri hasta.
