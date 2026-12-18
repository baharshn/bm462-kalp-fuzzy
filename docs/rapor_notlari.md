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
