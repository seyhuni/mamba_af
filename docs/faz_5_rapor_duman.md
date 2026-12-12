# Faz 5 raporu: iç test, dış doğrulama, istatistik ve verimlilik

Üretim: `src/faz5_analiz.py`, 2026-12-02 02:56. Tahminler: `src/faz5_run.py` (`data/preds/faz5_smoke/`). Bu fazda hiçbir ayar yapılmadı: her model, kat dışı skorlarından dondurulmuş eşiği ve ortak son işlemi kullanır. Ana sonuç, tohumların olasılık ortalamasıdır. Güven aralıkları: yüzdelik bootstrap, 10.000 yineleme (CPSC2021'de hasta, dış veri tabanlarında kayıt düzeyi). Birinci kanal değerlendirilmiştir. **Duman testi: sonuçlar geçerli değildir.**

| Veri tabanı | Kayıt | Saat |
|---|---|---|
| CPSC2021 | 3 | 0,0 |
| SHDB-AF | 3 | 52,5 |
| LTAFDB | 3 | 42,6 |
| AFDB | 3 | 29,2 |
| NSRDB | 3 | 69,6 |

## 1. Birincil uç noktalar

P1: iç test setinde (CPSC2021, bölüm 0) resmî skor U. P2: SHDB-AF, LTAFDB ve AFDB'de atak düzeyi F1'in aritmetik ortalaması (IoU >= 0,5).

| Model | Tohum | Eşik | P1: U (iç test) | %95 GA | U / tavan | P2: atak F1 (dış) | %95 GA | F1 SHDB-AF | F1 LTAFDB | F1 AFDB |
|---|---|---|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2 | 0,15 | 2,3333 | 1,000 ; 3,000 | 1,000 | 0,7196 | 0,433 ; 0,974 | 0,667 | 0,778 | 0,714 |
| Spiking ağ, ateşleme cezası yok | 1 | 0,35 | 2,3333 | 1,000 ; 3,000 | 1,000 | 0,6503 | 0,472 ; 0,713 | 1,000 | 0,345 | 0,606 |
| Spiking ağ, vuruş başına 2 adım | 1 | 0,30 | 2,3333 | 1,000 ; 3,000 | 1,000 | 0,6085 | 0,300 ; 0,811 | 0,667 | 0,359 | 0,800 |
| Spiking ağ, Mamba'dan damıtma | 1 | 0,25 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,5984 | 0,250 ; 0,778 | 0,667 | 0,343 | 0,786 |
| Spiking ağ, eşik 2,0 | 1 | 0,35 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,5972 | 0,186 ; 0,773 | 0,667 | 0,500 | 0,625 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 2 | 0,30 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,5892 | 0,278 ; 0,764 | 0,667 | 0,244 | 0,857 |
| Spiking ağ, eşik 0,5 | 1 | 0,25 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,5859 | 0,231 ; 0,774 | 0,667 | 0,364 | 0,727 |
| Spiking ağ, vuruş başına 4 adım | 1 | 0,20 | 2,3333 | 1,000 ; 3,000 | 1,000 | 0,5272 | 0,233 ; 0,683 | 0,667 | 0,209 | 0,706 |
| Mamba, RR girdisi | 1 | 0,45 | 1,6667 | 1,000 ; 2,000 | 0,714 | 0,4407 | 0,205 ; 0,800 | 0,500 | 0,222 | 0,600 |
| mamba_layers_b | 1 | 0,30 | 1,1667 | -0,500 ; 2,000 | 0,500 | 0,4385 | 0,256 ; 0,708 | 0,500 | 0,190 | 0,625 |
| Spiking ağ, ateşleme cezası 0,5 | 1 | 0,30 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,4329 | 0,315 ; 0,526 | 0,667 | 0,308 | 0,324 |
| Mamba, çift yönlü | 1 | 0,10 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,3936 | 0,223 ; 0,678 | 0,400 | 0,545 | 0,235 |
| Spiking ağ, tek yönlü | 1 | 0,50 | 1,6667 | 1,000 ; 2,000 | 0,714 | 0,3717 | 0,157 ; 0,564 | 0,333 | 0,255 | 0,526 |
| Mamba, EKG + RR girdisi | 1 | 0,30 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,2469 | 0,133 ; 0,403 | 0,200 | 0,141 | 0,400 |
| RR-LSTM, 8 birim, tek katman | 1 | 0,05 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,2018 | 0,000 ; 0,533 | 0,500 | 0,105 | 0,000 |
| RR-LSTM, 16 birim, tek katman | 1 | 0,40 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,2018 | 0,000 ; 0,533 | 0,500 | 0,105 | 0,000 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | - | - | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,1821 | 0,146 ; 0,480 | 0,015 | 0,103 | 0,429 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 2 | 0,45 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,1738 | 0,167 ; 0,354 | 0,013 | 0,009 | 0,500 |
| RR-LSTM, 32 birim, tek katman | 1 | 0,35 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,1667 | 0,000 ; 0,333 | 0,500 | 0,000 | 0,000 |
| Mamba, ham EKG (Faz 4A birincil) | 2 | 0,30 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,1651 | 0,005 ; 0,467 | 0,400 | 0,095 | 0,000 |
| mamba_layers_a | 1 | 0,35 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,1374 | 0,068 ; 0,426 | 0,143 | 0,103 | 0,167 |
| RR öznitelikleri + XGBoost | 2 | 0,20 | 2,3333 | 1,000 ; 3,000 | 1,000 | 0,1180 | 0,062 ; 0,258 | 0,080 | 0,056 | 0,218 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 2 | 0,35 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,1167 | 0,006 ; 0,403 | 0,250 | 0,100 | 0,000 |
| Yamalı Transformer | 2 | 0,45 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,0886 | 0,051 ; 0,184 | 0,024 | 0,108 | 0,133 |
| RR öznitelikleri + lojistik regresyon | 2 | 0,25 | 2,3333 | 1,000 ; 3,000 | 1,000 | 0,0606 | 0,024 ; 0,257 | 0,000 | 0,057 | 0,125 |
| Mamba, 5 dk bağlam | 1 | 0,55 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,0518 | 0,022 ; 0,254 | 0,030 | 0,058 | 0,067 |
| Mamba, 30 sn bağlam | 1 | 0,50 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,0504 | 0,043 ; 0,138 | 0,015 | 0,006 | 0,130 |
| CNN + çift yönlü GRU | 2 | 0,35 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,0134 | 0,000 ; 0,194 | 0,022 | 0,018 | 0,000 |
| 1B artık CNN, 10 sn pencere | 2 | 0,30 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,0104 | 0,000 ; 0,029 | 0,000 | 0,031 | 0,000 |
| 1B U-Net (Wen ve Kang'dan) | 2 | 0,50 | 1,8333 | -0,500 ; 3,000 | 0,786 | 0,0104 | 0,000 ; 0,054 | 0,021 | 0,010 | 0,000 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 2 | 0,45 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,0048 | 0,000 ; 0,006 | 0,000 | 0,014 | 0,000 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 1 | 0,05 | 1,6667 | -1,000 ; 3,000 | 0,714 | 0,0007 | 0,000 ; 0,010 | 0,002 | 0,000 | 0,000 |

İç test setinde kusursuz tahminin skoru: 2,3333. AFDB'de sinyali olmayan iki kayıt yalnızca RR girdili modellerde puanlanır (plan bölüm 2).

## 2. Önceden tanımlı testler (plan bölüm 10)

### 2.1 H1: Mamba (tam bağlam) - Mamba (30 sn bağlam); Mamba (tam bağlam) - en iyi temel model (Holm, 4 test)

| Karşılaştırma | Uç nokta | Fark | %95 GA | p | p (Holm) |
|---|---|---|---|---|---|
| Mamba, ham EKG (Faz 4A birincil) - Mamba, 30 sn bağlam | P1 | 0,000 | 0,000 ; 0,000 | 1,000 | 1,000 |
| Mamba, ham EKG (Faz 4A birincil) - Mamba, 30 sn bağlam | P2 | 0,115 | -0,040 ; 0,418 | 0,392 | 1,000 |
| Mamba, ham EKG (Faz 4A birincil) - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | P1 | -0,500 | -1,500 ; 0,000 | 0,489 | 1,000 |
| Mamba, ham EKG (Faz 4A birincil) - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | P2 | -0,554 | -0,740 ; -0,300 | < 0,001 | < 0,001 |

### 2.2 H2: Mamba (tam bağlam) - her temel model, P2 (Holm, 10 test)

| Temel model | Fark (Mamba - temel) | %95 GA | p | p (Holm) |
|---|---|---|---|---|
| RR öznitelikleri + XGBoost | 0,047 | -0,150 ; 0,276 | 0,870 | 1,000 |
| RR öznitelikleri + lojistik regresyon | 0,104 | -0,134 ; 0,353 | 0,530 | 1,000 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,554 | -0,740 ; -0,300 | < 0,001 | < 0,001 |
| 1B artık CNN, 10 sn pencere | 0,155 | 0,005 ; 0,467 | 0,022 | 0,194 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | -0,009 | -0,200 ; 0,267 | 0,447 | 1,000 |
| CNN + çift yönlü GRU | 0,152 | 0,000 ; 0,405 | 0,061 | 0,368 |
| Yamalı Transformer | 0,076 | -0,058 ; 0,349 | 0,454 | 1,000 |
| 1B U-Net (Wen ve Kang'dan) | 0,155 | 0,005 ; 0,449 | 0,022 | 0,194 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,160 | 0,005 ; 0,467 | 0,022 | 0,194 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | -0,017 | -0,292 ; 0,015 | 0,289 | 1,000 |

### 2.3 H3: spiking ağ - en iyi sürekli model (RR-LSTM), P2; tek yönlü, sınır -0,05

Fark: -0,130 (iki yönlü %95 GA -0,347 ; -0,032); tek yönlü %95 alt sınır: -0,320. Sınır -0,05: **eşdeğerlik altı olmama gösterilemedi**.

## 3. Veri tabanı bazında atak ve süre düzeyi sonuçlar

### CPSC2021

| Model | Atak F1 | %95 GA | Duyarlılık | PÖD | Referans atak | Tahmin atak | Uç nokta F1 (±5 sn) | Süre F1 | Süre duyarlılığı | Süre özgüllüğü | AF yükü OMH (yp) | Yanlılık ± SS (yp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 2 | 2 | 1,000 | 0,999 | 1,000 | 0,997 | 0,12 | 0,12 ± 0,17 |
| Spiking ağ, ateşleme cezası yok | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 2 | 2 | 1,000 | 0,999 | 1,000 | 0,997 | 0,12 | 0,12 ± 0,17 |
| Spiking ağ, vuruş başına 2 adım | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 2 | 2 | 1,000 | 0,999 | 1,000 | 0,997 | 0,12 | 0,12 ± 0,17 |
| Spiking ağ, Mamba'dan damıtma | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,954 | 0,971 | 0,894 | 5,25 | 1,64 ± 6,19 |
| Spiking ağ, eşik 2,0 | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,962 | 1,000 | 0,871 | 4,35 | 4,35 ± 5,90 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,969 | 1,000 | 0,894 | 3,56 | 3,56 ± 4,78 |
| Spiking ağ, eşik 0,5 | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,876 | 0,991 | 0,556 | 15,46 | 14,29 ± 21,20 |
| Spiking ağ, vuruş başına 4 adım | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 2 | 2 | 1,000 | 0,999 | 1,000 | 0,997 | 0,12 | 0,12 ± 0,17 |
| Mamba, RR girdisi | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 2 | 2 | 0,750 | 0,918 | 0,849 | 0,997 | 9,95 | -9,70 ± 13,98 |
| mamba_layers_b | 0,571 | 0,000 ; 0,800 | 1,000 | 0,400 | 2 | 5 | 0,571 | 0,760 | 0,871 | 0,309 | 31,33 | 14,69 ± 39,53 |
| Spiking ağ, ateşleme cezası 0,5 | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,969 | 1,000 | 0,894 | 3,56 | 3,56 ± 4,78 |
| Mamba, çift yönlü | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,874 | 1,000 | 0,529 | 15,76 | 15,76 ± 22,02 |
| Spiking ağ, tek yönlü | 0,500 | 0,500 ; 0,500 | 0,500 | 0,500 | 2 | 2 | 0,750 | 0,833 | 0,715 | 0,997 | 18,53 | -18,53 ± 23,66 |
| Mamba, EKG + RR girdisi | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,932 | 0,993 | 0,774 | 8,06 | 7,13 ± 10,84 |
| RR-LSTM, 8 birim, tek katman | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| RR-LSTM, 16 birim, tek katman | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 2 | 4 | 0,667 | 0,811 | 1,000 | 0,235 | 25,59 | 25,59 ± 35,93 |
| RR-LSTM, 32 birim, tek katman | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| Mamba, ham EKG (Faz 4A birincil) | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 2 | 4 | 0,667 | 0,786 | 1,000 | 0,106 | 29,92 | 29,92 ± 42,05 |
| mamba_layers_a | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| RR öznitelikleri + XGBoost | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 2 | 2 | 1,000 | 0,999 | 1,000 | 0,997 | 0,12 | 0,12 ± 0,17 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 2 | 4 | 0,667 | 0,786 | 1,000 | 0,109 | 29,82 | 29,82 ± 41,91 |
| Yamalı Transformer | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| RR öznitelikleri + lojistik regresyon | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 2 | 2 | 1,000 | 0,999 | 1,000 | 0,997 | 0,12 | 0,12 ± 0,17 |
| Mamba, 5 dk bağlam | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 0,993 | 0,021 | 33,01 | 32,28 ± 46,43 |
| Mamba, 30 sn bağlam | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 2 | 4 | 0,667 | 0,786 | 1,000 | 0,109 | 29,82 | 29,82 ± 41,91 |
| CNN + çift yönlü GRU | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| 1B artık CNN, 10 sn pencere | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |
| 1B U-Net (Wen ve Kang'dan) | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 2 | 4 | 0,667 | 0,873 | 0,998 | 0,526 | 15,97 | 15,74 ± 22,25 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,757 | 0,980 | 0,000 | 34,55 | 32,11 ± 48,03 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,800 | 0,000 ; 1,000 | 1,000 | 0,667 | 2 | 3 | 0,800 | 0,766 | 1,000 | 0,000 | 33,46 | 33,46 ± 47,05 |

### SHDB-AF

| Model | Atak F1 | %95 GA | Duyarlılık | PÖD | Referans atak | Tahmin atak | Uç nokta F1 (±5 sn) | Süre F1 | Süre duyarlılığı | Süre özgüllüğü | AF yükü OMH (yp) | Yanlılık ± SS (yp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 1 | 2 | 0,667 | 1,000 | 1,000 | 1,000 | 0,00 | 0,00 ± 0,01 |
| Spiking ağ, ateşleme cezası yok | 1,000 | 1,000 ; 1,000 | 1,000 | 1,000 | 1 | 1 | 1,000 | 1,000 | 1,000 | 1,000 | 0,00 | 0,00 ± 0,00 |
| Spiking ağ, vuruş başına 2 adım | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 1 | 2 | 0,667 | 1,000 | 1,000 | 1,000 | 0,00 | 0,00 ± 0,00 |
| Spiking ağ, Mamba'dan damıtma | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 1 | 2 | 0,333 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,01 |
| Spiking ağ, eşik 2,0 | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 1 | 2 | 0,333 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,00 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 1 | 2 | 0,667 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,00 |
| Spiking ağ, eşik 0,5 | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 1 | 2 | 0,333 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,00 |
| Spiking ağ, vuruş başına 4 adım | 0,667 | 0,000 ; 1,000 | 1,000 | 0,500 | 1 | 2 | 0,667 | 1,000 | 1,000 | 1,000 | 0,00 | 0,00 ± 0,00 |
| Mamba, RR girdisi | 0,500 | 0,000 ; 1,000 | 1,000 | 0,333 | 1 | 3 | 0,500 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,00 |
| mamba_layers_b | 0,500 | 0,000 ; 1,000 | 1,000 | 0,333 | 1 | 3 | 0,500 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,00 |
| Spiking ağ, ateşleme cezası 0,5 | 0,667 | 0,667 ; 0,667 | 1,000 | 0,500 | 1 | 2 | 0,333 | 1,000 | 1,000 | 1,000 | 0,00 | 0,00 ± 0,01 |
| Mamba, çift yönlü | 0,400 | 0,000 ; 1,000 | 1,000 | 0,250 | 1 | 4 | 0,200 | 1,000 | 1,000 | 1,000 | 0,02 | 0,02 ± 0,02 |
| Spiking ağ, tek yönlü | 0,333 | 0,000 ; 0,667 | 1,000 | 0,200 | 1 | 5 | 0,167 | 1,000 | 1,000 | 1,000 | 0,02 | 0,02 ± 0,02 |
| Mamba, EKG + RR girdisi | 0,200 | 0,000 ; 0,500 | 1,000 | 0,111 | 1 | 9 | 0,200 | 0,999 | 1,000 | 0,999 | 0,05 | 0,05 ± 0,04 |
| RR-LSTM, 8 birim, tek katman | 0,500 | 0,000 ; 1,000 | 1,000 | 0,333 | 1 | 3 | 0,250 | 0,516 | 1,000 | 0,000 | 69,50 | 69,50 ± 43,14 |
| RR-LSTM, 16 birim, tek katman | 0,500 | 0,000 ; 1,000 | 1,000 | 0,333 | 1 | 3 | 0,250 | 0,516 | 1,000 | 0,000 | 69,50 | 69,50 ± 43,14 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,015 | 0,000 ; 0,143 | 1,000 | 0,008 | 1 | 133 | 0,015 | 0,966 | 1,000 | 0,963 | 1,93 | 1,93 ± 2,25 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,013 | 0,000 ; 0,250 | 1,000 | 0,006 | 1 | 159 | 0,013 | 0,972 | 1,000 | 0,970 | 1,49 | 1,49 ± 2,02 |
| RR-LSTM, 32 birim, tek katman | 0,500 | 0,000 ; 1,000 | 1,000 | 0,333 | 1 | 3 | 0,250 | 0,516 | 1,000 | 0,000 | 69,50 | 69,50 ± 43,14 |
| Mamba, ham EKG (Faz 4A birincil) | 0,400 | 0,000 ; 0,500 | 1,000 | 0,250 | 1 | 4 | 0,400 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,01 |
| mamba_layers_a | 0,143 | 0,000 ; 0,286 | 1,000 | 0,077 | 1 | 13 | 0,143 | 0,999 | 1,000 | 0,999 | 0,06 | 0,06 ± 0,04 |
| RR öznitelikleri + XGBoost | 0,080 | 0,000 ; 0,500 | 1,000 | 0,042 | 1 | 24 | 0,080 | 0,998 | 1,000 | 0,998 | 0,14 | 0,13 ± 0,11 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,250 | 0,000 ; 0,500 | 1,000 | 0,143 | 1 | 7 | 0,250 | 0,999 | 1,000 | 0,999 | 0,05 | 0,05 ± 0,05 |
| Yamalı Transformer | 0,024 | 0,000 ; 0,167 | 1,000 | 0,012 | 1 | 81 | 0,024 | 0,955 | 1,000 | 0,950 | 2,61 | 2,61 ± 2,74 |
| RR öznitelikleri + lojistik regresyon | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 1 | 35 | 0,056 | 0,997 | 1,000 | 0,997 | 0,30 | 0,29 ± 0,39 |
| Mamba, 5 dk bağlam | 0,030 | 0,000 ; 0,500 | 1,000 | 0,015 | 1 | 65 | 0,030 | 0,946 | 1,000 | 0,939 | 2,98 | 2,98 ± 4,18 |
| Mamba, 30 sn bağlam | 0,015 | 0,000 ; 0,091 | 1,000 | 0,008 | 1 | 130 | 0,015 | 0,979 | 1,000 | 0,978 | 1,10 | 1,10 ± 1,31 |
| CNN + çift yönlü GRU | 0,022 | 0,000 ; 0,286 | 1,000 | 0,011 | 1 | 90 | 0,022 | 0,968 | 1,000 | 0,965 | 1,72 | 1,72 ± 2,37 |
| 1B artık CNN, 10 sn pencere | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 1 | 667 | 0,003 | 0,909 | 0,999 | 0,895 | 5,57 | 5,57 ± 5,82 |
| 1B U-Net (Wen ve Kang'dan) | 0,021 | 0,000 ; 0,154 | 1,000 | 0,011 | 1 | 94 | 0,021 | 0,994 | 1,000 | 0,993 | 0,42 | 0,42 ± 0,24 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 1 | 602 | 0,003 | 0,915 | 1,000 | 0,902 | 4,83 | 4,83 ± 6,00 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,002 | 0,000 ; 0,029 | 1,000 | 0,001 | 1 | 1005 | 0,001 | 0,542 | 1,000 | 0,098 | 57,40 | 57,40 ± 38,06 |

### LTAFDB

| Model | Atak F1 | %95 GA | Duyarlılık | PÖD | Referans atak | Tahmin atak | Uç nokta F1 (±5 sn) | Süre F1 | Süre duyarlılığı | Süre özgüllüğü | AF yükü OMH (yp) | Yanlılık ± SS (yp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,778 | 0,750 ; 1,000 | 0,636 | 1,000 | 11 | 7 | 0,667 | 1,000 | 1,000 | 1,000 | 0,01 | 0,01 ± 0,01 |
| Spiking ağ, ateşleme cezası yok | 0,345 | 0,000 ; 0,417 | 0,455 | 0,278 | 11 | 18 | 0,483 | 0,998 | 0,997 | 1,000 | 0,09 | -0,09 ± 0,10 |
| Spiking ağ, vuruş başına 2 adım | 0,359 | 0,100 ; 0,632 | 0,636 | 0,250 | 11 | 28 | 0,256 | 0,997 | 0,996 | 0,999 | 0,10 | -0,10 ± 0,13 |
| Spiking ağ, Mamba'dan damıtma | 0,343 | 0,000 ; 0,522 | 0,545 | 0,250 | 11 | 24 | 0,200 | 0,998 | 0,997 | 0,998 | 0,08 | -0,01 ± 0,10 |
| Spiking ağ, eşik 2,0 | 0,500 | 0,000 ; 0,632 | 0,545 | 0,462 | 11 | 13 | 0,500 | 0,999 | 0,999 | 0,999 | 0,05 | 0,01 ± 0,06 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,244 | 0,000 ; 0,435 | 0,455 | 0,167 | 11 | 30 | 0,268 | 0,996 | 0,992 | 0,999 | 0,23 | -0,23 ± 0,16 |
| Spiking ağ, eşik 0,5 | 0,364 | 0,000 ; 0,571 | 0,545 | 0,273 | 11 | 22 | 0,182 | 0,997 | 0,995 | 0,999 | 0,11 | -0,11 ± 0,08 |
| Spiking ağ, vuruş başına 4 adım | 0,209 | 0,000 ; 0,304 | 0,636 | 0,125 | 11 | 56 | 0,164 | 0,994 | 0,995 | 0,995 | 0,20 | 0,02 ± 0,24 |
| Mamba, RR girdisi | 0,222 | 0,000 ; 1,000 | 0,364 | 0,160 | 11 | 25 | 0,139 | 0,997 | 0,995 | 0,999 | 0,14 | -0,12 ± 0,19 |
| mamba_layers_b | 0,190 | 0,000 ; 1,000 | 0,364 | 0,129 | 11 | 31 | 0,167 | 0,995 | 0,993 | 0,998 | 0,28 | -0,11 ± 0,35 |
| Spiking ağ, ateşleme cezası 0,5 | 0,308 | 0,000 ; 0,444 | 0,545 | 0,214 | 11 | 28 | 0,256 | 0,997 | 0,997 | 0,998 | 0,14 | 0,04 ± 0,15 |
| Mamba, çift yönlü | 0,545 | 0,000 ; 1,000 | 0,545 | 0,545 | 11 | 11 | 0,545 | 0,999 | 0,999 | 1,000 | 0,03 | -0,01 ± 0,04 |
| Spiking ağ, tek yönlü | 0,255 | 0,000 ; 0,400 | 0,545 | 0,167 | 11 | 36 | 0,170 | 0,997 | 0,996 | 0,998 | 0,12 | -0,04 ± 0,14 |
| Mamba, EKG + RR girdisi | 0,141 | 0,000 ; 0,417 | 0,455 | 0,083 | 11 | 60 | 0,169 | 0,995 | 0,991 | 0,999 | 0,34 | -0,19 ± 0,36 |
| RR-LSTM, 8 birim, tek katman | 0,105 | 0,000 ; 1,000 | 0,091 | 0,125 | 11 | 8 | 0,158 | 0,607 | 1,000 | 0,000 | 65,94 | 65,94 ± 46,63 |
| RR-LSTM, 16 birim, tek katman | 0,105 | 0,000 ; 1,000 | 0,091 | 0,125 | 11 | 8 | 0,158 | 0,607 | 1,000 | 0,000 | 65,94 | 65,94 ± 46,63 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,103 | 0,000 ; 1,000 | 0,636 | 0,056 | 11 | 125 | 0,088 | 0,984 | 1,000 | 0,975 | 3,27 | 3,27 ± 4,61 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,009 | 0,000 ; 0,556 | 0,455 | 0,004 | 11 | 1116 | 0,011 | 0,771 | 0,633 | 0,993 | 13,44 | -11,53 ± 17,81 |
| RR-LSTM, 32 birim, tek katman | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 11 | 196 | 0,014 | 0,602 | 0,986 | 0,000 | 66,40 | 65,47 ± 47,29 |
| Mamba, ham EKG (Faz 4A birincil) | 0,095 | 0,000 ; 1,000 | 0,364 | 0,055 | 11 | 73 | 0,060 | 0,988 | 0,992 | 0,989 | 1,72 | 1,17 ± 2,26 |
| mamba_layers_a | 0,103 | 0,000 ; 1,000 | 0,182 | 0,071 | 11 | 28 | 0,103 | 0,992 | 0,989 | 0,997 | 0,74 | -0,01 ± 0,91 |
| RR öznitelikleri + XGBoost | 0,056 | 0,000 ; 0,075 | 0,455 | 0,030 | 11 | 168 | 0,073 | 0,984 | 0,994 | 0,980 | 0,98 | 0,74 ± 1,13 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,100 | 0,000 ; 1,000 | 0,364 | 0,058 | 11 | 69 | 0,075 | 0,988 | 0,991 | 0,988 | 1,75 | 1,19 ± 2,30 |
| Yamalı Transformer | 0,108 | 0,000 ; 0,375 | 0,364 | 0,063 | 11 | 63 | 0,095 | 0,987 | 0,987 | 0,990 | 1,70 | 0,83 ± 2,11 |
| RR öznitelikleri + lojistik regresyon | 0,057 | 0,000 ; 0,073 | 0,455 | 0,030 | 11 | 165 | 0,057 | 0,983 | 0,997 | 0,975 | 1,32 | 1,19 ± 1,23 |
| Mamba, 5 dk bağlam | 0,058 | 0,000 ; 0,400 | 0,364 | 0,032 | 11 | 126 | 0,044 | 0,986 | 0,992 | 0,985 | 2,20 | 1,68 ± 2,92 |
| Mamba, 30 sn bağlam | 0,006 | 0,000 ; 0,276 | 0,364 | 0,003 | 11 | 1422 | 0,004 | 0,870 | 0,788 | 0,981 | 9,68 | -4,76 ± 11,91 |
| CNN + çift yönlü GRU | 0,018 | 0,000 ; 0,571 | 0,364 | 0,009 | 11 | 431 | 0,023 | 0,796 | 0,682 | 0,976 | 14,00 | -7,63 ± 17,45 |
| 1B artık CNN, 10 sn pencere | 0,031 | 0,000 ; 0,088 | 0,364 | 0,016 | 11 | 246 | 0,062 | 0,023 | 0,012 | 0,976 | 36,33 | -30,74 ± 49,05 |
| 1B U-Net (Wen ve Kang'dan) | 0,010 | 0,000 ; 0,057 | 0,091 | 0,005 | 11 | 189 | 0,030 | 0,039 | 0,020 | 0,985 | 35,33 | -31,41 ± 47,84 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,014 | 0,000 ; 0,019 | 0,455 | 0,007 | 11 | 688 | 0,019 | 0,026 | 0,015 | 0,887 | 39,94 | -26,71 ± 51,82 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 11 | 1834 | 0,002 | 0,265 | 0,336 | 0,073 | 85,35 | 40,11 ± 76,49 |

### AFDB

| Model | Atak F1 | %95 GA | Duyarlılık | PÖD | Referans atak | Tahmin atak | Uç nokta F1 (±5 sn) | Süre F1 | Süre duyarlılığı | Süre özgüllüğü | AF yükü OMH (yp) | Yanlılık ± SS (yp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,714 | 0,462 ; 1,000 | 0,714 | 0,714 | 14 | 14 | 0,643 | 0,986 | 0,981 | 0,999 | 0,17 | -0,08 ± 0,21 |
| Spiking ağ, ateşleme cezası yok | 0,606 | 0,333 ; 0,800 | 0,714 | 0,526 | 14 | 19 | 0,667 | 0,985 | 0,982 | 0,999 | 0,18 | -0,05 ± 0,21 |
| Spiking ağ, vuruş başına 2 adım | 0,800 | 0,727 ; 1,000 | 0,857 | 0,750 | 14 | 16 | 0,700 | 0,988 | 0,983 | 0,999 | 0,07 | -0,06 ± 0,09 |
| Spiking ağ, Mamba'dan damıtma | 0,786 | 0,500 ; 0,857 | 0,786 | 0,786 | 14 | 14 | 0,536 | 0,982 | 0,986 | 0,998 | 0,09 | 0,05 ± 0,08 |
| Spiking ağ, eşik 2,0 | 0,625 | 0,429 ; 0,800 | 0,714 | 0,556 | 14 | 18 | 0,531 | 0,985 | 0,980 | 0,999 | 0,17 | -0,08 ± 0,21 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,857 | 0,667 ; 1,000 | 0,857 | 0,857 | 14 | 14 | 0,821 | 0,988 | 0,983 | 1,000 | 0,14 | -0,08 ± 0,18 |
| Spiking ağ, eşik 0,5 | 0,727 | 0,500 ; 0,778 | 0,857 | 0,632 | 14 | 19 | 0,576 | 0,985 | 0,981 | 0,999 | 0,10 | -0,06 ± 0,12 |
| Spiking ağ, vuruş başına 4 adım | 0,706 | 0,667 ; 1,000 | 0,857 | 0,600 | 14 | 20 | 0,618 | 0,985 | 0,982 | 0,999 | 0,18 | -0,04 ± 0,22 |
| Mamba, RR girdisi | 0,600 | 0,381 ; 0,875 | 0,857 | 0,462 | 14 | 26 | 0,550 | 0,981 | 0,977 | 0,999 | 0,15 | -0,06 ± 0,19 |
| mamba_layers_b | 0,625 | 0,625 ; 0,625 | 0,833 | 0,500 | 6 | 10 | 0,562 | 0,719 | 0,636 | 0,999 | 0,26 | -0,26 ± 0,00 |
| Spiking ağ, ateşleme cezası 0,5 | 0,324 | 0,222 ; 0,667 | 0,429 | 0,261 | 14 | 23 | 0,243 | 0,950 | 0,976 | 0,995 | 0,53 | 0,32 ± 0,67 |
| Mamba, çift yönlü | 0,235 | 0,235 ; 0,235 | 0,333 | 0,182 | 6 | 11 | 0,353 | 0,504 | 0,353 | 0,999 | 0,67 | -0,67 ± 0,00 |
| Spiking ağ, tek yönlü | 0,526 | 0,250 ; 0,824 | 0,714 | 0,417 | 14 | 24 | 0,395 | 0,980 | 0,978 | 0,999 | 0,07 | -0,02 ± 0,09 |
| Mamba, EKG + RR girdisi | 0,400 | 0,400 ; 0,400 | 0,667 | 0,286 | 6 | 14 | 0,450 | 0,773 | 0,671 | 0,999 | 0,29 | -0,29 ± 0,00 |
| RR-LSTM, 8 birim, tek katman | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 14 | 3 | 0,000 | 0,118 | 1,000 | 0,000 | 93,85 | 93,85 ± 7,36 |
| RR-LSTM, 16 birim, tek katman | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 14 | 3 | 0,000 | 0,118 | 1,000 | 0,000 | 93,85 | 93,85 ± 7,36 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,429 | 0,429 ; 0,429 | 0,500 | 0,375 | 6 | 8 | 0,500 | 0,779 | 0,679 | 0,999 | 0,29 | -0,29 ± 0,00 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,500 | 0,500 ; 0,500 | 0,833 | 0,357 | 6 | 14 | 0,500 | 0,816 | 0,735 | 0,999 | 0,22 | -0,22 ± 0,00 |
| RR-LSTM, 32 birim, tek katman | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 14 | 5 | 0,000 | 0,118 | 1,000 | 0,000 | 93,84 | 93,84 ± 7,35 |
| Mamba, ham EKG (Faz 4A birincil) | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 6 | 2 | 0,125 | 0,040 | 0,020 | 1,000 | 1,10 | -1,10 ± 0,00 |
| mamba_layers_a | 0,167 | 0,167 ; 0,167 | 0,167 | 0,167 | 6 | 6 | 0,167 | 0,409 | 0,303 | 0,998 | 0,58 | -0,58 ± 0,00 |
| RR öznitelikleri + XGBoost | 0,218 | 0,159 ; 0,500 | 0,857 | 0,125 | 14 | 96 | 0,218 | 0,904 | 0,989 | 0,987 | 1,22 | 1,16 ± 1,64 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 6 | 5 | 0,182 | 0,086 | 0,048 | 0,999 | 0,98 | -0,98 ± 0,00 |
| Yamalı Transformer | 0,133 | 0,133 ; 0,133 | 0,167 | 0,111 | 6 | 9 | 0,067 | 0,437 | 0,542 | 0,989 | 0,54 | 0,54 ± 0,00 |
| RR öznitelikleri + lojistik regresyon | 0,125 | 0,071 ; 0,714 | 0,786 | 0,068 | 14 | 162 | 0,074 | 0,817 | 0,998 | 0,970 | 2,70 | 2,70 ± 3,01 |
| Mamba, 5 dk bağlam | 0,067 | 0,067 ; 0,067 | 0,167 | 0,042 | 6 | 24 | 0,133 | 0,377 | 0,873 | 0,969 | 2,94 | 2,94 ± 0,00 |
| Mamba, 30 sn bağlam | 0,130 | 0,130 ; 0,130 | 0,500 | 0,075 | 6 | 40 | 0,239 | 0,536 | 0,836 | 0,986 | 1,25 | 1,25 ± 0,00 |
| CNN + çift yönlü GRU | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 6 | 4 | 0,100 | 0,359 | 0,225 | 1,000 | 0,84 | -0,84 ± 0,00 |
| 1B artık CNN, 10 sn pencere | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 6 | 2 | 0,000 | 0,000 | 0,000 | 0,999 | 1,06 | -1,06 ± 0,00 |
| 1B U-Net (Wen ve Kang'dan) | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 6 | 3 | 0,000 | 0,037 | 0,020 | 0,999 | 1,04 | -1,04 ± 0,00 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,000 | 0,000 ; 0,000 | 0,000 | - | 6 | 0 | 0,000 | 0,000 | 0,000 | 1,000 | 1,12 | -1,12 ± 0,00 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,000 | 0,000 ; 0,000 | 0,000 | 0,000 | 6 | 45 | 0,000 | 0,022 | 1,000 | 0,016 | 97,33 | 97,33 ± 0,00 |

OMH: ortalama mutlak hata; yp: yüzde puanı. Yanlılık ± SS: kayıt başına (tahmin - referans) AF yükü farkının ortalaması ve standart sapması (Bland-Altman; uyum sınırları yanlılık ± 1,96 SS).

## 4. İç test: kayıt sınıfı ve atak süresine göre duyarlılık

| Model | Kayıt sınıfı doğruluğu | Makro F1 | AF var/yok duyarlılık | AF var/yok özgüllük | < 30 sn | 30 sn - 5 dk | > 5 dk |
|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, ateşleme cezası yok | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, vuruş başına 2 adım | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, Mamba'dan damıtma | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, eşik 2,0 | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, eşik 0,5 | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, vuruş başına 4 adım | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Mamba, RR girdisi | 0,667 | 0,556 | 1,000 | 1,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| mamba_layers_b | 0,333 | 0,222 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, ateşleme cezası 0,5 | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Mamba, çift yönlü | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, tek yönlü | 0,667 | 0,556 | 1,000 | 1,000 | 0,500 (n=2) | - (n=0) | - (n=0) |
| Mamba, EKG + RR girdisi | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| RR-LSTM, 8 birim, tek katman | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| RR-LSTM, 16 birim, tek katman | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| RR-LSTM, 32 birim, tek katman | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Mamba, ham EKG (Faz 4A birincil) | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| mamba_layers_a | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| RR öznitelikleri + XGBoost | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Yamalı Transformer | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| RR öznitelikleri + lojistik regresyon | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Mamba, 5 dk bağlam | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Mamba, 30 sn bağlam | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| CNN + çift yönlü GRU | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| 1B artık CNN, 10 sn pencere | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| 1B U-Net (Wen ve Kang'dan) | 0,667 | 0,333 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,667 | 0,400 | 1,000 | 0,000 | 1,000 (n=2) | - (n=0) | - (n=0) |

## 5. NSRDB: yanlış alarm

| Model | Saat başına tahmin edilen atak | %95 GA | Saat başına yanlış AF dakikası | %95 GA | Süre özgüllüğü |
|---|---|---|---|---|---|
| Spiking ağ, ateşleme cezası 0,5 | 0,032 | 0,000 ; 0,095 | 0,002 | 0,000 ; 0,005 | 1,0000 |
| Spiking ağ, ateşleme cezası yok | 0,080 | 0,000 ; 0,237 | 0,006 | 0,000 ; 0,017 | 0,9999 |
| Mamba, RR girdisi | 0,032 | 0,000 ; 0,050 | 0,015 | 0,000 ; 0,041 | 0,9997 |
| Spiking ağ, eşik 2,0 | 0,176 | 0,000 ; 0,379 | 0,036 | 0,000 ; 0,061 | 0,9994 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,064 | 0,000 ; 0,095 | 0,036 | 0,000 ; 0,098 | 0,9994 |
| Spiking ağ, vuruş başına 2 adım | 0,080 | 0,000 ; 0,188 | 0,040 | 0,000 ; 0,115 | 0,9993 |
| Spiking ağ, eşik 0,5 | 0,016 | 0,000 ; 0,047 | 0,043 | 0,000 ; 0,128 | 0,9993 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,016 | 0,000 ; 0,047 | 0,045 | 0,000 ; 0,132 | 0,9993 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,208 | 0,100 ; 0,379 | 0,048 | 0,037 ; 0,064 | 0,9992 |
| Spiking ağ, tek yönlü | 0,208 | 0,000 ; 0,377 | 0,062 | 0,000 ; 0,163 | 0,9990 |
| Yamalı Transformer | 0,144 | 0,050 ; 0,284 | 0,072 | 0,041 ; 0,120 | 0,9988 |
| Spiking ağ, Mamba'dan damıtma | 0,288 | 0,100 ; 0,473 | 0,073 | 0,018 ; 0,133 | 0,9988 |
| CNN + çift yönlü GRU | 0,160 | 0,050 ; 0,331 | 0,073 | 0,013 ; 0,163 | 0,9988 |
| 1B U-Net (Wen ve Kang'dan) | 0,288 | 0,050 ; 0,710 | 0,085 | 0,041 ; 0,166 | 0,9986 |
| RR öznitelikleri + XGBoost | 0,432 | 0,000 ; 0,989 | 0,132 | 0,000 ; 0,337 | 0,9978 |
| Mamba, ham EKG (Faz 4A birincil) | 0,352 | 0,094 ; 0,852 | 0,139 | 0,043 ; 0,317 | 0,9977 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,256 | 0,050 ; 0,568 | 0,146 | 0,041 ; 0,214 | 0,9976 |
| mamba_layers_b | 0,368 | 0,050 ; 0,900 | 0,154 | 0,027 ; 0,388 | 0,9974 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,432 | 0,100 ; 0,852 | 0,158 | 0,047 ; 0,355 | 0,9974 |
| Mamba, çift yönlü | 0,272 | 0,094 ; 0,615 | 0,182 | 0,043 ; 0,450 | 0,9970 |
| Spiking ağ, vuruş başına 4 adım | 0,336 | 0,000 ; 0,518 | 0,187 | 0,000 ; 0,494 | 0,9969 |
| mamba_layers_a | 0,400 | 0,047 ; 1,042 | 0,213 | 0,039 ; 0,532 | 0,9964 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 1,650 | 0,000 ; 3,202 | 0,271 | 0,000 ; 0,441 | 0,9955 |
| Mamba, EKG + RR girdisi | 1,121 | 0,000 ; 2,025 | 0,302 | 0,000 ; 0,700 | 0,9950 |
| Mamba, 5 dk bağlam | 0,913 | 0,050 ; 2,025 | 0,448 | 0,014 ; 0,776 | 0,9925 |
| 1B artık CNN, 10 sn pencere | 3,427 | 0,615 ; 8,852 | 0,551 | 0,082 ; 1,397 | 0,9908 |
| Mamba, 30 sn bağlam | 7,575 | 0,199 ; 20,670 | 2,158 | 0,053 ; 5,751 | 0,9640 |
| RR öznitelikleri + lojistik regresyon | 11,066 | 3,882 ; 15,161 | 3,139 | 0,849 ; 5,114 | 0,9477 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 18,097 | 0,235 ; 51,132 | 57,594 | 53,082 ; 59,992 | 0,0401 |
| RR-LSTM, 32 birim, tek katman | 1,009 | 0,747 ; 1,231 | 59,837 | 59,783 ; 59,879 | 0,0027 |
| RR-LSTM, 8 birim, tek katman | 0,272 | 0,050 ; 0,568 | 59,904 | 59,835 ; 59,942 | 0,0016 |
| RR-LSTM, 16 birim, tek katman | 0,272 | 0,050 ; 0,568 | 59,904 | 59,835 ; 59,942 | 0,0016 |

## 6. Ablasyonlar ve keşifsel karşılaştırmalar (p düzeltilmemiş)

| Karşılaştırma (A - B) | P1 farkı | %95 GA | p | P2 farkı | %95 GA | p |
|---|---|---|---|---|---|---|
| Mamba, 30 sn bağlam - Mamba, ham EKG (Faz 4A birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | -0,115 | -0,418 ; 0,040 | 0,392 |
| Mamba, 5 dk bağlam - Mamba, ham EKG (Faz 4A birincil) | -0,167 | -0,500 ; 0,000 | 0,489 | -0,113 | -0,311 ; 0,030 | 0,807 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) - Mamba, ham EKG (Faz 4A birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | -0,048 | -0,055 ; 0,006 | 0,602 |
| Mamba, RR girdisi - Mamba, ham EKG (Faz 4A birincil) | -0,167 | -1,000 ; 1,500 | 0,508 | 0,276 | 0,105 ; 0,554 | < 0,001 |
| Mamba, EKG + RR girdisi - Mamba, ham EKG (Faz 4A birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | 0,082 | -0,219 ; 0,216 | 0,201 |
| Mamba, çift yönlü - Mamba, ham EKG (Faz 4A birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | 0,229 | 0,078 ; 0,491 | < 0,001 |
| mamba_layers_a - Mamba, ham EKG (Faz 4A birincil) | -0,167 | -0,500 ; 0,000 | 0,489 | -0,028 | -0,094 ; 0,102 | 0,605 |
| mamba_layers_b - Mamba, ham EKG (Faz 4A birincil) | -0,667 | -1,000 ; 0,000 | 0,508 | 0,273 | 0,154 ; 0,510 | < 0,001 |
| Spiking ağ, vuruş başına 2 adım - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,500 | 0,000 ; 1,500 | 0,489 | 0,019 | -0,014 ; 0,145 | 0,335 |
| Spiking ağ, vuruş başına 4 adım - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,500 | 0,000 ; 1,500 | 0,489 | -0,062 | -0,139 ; 0,090 | 0,342 |
| Spiking ağ, eşik 0,5 - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | -0,003 | -0,073 ; 0,036 | 0,726 |
| Spiking ağ, eşik 2,0 - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | 0,008 | -0,092 ; 0,066 | 0,837 |
| Spiking ağ, tek yönlü - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | -0,167 | -1,000 ; 1,500 | 0,508 | -0,218 | -0,391 ; -0,021 | 0,020 |
| Spiking ağ, ateşleme cezası yok - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,500 | 0,000 ; 1,500 | 0,489 | 0,061 | -0,102 ; 0,119 | 0,958 |
| Spiking ağ, ateşleme cezası 0,5 - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | -0,156 | -0,320 ; -0,027 | 0,031 |
| Spiking ağ, Mamba'dan damıtma - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,000 | 0,000 ; 0,000 | 1,000 | 0,009 | -0,058 ; 0,053 | 0,890 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | -0,167 | -0,500 ; 0,000 | 0,489 | -0,589 | -0,755 ; -0,242 | < 0,001 |
| Mamba, ham EKG (Faz 4A birincil) - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,554 | -0,740 ; -0,300 | < 0,001 |
| Mamba, 30 sn bağlam - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,669 | -0,852 ; -0,371 | < 0,001 |
| Mamba, 5 dk bağlam - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -2,000 ; 0,000 | 0,489 | -0,668 | -0,863 ; -0,348 | < 0,001 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,603 | -0,778 ; -0,310 | < 0,001 |
| Mamba, RR girdisi - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -1,000 ; 0,000 | 0,508 | -0,279 | -0,448 ; -0,024 | 0,041 |
| Mamba, EKG + RR girdisi - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,473 | -0,683 ; -0,201 | < 0,001 |
| Mamba, çift yönlü - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,326 | -0,501 ; -0,013 | 0,039 |
| mamba_layers_a - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -2,000 ; 0,000 | 0,489 | -0,582 | -0,737 ; -0,308 | < 0,001 |
| mamba_layers_b - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -1,167 | -1,500 ; -1,000 | < 0,001 | -0,281 | -0,395 ; -0,048 | 0,019 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,130 | -0,347 ; -0,032 | < 0,001 |
| Spiking ağ, vuruş başına 2 adım - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,000 | 0,000 ; 0,000 | 1,000 | -0,111 | -0,332 ; 0,044 | 0,193 |
| Spiking ağ, vuruş başına 4 adım - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,000 | 0,000 ; 0,000 | 1,000 | -0,192 | -0,416 ; -0,065 | < 0,001 |
| Spiking ağ, eşik 0,5 - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,134 | -0,416 ; 0,005 | 0,074 |
| Spiking ağ, eşik 2,0 - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,122 | -0,393 ; -0,056 | < 0,001 |
| Spiking ağ, tek yönlü - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -1,000 ; 0,000 | 0,508 | -0,348 | -0,620 ; -0,148 | < 0,001 |
| Spiking ağ, ateşleme cezası yok - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,000 | 0,000 ; 0,000 | 1,000 | -0,069 | -0,402 ; 0,019 | 0,127 |
| Spiking ağ, ateşleme cezası 0,5 - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,287 | -0,629 ; -0,167 | < 0,001 |
| Spiking ağ, Mamba'dan damıtma - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,500 | -1,500 ; 0,000 | 0,489 | -0,121 | -0,405 ; 0,007 | 0,074 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -2,000 ; 0,000 | 0,489 | -0,719 | -0,895 ; -0,426 | < 0,001 |
| RR-LSTM, 8 birim, tek katman - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -2,000 ; 0,000 | 0,489 | -0,518 | -0,673 ; -0,252 | < 0,001 |
| RR-LSTM, 16 birim, tek katman - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -2,000 ; 0,000 | 0,489 | -0,518 | -0,673 ; -0,252 | < 0,001 |
| RR-LSTM, 32 birim, tek katman - RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | -0,667 | -2,000 ; 0,000 | 0,489 | -0,553 | -0,738 ; -0,417 | < 0,001 |
| RR-LSTM, 8 birim, tek katman - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | -0,167 | -0,500 ; 0,000 | 0,489 | -0,387 | -0,554 ; 0,031 | 0,094 |
| RR-LSTM, 16 birim, tek katman - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | -0,167 | -0,500 ; 0,000 | 0,489 | -0,387 | -0,554 ; 0,031 | 0,094 |
| RR-LSTM, 32 birim, tek katman - Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | -0,167 | -0,500 ; 0,000 | 0,489 | -0,423 | -0,579 ; -0,240 | < 0,001 |

## 7. Duyarlılık analizleri

### 7.1 Etiket kuralları (P2)

| Model | Birincil (AFL yok sayılır) | AFL = AF | AFL = AF dışı | Klinik tanım (30 sn) |
|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,720 | 0,720 | 0,720 | 0,889 |
| Spiking ağ, ateşleme cezası yok | 0,650 | 0,650 | 0,650 | 0,778 |
| Spiking ağ, vuruş başına 2 adım | 0,609 | 0,609 | 0,609 | 0,974 |
| Spiking ağ, Mamba'dan damıtma | 0,598 | 0,598 | 0,598 | 0,927 |
| Spiking ağ, eşik 2,0 | 0,597 | 0,597 | 0,597 | 0,974 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,589 | 0,589 | 0,589 | 0,879 |
| Spiking ağ, eşik 0,5 | 0,586 | 0,586 | 0,586 | 0,949 |
| Spiking ağ, vuruş başına 4 adım | 0,527 | 0,527 | 0,527 | 0,863 |
| Mamba, RR girdisi | 0,441 | 0,441 | 0,441 | 0,881 |
| mamba_layers_b | 0,438 | 0,438 | 0,438 | 0,838 |
| Spiking ağ, ateşleme cezası 0,5 | 0,433 | 0,433 | 0,433 | 0,778 |
| Mamba, çift yönlü | 0,394 | 0,394 | 0,394 | 0,722 |
| Spiking ağ, tek yönlü | 0,372 | 0,372 | 0,372 | 0,927 |
| Mamba, EKG + RR girdisi | 0,247 | 0,247 | 0,247 | 0,775 |
| RR-LSTM, 8 birim, tek katman | 0,202 | 0,202 | 0,202 | 0,241 |
| RR-LSTM, 16 birim, tek katman | 0,202 | 0,202 | 0,202 | 0,241 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,182 | 0,182 | 0,182 | 0,237 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,174 | 0,174 | 0,174 | 0,372 |
| RR-LSTM, 32 birim, tek katman | 0,167 | 0,167 | 0,167 | 0,241 |
| Mamba, ham EKG (Faz 4A birincil) | 0,165 | 0,165 | 0,165 | 0,432 |
| mamba_layers_a | 0,137 | 0,137 | 0,137 | 0,421 |
| RR öznitelikleri + XGBoost | 0,118 | 0,118 | 0,118 | 0,435 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,117 | 0,117 | 0,117 | 0,317 |
| Yamalı Transformer | 0,089 | 0,089 | 0,089 | 0,327 |
| RR öznitelikleri + lojistik regresyon | 0,061 | 0,061 | 0,061 | 0,318 |
| Mamba, 5 dk bağlam | 0,052 | 0,052 | 0,052 | 0,203 |
| Mamba, 30 sn bağlam | 0,050 | 0,050 | 0,050 | 0,296 |
| CNN + çift yönlü GRU | 0,013 | 0,013 | 0,013 | 0,030 |
| 1B artık CNN, 10 sn pencere | 0,010 | 0,010 | 0,010 | 0,062 |
| 1B U-Net (Wen ve Kang'dan) | 0,010 | 0,010 | 0,010 | 0,126 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,005 | 0,005 | 0,005 | 0,026 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,001 | 0,001 | 0,001 | 0,074 |

Klinik tanım: 30 sn'den kısa boşluklar birleştirilir, yalnızca 30 sn ve üzeri ataklar puanlanır (referans ve tahmine aynı işlem).

H3 farkı (spiking ağ - RR-LSTM, P2) duyarlılık koşullarında:

| Koşul | Fark | %95 GA | Tek yönlü %95 alt sınır |
|---|---|---|---|
| AFL = AF | -0,130 | -0,347 ; -0,032 | -0,320 |
| AFL = AF dışı | -0,130 | -0,347 ; -0,032 | -0,320 |
| Klinik tanım | -0,010 | -0,130 ; 0,047 | -0,111 |
| AFDB: ortak kayıtlar | -0,089 | -0,245 ; -0,016 | -0,245 |

### 7.2 Uç nokta toleransı (uç nokta F1; ±2 / ±5 / ±10 sn)

| Model | CPSC2021 | SHDB-AF | LTAFDB | AFDB |
|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 1,000 / 1,000 / 1,000 | 0,667 / 0,667 / 0,667 | 0,556 / 0,667 / 0,667 | 0,536 / 0,643 / 0,714 |
| Spiking ağ, ateşleme cezası yok | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 1,000 | 0,379 / 0,483 / 0,517 | 0,515 / 0,667 / 0,667 |
| Spiking ağ, vuruş başına 2 adım | 1,000 / 1,000 / 1,000 | 0,667 / 0,667 / 0,667 | 0,179 / 0,256 / 0,333 | 0,600 / 0,700 / 0,733 |
| Spiking ağ, Mamba'dan damıtma | 0,800 / 0,800 / 0,800 | 0,333 / 0,333 / 0,667 | 0,171 / 0,200 / 0,371 | 0,250 / 0,536 / 0,643 |
| Spiking ağ, eşik 2,0 | 0,800 / 0,800 / 0,800 | 0,333 / 0,333 / 0,667 | 0,458 / 0,500 / 0,583 | 0,406 / 0,531 / 0,625 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,800 / 0,800 / 0,800 | 0,333 / 0,667 / 0,667 | 0,195 / 0,268 / 0,341 | 0,536 / 0,821 / 0,821 |
| Spiking ağ, eşik 0,5 | 0,800 / 0,800 / 0,800 | 0,333 / 0,333 / 0,667 | 0,182 / 0,182 / 0,273 | 0,303 / 0,576 / 0,697 |
| Spiking ağ, vuruş başına 4 adım | 1,000 / 1,000 / 1,000 | 0,333 / 0,667 / 0,667 | 0,119 / 0,164 / 0,269 | 0,529 / 0,618 / 0,647 |
| Mamba, RR girdisi | 0,750 / 0,750 / 1,000 | 0,250 / 0,500 / 0,500 | 0,083 / 0,139 / 0,194 | 0,425 / 0,550 / 0,575 |
| mamba_layers_b | 0,571 / 0,571 / 0,571 | 0,500 / 0,500 / 0,500 | 0,119 / 0,167 / 0,190 | 0,438 / 0,562 / 0,562 |
| Spiking ağ, ateşleme cezası 0,5 | 0,800 / 0,800 / 0,800 | 0,333 / 0,333 / 0,667 | 0,256 / 0,256 / 0,333 | 0,216 / 0,243 / 0,324 |
| Mamba, çift yönlü | 0,800 / 0,800 / 0,800 | 0,200 / 0,200 / 0,400 | 0,455 / 0,545 / 0,545 | 0,176 / 0,353 / 0,471 |
| Spiking ağ, tek yönlü | 0,750 / 0,750 / 0,750 | 0,167 / 0,167 / 0,167 | 0,085 / 0,170 / 0,191 | 0,158 / 0,395 / 0,579 |
| Mamba, EKG + RR girdisi | 0,800 / 0,800 / 0,800 | 0,100 / 0,200 / 0,200 | 0,099 / 0,169 / 0,169 | 0,400 / 0,450 / 0,550 |
| RR-LSTM, 8 birim, tek katman | 0,800 / 0,800 / 0,800 | 0,250 / 0,250 / 0,250 | 0,158 / 0,158 / 0,263 | 0,000 / 0,000 / 0,000 |
| RR-LSTM, 16 birim, tek katman | 0,800 / 0,800 / 0,800 | 0,250 / 0,250 / 0,250 | 0,158 / 0,158 / 0,263 | 0,000 / 0,000 / 0,000 |
| Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı) | 0,800 / 0,800 / 0,800 | 0,015 / 0,015 / 0,015 | 0,081 / 0,088 / 0,088 | 0,500 / 0,500 / 0,500 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 0,667 / 0,667 / 0,667 | 0,013 / 0,013 / 0,013 | 0,009 / 0,011 / 0,011 | 0,450 / 0,500 / 0,550 |
| RR-LSTM, 32 birim, tek katman | 0,800 / 0,800 / 0,800 | 0,250 / 0,250 / 0,250 | 0,014 / 0,014 / 0,024 | 0,000 / 0,000 / 0,000 |
| Mamba, ham EKG (Faz 4A birincil) | 0,667 / 0,667 / 0,667 | 0,400 / 0,400 / 0,400 | 0,048 / 0,060 / 0,083 | 0,125 / 0,125 / 0,125 |
| mamba_layers_a | 0,800 / 0,800 / 0,800 | 0,143 / 0,143 / 0,143 | 0,103 / 0,103 / 0,103 | 0,167 / 0,167 / 0,167 |
| RR öznitelikleri + XGBoost | 1,000 / 1,000 / 1,000 | 0,080 / 0,080 / 0,080 | 0,061 / 0,073 / 0,095 | 0,182 / 0,218 / 0,236 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 0,667 / 0,667 / 0,667 | 0,250 / 0,250 / 0,250 | 0,062 / 0,075 / 0,087 | 0,091 / 0,182 / 0,182 |
| Yamalı Transformer | 0,800 / 0,800 / 0,800 | 0,024 / 0,024 / 0,024 | 0,081 / 0,095 / 0,108 | 0,000 / 0,067 / 0,133 |
| RR öznitelikleri + lojistik regresyon | 1,000 / 1,000 / 1,000 | 0,028 / 0,056 / 0,056 | 0,028 / 0,057 / 0,091 | 0,040 / 0,074 / 0,114 |
| Mamba, 5 dk bağlam | 0,800 / 0,800 / 0,800 | 0,030 / 0,030 / 0,030 | 0,022 / 0,044 / 0,051 | 0,100 / 0,133 / 0,200 |
| Mamba, 30 sn bağlam | 0,667 / 0,667 / 0,667 | 0,015 / 0,015 / 0,015 | 0,004 / 0,004 / 0,005 | 0,130 / 0,239 / 0,261 |
| CNN + çift yönlü GRU | 0,800 / 0,800 / 0,800 | 0,022 / 0,022 / 0,022 | 0,016 / 0,023 / 0,023 | 0,000 / 0,100 / 0,100 |
| 1B artık CNN, 10 sn pencere | 0,800 / 0,800 / 0,800 | 0,003 / 0,003 / 0,003 | 0,058 / 0,062 / 0,070 | 0,000 / 0,000 / 0,000 |
| 1B U-Net (Wen ve Kang'dan) | 0,667 / 0,667 / 0,667 | 0,021 / 0,021 / 0,021 | 0,015 / 0,030 / 0,045 | 0,000 / 0,000 / 0,111 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 0,800 / 0,800 / 0,800 | 0,003 / 0,003 / 0,003 | 0,013 / 0,019 / 0,021 | 0,000 / 0,000 / 0,000 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,800 / 0,800 / 0,800 | 0,001 / 0,001 / 0,001 | 0,002 / 0,002 / 0,003 | 0,000 / 0,000 / 0,000 |

### 7.3 Son işlem sabitleri (keşifsel; dondurulmuş kural 3 sn / 3 sn)

| Model | Boşluk / en kısa atak | P1 | P2 |
|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 1  snn / 1 sn | 2,3333 | 0,7037 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 3  snn / 3 sn | 2,3333 | 0,7196 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 5  snn / 5 sn | 2,3333 | 0,8490 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 10  snn / 10 sn | 2,3333 | 0,8148 |
| CNN + çift yönlü GRU | 1  snn / 1 sn | 1,6667 | 0,0113 |
| CNN + çift yönlü GRU | 3  snn / 3 sn | 1,6667 | 0,0134 |
| CNN + çift yönlü GRU | 5  snn / 5 sn | 1,6667 | 0,0151 |
| CNN + çift yönlü GRU | 10  snn / 10 sn | 1,6667 | 0,0171 |
| Mamba, ham EKG (Faz 4A birincil) | 1  snn / 1 sn | 1,8333 | 0,1548 |
| Mamba, ham EKG (Faz 4A birincil) | 3  snn / 3 sn | 1,8333 | 0,1651 |
| Mamba, ham EKG (Faz 4A birincil) | 5  snn / 5 sn | 1,6667 | 0,2042 |
| Mamba, ham EKG (Faz 4A birincil) | 10  snn / 10 sn | 1,6667 | 0,2126 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 1  snn / 1 sn | 1,8333 | 0,4154 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 3  snn / 3 sn | 1,8333 | 0,5892 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 5  snn / 5 sn | 2,3333 | 0,7249 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 10  snn / 10 sn | 2,3333 | 0,7400 |

## 8. Verimlilik ve tahmini enerji

Hız: bu fazdaki çıkarımın ölçülen süresinden (model yükleme dahil), tohum başına. Enerji: işlem sayısına dayalı tahmin (plan 14.4, madde 7); spiking ağlarda sayım bu fazın test verisi üzerinde yapıldı; RR-LSTM modellerinde çözümsel.

| Model | P1 | P2 | Hız (saat EKG / sn) | Tepe GPU belleği (MB) | Ateşleme oranı | nJ / vuruş | nJ / vuruş (sızıntı dahil) |
|---|---|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,3333 | 0,7196 | 24,4 | 771 | - | 4826,39 | - |
| Spiking ağ, ateşleme cezası yok | 2,3333 | 0,6503 | 1,6 | 208 | 0,581 | 24,94 | 25,89 |
| Spiking ağ, vuruş başına 2 adım | 2,3333 | 0,6085 | 0,8 | 208 | 0,130 | 15,59 | 17,48 |
| Spiking ağ, Mamba'dan damıtma | 1,8333 | 0,5984 | 1,6 | 208 | 0,130 | 7,90 | 8,85 |
| Spiking ağ, eşik 2,0 | 1,8333 | 0,5972 | 1,7 | 208 | 0,152 | 8,51 | 9,45 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 1,8333 | 0,5892 | 1,6 | 208 | 0,155 | 8,67 | 9,62 |
| Spiking ağ, eşik 0,5 | 1,8333 | 0,5859 | 1,6 | 208 | 0,149 | 8,60 | 9,54 |
| Spiking ağ, vuruş başına 4 adım | 2,3333 | 0,5272 | 0,4 | 208 | 0,131 | 31,39 | 35,18 |
| Mamba, RR girdisi | 1,6667 | 0,4407 | 19,9 | 309 | - | - | - |
| mamba_layers_b | 1,1667 | 0,4385 | 12,1 | 317 | - | - | - |
| Spiking ağ, ateşleme cezası 0,5 | 1,8333 | 0,4329 | 1,6 | 208 | 0,069 | 5,76 | 6,71 |
| Mamba, çift yönlü | 1,8333 | 0,3936 | 9,5 | 2.260 | - | - | - |
| Spiking ağ, tek yönlü | 1,6667 | 0,3717 | 1,6 | 194 | 0,146 | 4,18 | 4,66 |
| Mamba, EKG + RR girdisi | 1,8333 | 0,2469 | 18,1 | 312 | - | - | - |
| RR-LSTM, 8 birim, tek katman | 1,6667 | 0,2018 | 222,9 | 192 | - | 4,89 | - |
| RR-LSTM, 16 birim, tek katman | 1,6667 | 0,2018 | 225,5 | 219 | - | 19,21 | - |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 1,8333 | 0,1738 | 5,9 | 226 | - | - | - |
| RR-LSTM, 32 birim, tek katman | 1,6667 | 0,1667 | 217,9 | 271 | - | 76,10 | - |
| Mamba, ham EKG (Faz 4A birincil) | 1,8333 | 0,1651 | 17,5 | 282 | - | - | - |
| mamba_layers_a | 1,6667 | 0,1374 | 29,4 | 305 | - | - | - |
| RR öznitelikleri + XGBoost | 2,3333 | 0,1180 | 23,7 | 134 | - | - | - |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,8333 | 0,1167 | 17,9 | 2.184 | - | - | - |
| Yamalı Transformer | 1,6667 | 0,0886 | 35,2 | 661 | - | - | - |
| RR öznitelikleri + lojistik regresyon | 2,3333 | 0,0606 | 30,4 | 134 | - | - | - |
| Mamba, 5 dk bağlam | 1,6667 | 0,0518 | 16,9 | 2.205 | - | - | - |
| Mamba, 30 sn bağlam | 1,8333 | 0,0504 | 15,0 | 2.426 | - | - | - |
| CNN + çift yönlü GRU | 1,6667 | 0,0134 | 49,3 | 1.314 | - | - | - |
| 1B artık CNN, 10 sn pencere | 1,6667 | 0,0104 | 22,4 | 192 | - | - | - |
| 1B U-Net (Wen ve Kang'dan) | 1,8333 | 0,0104 | 15,8 | 550 | - | - | - |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 1,6667 | 0,0048 | 23,6 | 369 | - | - | - |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 1,6667 | 0,0007 | 3,0 | 284 | 0,086 | 49,59 | 57,34 |

Parametre sayıları Faz 3, 4A ve 4B raporlarındadır. Saniyelik EKG başına MAC sayımı ve doğruluk-enerji grafiği Faz 6'daki şekillerle birlikte üretilecektir; bu tablo o grafiğin verisidir.

## 9. Tohumlar arası yayılım

| Model | P1 (tohumlar) | P2 (tohumlar) | P1 (olasılık ortalaması) | P2 (olasılık ortalaması) |
|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,3333 / 2,3333 | 0,6797 / 0,6654 | 2,3333 | 0,7196 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 1,8333 / 1,8333 | 0,5495 / 0,3939 | 1,8333 | 0,5892 |
| Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen) | 1,8333 / 1,1667 | 0,0868 / 0,1810 | 1,8333 | 0,1738 |
| Mamba, ham EKG (Faz 4A birincil) | 1,8333 / 1,6667 | 0,3818 / 0,1322 | 1,8333 | 0,1651 |
| RR öznitelikleri + XGBoost | 2,3333 / 2,3333 | 0,1131 / 0,1167 | 2,3333 | 0,1180 |
| Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır) | 1,8333 / 1,6667 | 0,1770 / 0,0654 | 1,8333 | 0,1167 |
| Yamalı Transformer | 1,6667 / 1,6667 | 0,0884 / 0,0365 | 1,6667 | 0,0886 |
| RR öznitelikleri + lojistik regresyon | 2,3333 / 2,3333 | 0,0612 / 0,0606 | 2,3333 | 0,0606 |
| CNN + çift yönlü GRU | 1,6667 / 1,6667 | 0,0829 / 0,0116 | 1,6667 | 0,0134 |
| 1B artık CNN, 10 sn pencere | 1,6667 / 1,6667 | 0,0105 / 0,0121 | 1,6667 | 0,0104 |
| 1B U-Net (Wen ve Kang'dan) | 1,8333 / 1,6667 | 0,0117 / 0,0116 | 1,8333 | 0,0104 |
| Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan) | 1,6667 / 1,6667 | 0,0050 / 0,0041 | 1,6667 | 0,0048 |

## 10. Değerlendirme

_Sonuçlar incelendikten sonra `docs/faz_5_degerlendirme.md` dosyasına yazılacak._
