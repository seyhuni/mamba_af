# Faz 4B raporu: spiking sinir ağı ve ablasyonları

Üretim: `src/faz4b_run.py`, 2026-12-02 01:19. Bütün sayılar CPSC2021 geliştirme katlarının (88 hasta) **kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.

Donanım: NVIDIA GeForce RTX 5060 Ti; PyTorch 2.7.1+cu128; float32. Adım ölçeği: 1.0.

Model: sızıntılı tümleştir-ve-ateşle (LIF) nöron katmanları, yumuşak sıfırlama, vekil gradyanla eğitim (`src/af_snn.py`). Birincil modelde girdi vuruş başına üç RR özniteliğidir ve ilk katmana akım olarak verilir; sonraki katmanlar ve okuma katmanı yalnızca ateşlemelerle sürülür; her vuruş bir zaman adımıdır. Son işlem, eşik seçimi, katlar ve skor Faz 3 ile aynıdır. Ablasyonlar, seçilen yapılandırmada tek bir şeyi değiştirir ve ayrıca ayarlanmaz (plan 14.4).

## 1. Kat dışı sonuçlar

| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Spiking ağ, ateşleme cezası yok | 99.585 | 0,35 | 3.000 | 1,8074 | 0,223 | 0,689 | 0,596 | 0,705 | 0,516 | 0,963 | 0,886 |
| Spiking ağ, vuruş başına 4 adım | 99.585 | 0,20 | 1.800 | 1,8059 | 0,286 | 0,689 | 0,487 | 0,737 | 0,363 | 0,947 | 0,848 |
| Spiking ağ, vuruş başına 2 adım | 99.585 | 0,30 | 2.400 | 1,7563 | 0,211 | 0,670 | 0,531 | 0,693 | 0,430 | 0,955 | 0,869 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 99.585 | 0,30 | 1.800 | 1,7289 | 0,181 | 0,659 | 0,490 | 0,671 | 0,387 | 0,943 | 0,870 |
| Spiking ağ, eşik 0,5 | 99.585 | 0,25 | 1.800 | 1,7177 | 0,180 | 0,655 | 0,458 | 0,686 | 0,344 | 0,934 | 0,856 |
| Spiking ağ, Mamba'dan damıtma | 99.585 | 0,25 | 1.800 | 1,7032 | 0,178 | 0,649 | 0,495 | 0,684 | 0,387 | 0,938 | 0,843 |
| Spiking ağ, eşik 2,0 | 99.585 | 0,35 | 2.400 | 1,7029 | 0,179 | 0,649 | 0,528 | 0,670 | 0,436 | 0,953 | 0,866 |
| Spiking ağ, ateşleme cezası 0,5 | 99.585 | 0,30 | 2.400 | 1,6272 | 0,206 | 0,620 | 0,403 | 0,659 | 0,290 | 0,929 | 0,815 |
| Spiking ağ, tek yönlü | 49.793 | 0,50 | 2.400 | 1,4169 | 0,091 | 0,540 | 0,441 | 0,656 | 0,333 | 0,948 | 0,778 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 108.801 | 0,05 | 3.000 | 0,5725 | 0,103 | 0,218 | 0,074 | 0,433 | 0,041 | 0,542 | 0,359 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) (Faz 3) | 1.055.489 | 0,15 | 1.800 | 2,0335 | 0,304 | 0,775 | 0,769 | 0,797 | 0,743 | 0,978 | 0,928 |
| CNN + çift yönlü GRU (Faz 3) | 1.489.473 | 0,35 | 4.000 | 2,0191 | 0,441 | 0,770 | 0,575 | 0,827 | 0,441 | 0,958 | 0,841 |
| Yamalı Transformer (Faz 3) | 1.098.433 | 0,45 | 4.000 | 1,8646 | 0,366 | 0,711 | 0,526 | 0,771 | 0,400 | 0,943 | 0,829 |
| Mamba, ham EKG (Faz 4A birincil) (Faz 4A) | 829.889 | 0,30 | 1.200 | 1,8353 | 0,334 | 0,700 | 0,627 | 0,796 | 0,517 | 0,963 | 0,814 |

Tavan: kusursuz tahminin resmî skoru (2,6228); dondurulmuş son işlem kurallarıyla ulaşılabilecek en yüksek değer 2,4308. Atak eşleşmesi: IoU >= 0,5. PÖD: pozitif öngörü değeri. Faz 3 ve Faz 4A satırları o fazların raporlarından alınmıştır.

## 2. Kat bazında resmî skor

| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |
|---|---|---|---|---|---|
| Spiking ağ, ateşleme cezası yok | 1,8067 | 1,9247 | 1,8514 | 1,3909 | 2,0521 |
| Spiking ağ, vuruş başına 4 adım | 1,7032 | 2,2479 | 1,8752 | 1,3627 | 1,8500 |
| Spiking ağ, vuruş başına 2 adım | 1,7561 | 1,9606 | 1,7439 | 1,3766 | 1,9463 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 1,7750 | 1,7687 | 1,7452 | 1,3936 | 1,9463 |
| Spiking ağ, eşik 0,5 | 1,6904 | 1,8411 | 1,8079 | 1,3747 | 1,8598 |
| Spiking ağ, Mamba'dan damıtma | 1,7240 | 1,8400 | 1,6802 | 1,3811 | 1,8902 |
| Spiking ağ, eşik 2,0 | 1,7057 | 1,8981 | 1,7127 | 1,3750 | 1,8203 |
| Spiking ağ, ateşleme cezası 0,5 | 1,6514 | 1,9385 | 1,5962 | 1,2908 | 1,6614 |
| Spiking ağ, tek yönlü | 1,5255 | 1,3606 | 1,4780 | 1,2661 | 1,4158 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,7099 | 0,4669 | 0,6006 | 0,4306 | 0,6165 |

## 3. Atak süresine göre atak duyarlılığı

| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |
|---|---|---|---|
| Spiking ağ, ateşleme cezası yok | 0,416 (n=418) | 0,896 (n=280) | 0,983 (n=240) |
| Spiking ağ, vuruş başına 4 adım | 0,450 (n=418) | 0,957 (n=280) | 0,979 (n=240) |
| Spiking ağ, vuruş başına 2 adım | 0,392 (n=418) | 0,889 (n=280) | 0,988 (n=240) |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,347 (n=418) | 0,886 (n=280) | 0,983 (n=240) |
| Spiking ağ, eşik 0,5 | 0,376 (n=418) | 0,893 (n=280) | 0,983 (n=240) |
| Spiking ağ, Mamba'dan damıtma | 0,373 (n=418) | 0,893 (n=280) | 0,983 (n=240) |
| Spiking ağ, eşik 2,0 | 0,364 (n=418) | 0,864 (n=280) | 0,975 (n=240) |
| Spiking ağ, ateşleme cezası 0,5 | 0,344 (n=418) | 0,857 (n=280) | 0,975 (n=240) |
| Spiking ağ, tek yönlü | 0,313 (n=418) | 0,921 (n=280) | 0,942 (n=240) |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,036 (n=418) | 0,654 (n=280) | 0,867 (n=240) |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) (Faz 3) | 0,589 (n=418) | 0,939 (n=280) | 0,996 (n=240) |
| CNN + çift yönlü GRU (Faz 3) | 0,679 (n=418) | 0,968 (n=280) | 0,921 (n=240) |
| Yamalı Transformer (Faz 3) | 0,593 (n=418) | 0,957 (n=280) | 0,863 (n=240) |
| Mamba, ham EKG (Faz 4A birincil) (Faz 4A) | 0,596 (n=418) | 0,946 (n=280) | 0,971 (n=240) |

## 4. Birincil modelin araması (kat 1 ve 2 doğrulama; 12 yapılandırma, plan sınırı 12)

Izgara, hiçbir spiking ağ sonucu görülmeden önce yazıldı (`configs/faz4b.json`). Temel yapılandırma: `{"input": "rr", "batch": 128, "seq_beats": 128, "lr": 0.002, "wd": 0.01, "pat_balance": true, "infer_batch": 64, "rate_reg": 0.1, "model": {"hidden": 128, "layers": 2, "beta": 0.9, "v_th": 1.0, "bidir": true, "rec": true, "drop": 0.1, "sim_steps": 1}}`

| No | Temel yapılandırmadan fark | Parametre | Kat dışı U (kat 1-2) | Ateşleme oranı | nJ / vuruş | Öğrenmeyen koşu |
|---|---|---|---|---|---|---|
| 0 | `{}` | 99.585 | 1,6443 | 0,184 | 10,01 | 0 |
| 1 | `{"model": {"hidden": 256}}` | 395.777 | 1,7216 | 0,138 | 26,58 | 0 |
| 2 | `{"model": {"layers": 3}}` | 165.121 | 1,6739 | 0,231 | 11,64 | 0 |
| 3 | `{"model": {"layers": 1}}` | 34.049 | 1,5995 | 0,107 | 6,70 | 0 |
| 4 | `{"model": {"beta": 0.8}}` | 99.585 | 1,8011 **(seçildi)** | 0,165 | 9,09 | 0 |
| 5 | `{"model": {"beta": 0.95}}` | 99.585 | 1,3498 | 0,223 | 12,27 | 0 |
| 6 | `{"model": {"rec": false}}` | 34.049 | 1,1528 | 0,237 | 6,87 | 0 |
| 7 | `{"lr": 0.001}` | 99.585 | 1,6312 | 0,218 | 11,21 | 0 |
| 8 | `{"model": {"drop": 0.3}}` | 99.585 | 1,7006 | 0,180 | 9,91 | 0 |
| 9 | `{"seq_beats": 256}` | 99.585 | 1,6191 | 0,174 | 9,67 | 0 |
| 10 | `{"pat_balance": false}` | 99.585 | 1,5760 | 0,188 | 10,16 | 0 |
| 11 | `{"model": {"hidden": 256, "layers": 3, "drop": 0.3}}` | 657.921 | 1,6552 | 0,177 | 32,35 | 0 |

Ateşleme oranı ve enerji, her yapılandırmanın kendi en iyi adımında kat 1 ve 2'nin doğrulama kayıtlarından hesaplanmıştır (doğruluk-enerji eğrisi için; seçim yalnızca U ile yapılır).

## 5. Karşılaştırmalar ve ablasyonlar (hasta düzeyi bootstrap, 10.000 yineleme; keşifsel, p düzeltilmemiş)

### 5.1 En iyi sürekli modelle karşılaştırma (RR dizisi + çift yönlü LSTM (Wen ve Kang'dan))

| Model | Resmî skor U | Sürekli modelle fark | Farkın %95 GA | p | Atak F1 | Sürekli modelle fark |
|---|---|---|---|---|---|---|
| Spiking ağ, ateşleme cezası yok | 1,8074 | -0,226 | -0,411 ; -0,082 | < 0,001 | 0,596 | -0,173 |
| Spiking ağ, vuruş başına 4 adım | 1,8059 | -0,228 | -0,329 ; -0,141 | < 0,001 | 0,487 | -0,283 |
| Spiking ağ, vuruş başına 2 adım | 1,7563 | -0,277 | -0,462 ; -0,132 | < 0,001 | 0,531 | -0,238 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 1,7289 | -0,305 | -0,536 ; -0,122 | < 0,001 | 0,490 | -0,279 |
| Spiking ağ, eşik 0,5 | 1,7177 | -0,316 | -0,493 ; -0,171 | < 0,001 | 0,458 | -0,311 |
| Spiking ağ, Mamba'dan damıtma | 1,7032 | -0,330 | -0,531 ; -0,172 | < 0,001 | 0,495 | -0,274 |
| Spiking ağ, eşik 2,0 | 1,7029 | -0,331 | -0,547 ; -0,160 | < 0,001 | 0,528 | -0,241 |
| Spiking ağ, ateşleme cezası 0,5 | 1,6272 | -0,406 | -0,604 ; -0,244 | < 0,001 | 0,403 | -0,366 |
| Spiking ağ, tek yönlü | 1,4169 | -0,617 | -0,911 ; -0,382 | < 0,001 | 0,441 | -0,328 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,5725 | -1,461 | -1,830 ; -1,145 | < 0,001 | 0,074 | -0,695 |

H3'ün doğrulayıcı sınaması (eşdeğerlik sınırı 0,05) Faz 5'te iç test ve dış veri üzerinde yapılır; bu tablo geliştirme katlarındaki betimleyici karşılaştırmadır.

### 5.2 Ablasyonlar (seçilen yapılandırmada tek değişiklik)

| Model | Değişen | Resmî skor U | Birincil spiking ağla fark | Farkın %95 GA | p | Atak F1 | Fark |
|---|---|---|---|---|---|---|---|
| Spiking ağ, ateşleme cezası yok | `{"rate_reg": 0.0}` | 1,8074 | 0,078 | 0,023 ; 0,139 | 0,004 | 0,596 | 0,106 |
| Spiking ağ, vuruş başına 4 adım | `{"model": {"sim_steps": 4}}` | 1,8059 | 0,077 | -0,059 ; 0,271 | 0,423 | 0,487 | -0,004 |
| Spiking ağ, vuruş başına 2 adım | `{"model": {"sim_steps": 2}}` | 1,7563 | 0,027 | -0,035 ; 0,115 | 0,554 | 0,531 | 0,041 |
| Spiking ağ, eşik 0,5 | `{"model": {"v_th": 0.5}}` | 1,7177 | -0,011 | -0,073 ; 0,057 | 0,682 | 0,458 | -0,033 |
| Spiking ağ, Mamba'dan damıtma | `{"distill": {"alpha": 0.5}}` | 1,7032 | -0,026 | -0,077 ; 0,032 | 0,338 | 0,495 | 0,004 |
| Spiking ağ, eşik 2,0 | `{"model": {"v_th": 2.0}}` | 1,7029 | -0,026 | -0,078 ; 0,029 | 0,335 | 0,528 | 0,038 |
| Spiking ağ, ateşleme cezası 0,5 | `{"rate_reg": 0.5}` | 1,6272 | -0,102 | -0,200 ; 0,020 | 0,093 | 0,403 | -0,088 |
| Spiking ağ, tek yönlü | `{"model": {"bidir": false}}` | 1,4169 | -0,312 | -0,415 ; -0,221 | < 0,001 | 0,441 | -0,049 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | `{"input": "ecg_delta", "crop_s": 60, "batch": 64, "boundary_frac": 0.25, "aug": 1.0, "model": {"delta": 0.25, "kernel": 20}}` | 0,5725 | -1,156 | -1,363 ; -0,957 | < 0,001 | 0,074 | -0,416 |

Damıtma öğretmeni: Faz 4A birincil Mamba modeli (`faz4v2`, yapılandırma 2, adım 1200; kat dışı U 1,8353). Her doğrulama katı için o kat olmadan eğitilmiş Mamba modeli kullanıldı. Öğretmen, en iyi sürekli modelden zayıftır (plan 14.1'de sonuçlar görülmeden seçilmişti).

## 6. Seyreklik, sinaptik işlemler ve tahmini enerji

Sayım, seçilen adımda beş katın doğrulama kayıtları üzerinde yapıldı. Sabitler: çarp-topla (MAC) 4,6 pJ, toplama (AC) 0,9 pJ, çarpma 3,7 pJ (32 bit kayan nokta, 45 nm). Kaynak: Horowitz M. Computing's energy problem (and what we can do about it). IEEE ISSCC 2014, s. 10-14, Şekil 1.1.9 (45 nm, 0,9 V). doi:10.1109/ISSCC.2014.6757323. Sayılar şeklin ikincil aktarımlarından alınmıştır; şekil üzerinden gözle doğrulanması Faz 6'ya bırakılmıştır.

Hesap: analog girdi alan ilk katman her adımda sinaps başına bir MAC; her ateşleme (ya da girdi olayı) gittiği sinaps başına bir AC. "Sızıntı dahil" sütunu, her nöron güncellemesine bir çarpma ekler (sızıntı çarpanı). Bellek erişimi, vuruş saptama ve ön işleme hiçbir modelde sayılmamıştır; RR girdili modellerin ikisi de aynı vuruş saptayıcıya dayanır. Bu, donanımda ölçülmüş enerji değil, işlem sayısına dayalı bir tahmindir.

| Model | Ateşleme oranı (katmanlar) | MAC / vuruş | AC / vuruş | nJ / vuruş | nJ / vuruş (sızıntı dahil) | µJ / saat | Sürekli modele oran |
|---|---|---|---|---|---|---|---|
| Spiking ağ, ateşleme cezası yok | 0,548 (0,259, 0,837) | 768 | 22311 | 23,61 | 24,56 | 104,6 | 1 / 204 |
| Spiking ağ, vuruş başına 4 adım | 0,130 (0,036, 0,225) | 3072 | 19554 | 31,73 | 35,52 | 140,5 | 1 / 152 |
| Spiking ağ, vuruş başına 2 adım | 0,137 (0,035, 0,239) | 1536 | 10205 | 16,25 | 18,14 | 72,0 | 1 / 297 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,164 (0,046, 0,283) | 768 | 6170 | 9,09 | 10,03 | 40,2 | 1 / 531 |
| Spiking ağ, eşik 0,5 | 0,159 (0,050, 0,267) | 768 | 6062 | 8,99 | 9,94 | 39,8 | 1 / 537 |
| Spiking ağ, Mamba'dan damıtma | 0,150 (0,045, 0,254) | 768 | 5681 | 8,65 | 9,59 | 38,3 | 1 / 558 |
| Spiking ağ, eşik 2,0 | 0,162 (0,040, 0,284) | 768 | 6004 | 8,94 | 9,88 | 39,6 | 1 / 540 |
| Spiking ağ, ateşleme cezası 0,5 | 0,070 (0,017, 0,124) | 768 | 2599 | 5,87 | 6,82 | 26,0 | 1 / 822 |
| Spiking ağ, tek yönlü | 0,145 (0,048, 0,241) | 384 | 2787 | 4,27 | 4,75 | 18,9 | 1 / 1129 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,073 (0,020, 0,127) | 0 | 56653 | 50,99 | 58,69 | 225,8 | 1 / 95 |
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) (Faz 3; çözümsel sayım) | - | 1049216 | 0 | 4826,39 | - | 21374,1 | 1 |

Ateşleme oranı: nöron güncellemesi başına ateşleme. Sürekli modelin MAC sayısı ağırlık boyutlarından hesaplanmıştır (kapı çarpımları ve etkinleştirme işlevleri sayılmadı; bu, sürekli modelin lehinedir). Delta kodlu EKG modelinde nöronlar saniyede 10 kez güncellenir; vuruş başına değerler, aynı kayıtların ortalama vuruş hızıyla çevrilmiştir. Delta kodlamanın ürettiği girdi olayı: saniyede 82,6.

## 7. Eğitim sağlığı, hız ve bellek

Eğitim kaybı: son değerlendirme diliminin ortalaması, beş katın en düşük ve en yüksek değeri (şans düzeyi 0,693). Son dilimde eğitim kaybı 0,5'in üzerinde olan koşular "öğrenmedi" sayılır.

Aynı yapılandırmanın katları tek geçişte, birbirinden bağımsız ağlar olarak eğitilir (plan 14.4, madde 9); hız, süre ve bellek o geçişe aittir.

| Model | Yığın | Birlikte eğitilen ağ | Eğitim kaybı (katlar) | Öğrenmeyen koşu | Adım/sn | Geçiş başına eğitim süresi (sn) | Tepe GPU belleği (MB) |
|---|---|---|---|---|---|---|---|
| Spiking ağ, ateşleme cezası yok | 128 | 5 | 0,016 - 0,021 | 0 | 7,7 | 390 | 1.993 |
| Spiking ağ, vuruş başına 4 adım | 128 | 5 | 0,027 - 0,038 | 0 | 2,0 | 1496 | 2.522 |
| Spiking ağ, vuruş başına 2 adım | 128 | 5 | 0,025 - 0,034 | 0 | 4,0 | 751 | 1.993 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 128 | 2, 3 | 0,028 - 0,038 | 0 | 8,2 | 364 | 1.735 |
| Spiking ağ, eşik 0,5 | 128 | 5 | 0,025 - 0,032 | 0 | 7,9 | 378 | 1.993 |
| Spiking ağ, Mamba'dan damıtma | 128 | 5 | 0,030 - 0,040 | 0 | 6,8 | 441 | 2.027 |
| Spiking ağ, eşik 2,0 | 128 | 5 | 0,034 - 0,045 | 0 | 7,9 | 378 | 1.993 |
| Spiking ağ, ateşleme cezası 0,5 | 128 | 5 | 0,053 - 0,071 | 0 | 6,8 | 441 | 1.993 |
| Spiking ağ, tek yönlü | 128 | 5 | 0,063 - 0,080 | 0 | 6,9 | 434 | 1.383 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 64 | 5 | 0,431 - 0,481 | 0 | 1,5 | 2018 | 1.977 |

## 8. Keşifsel çözümlemeler (kat dışı skorlar)

Bu bölüm analiz planındaki doğrulayıcı testlerden değildir; geliştirme katlarının kat dışı skorları üzerinde betimleyici incelemedir. Kayıt düzeyi skorlar: `results/faz4b/oof_U_kayit.csv` (1.156 kayıt, 88 hasta).

### 8.1 Hasta düzeyi bootstrap (10.000 yineleme; p değerleri düzeltilmemiş)

| Model | Kat dışı U | %95 güven aralığı | En iyi modelle fark | Farkın %95 GA | p |
|---|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,683 - 2,399 | - | - | - |
| CNN + çift yönlü GRU | 2,019 | 1,590 - 2,488 | 0,014 | -0,137 ; 0,160 | 0,809 |
| Yamalı Transformer | 1,865 | 1,514 - 2,230 | 0,169 | 0,024 ; 0,330 | 0,018 |
| Mamba, ham EKG (Faz 4A birincil) | 1,835 | 1,479 - 2,196 | 0,198 | 0,086 ; 0,323 | < 0,001 |
| Spiking ağ, ateşleme cezası yok | 1,807 | 1,525 - 2,080 | 0,226 | 0,082 ; 0,411 | < 0,001 |
| Spiking ağ, vuruş başına 4 adım | 1,806 | 1,466 - 2,158 | 0,228 | 0,141 ; 0,329 | < 0,001 |
| Spiking ağ, vuruş başına 2 adım | 1,756 | 1,465 - 2,039 | 0,277 | 0,132 ; 0,462 | < 0,001 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 1,729 | 1,460 - 1,989 | 0,305 | 0,122 ; 0,536 | < 0,001 |
| Spiking ağ, eşik 0,5 | 1,718 | 1,430 - 1,989 | 0,316 | 0,171 ; 0,493 | < 0,001 |
| Spiking ağ, Mamba'dan damıtma | 1,703 | 1,418 - 1,978 | 0,330 | 0,172 ; 0,531 | < 0,001 |
| Spiking ağ, eşik 2,0 | 1,703 | 1,430 - 1,963 | 0,331 | 0,160 ; 0,547 | < 0,001 |
| Spiking ağ, ateşleme cezası 0,5 | 1,627 | 1,331 - 1,919 | 0,406 | 0,244 ; 0,604 | < 0,001 |
| Spiking ağ, tek yönlü | 1,417 | 1,162 - 1,665 | 0,617 | 0,382 ; 0,911 | < 0,001 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,573 | 0,203 - 0,935 | 1,461 | 1,145 ; 1,830 | < 0,001 |

### 8.2 Kayıt sınıfına göre ortalama U

Tavanlar: AF dışı 1,00; kalıcı 3,00; paroksismal 7,20. Son sütun: tavana uzaklığın sınıflara dağılımı.

| Model | AF dışı | Kalıcı | Paroksismal | Açığın payı: AF dışı / kalıcı / paroksismal |
|---|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 0,853 | 2,981 | 3,979 | %13 / %1 / %86 |
| CNN + çift yönlü GRU | 0,630 | 2,803 | 4,988 | %32 / %11 / %58 |
| Yamalı Transformer | 0,657 | 2,637 | 4,259 | %24 / %15 / %61 |
| Mamba, ham EKG (Faz 4A birincil) | 0,535 | 2,850 | 4,036 | %31 / %6 / %63 |
| Spiking ağ, ateşleme cezası yok | 0,754 | 2,964 | 2,904 | %16 / %1 / %83 |
| Spiking ağ, vuruş başına 4 adım | 0,607 | 2,950 | 3,407 | %25 / %2 / %73 |
| Spiking ağ, vuruş başına 2 adım | 0,704 | 2,955 | 2,761 | %18 / %2 / %81 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 0,702 | 2,972 | 2,561 | %17 / %1 / %82 |
| Spiking ağ, eşik 0,5 | 0,656 | 2,944 | 2,699 | %20 / %2 / %78 |
| Spiking ağ, Mamba'dan damıtma | 0,617 | 2,954 | 2,715 | %22 / %2 / %77 |
| Spiking ağ, eşik 2,0 | 0,692 | 2,957 | 2,459 | %17 / %2 / %81 |
| Spiking ağ, ateşleme cezası 0,5 | 0,572 | 2,914 | 2,463 | %22 / %3 / %75 |
| Spiking ağ, tek yönlü | 0,479 | 2,828 | 1,609 | %22 / %5 / %73 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | -0,830 | 2,793 | 0,634 | %46 / %3 / %50 |

### 8.3 En ağırlıklı hastanın etkisi

Kusursuz tahmin puanlarının en büyük payını taşıyan hasta: 25 (pay %12,9; ikinci hasta %5,9; 24 kayıt, paroksismal kayıtlarında 184 atak).

| Model | U (bütün kayıtlar) | U (bu hasta hariç; tavan 2,332) | Bu hastanın kayıtlarında U (tavan 16,33) |
|---|---|---|---|
| RR dizisi + çift yönlü LSTM (Wen ve Kang'dan) | 2,034 | 1,929 | 6,98 |
| CNN + çift yönlü GRU | 2,019 | 1,871 | 9,02 |
| Yamalı Transformer | 1,865 | 1,753 | 7,12 |
| Mamba, ham EKG (Faz 4A birincil) | 1,835 | 1,727 | 6,95 |
| Spiking ağ, ateşleme cezası yok | 1,807 | 1,762 | 3,97 |
| Spiking ağ, vuruş başına 4 adım | 1,806 | 1,696 | 7,00 |
| Spiking ağ, vuruş başına 2 adım | 1,756 | 1,688 | 4,99 |
| Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil) | 1,729 | 1,696 | 3,27 |
| Spiking ağ, eşik 0,5 | 1,718 | 1,667 | 4,10 |
| Spiking ağ, Mamba'dan damıtma | 1,703 | 1,652 | 4,10 |
| Spiking ağ, eşik 2,0 | 1,703 | 1,654 | 4,02 |
| Spiking ağ, ateşleme cezası 0,5 | 1,627 | 1,549 | 5,32 |
| Spiking ağ, tek yönlü | 1,417 | 1,406 | 1,94 |
| Spiking ağ, delta kodlu EKG girdisi (10 Hz) | 0,573 | 0,580 | 0,20 |

## 9. Değerlendirme

Bu bölüm sonuçlar görüldükten sonra yazılmıştır (02.12.2026). Sayılar bu raporun tablolarından ve `results/faz4b/` altındaki dosyalardan alınmıştır; hepsi geliştirme katlarının kat dışı tahminleridir. Karşılaştırmalar keşifseldir; H3'ün doğrulayıcı sınaması Faz 5'tedir.

### 9.1 Özet

- Çalıştırma 01.12.2026 19:31'de başladı, 02.12.2026 01:19'da bitti (5,81 saat; tek oturum, yeniden başlatma yok). Tepe GPU belleği 8,3 GB. "Öğrenmedi" ölçütüne takılan koşu yok.
- **Birincil spiking ağ** (RR girdisi, vuruş başına 1 adım, β = 0,8, 99.585 parametre): kat dışı U = 1,7289; atak F1 = 0,490.
- **En iyi sürekli modele (RR-LSTM) göre:** U farkı -0,305 (%95 GA -0,536 ; -0,122); atak F1 farkı -0,279. Spiking ağ geliştirme katlarında belirgin biçimde daha az doğrudur.
- **Tahmini enerji:** 9,09 nJ / vuruş; RR-LSTM'in çözümsel sayımı 4.826 nJ / vuruş (oran yaklaşık 1 / 531).
- **Sonuç:** H3'ün "büyük enerji tasarrufu" kısmı tahmin düzeyinde görülüyor, "küçük doğruluk kaybı" kısmı geliştirme katlarında görülmüyor. Fark, H3'ün sınırının (atak F1'de 0,05) birkaç katıdır.

### 9.2 Spiking ağ nerede kaybediyor

- **Yanlış ataklar.** Birincil spiking ağ 629 doğru atağa karşı 998 yanlış atak üretti (PÖD 0,387). RR-LSTM'de 748 doğru, 259 yanlış (PÖD 0,743).
- **Kısa ataklar.** 30 saniyeden kısa ataklarda duyarlılık 0,347 (RR-LSTM 0,589). Beş dakikadan uzun ataklarda fark yok (0,983'e karşı 0,996).
- **Kayıt sınıfı.** Fark paroksismal kayıtlardadır: ortalama U 2,56 (RR-LSTM 3,98; tavan 7,20). Kalıcı AF kayıtlarında iki model aynıdır (2,97 ve 2,98); AF dışı kayıtlarda spiking ağ biraz geridedir (0,702'ye karşı 0,853).
- **Hasta 25.** Fark bu hastaya bağlı değildir: hasta 25 hariç U 1,696'ya karşı 1,929.
- **Mamba ile.** Birincil spiking ağ - birincil Mamba: -0,106 (-0,324 ; +0,078), p = 0,32; U'da ayırt edilemiyor. Atak F1'de Mamba öndedir (0,627'ye karşı 0,490).
- **Kat 4** bütün RR girdili spiking ağlarda en düşük kattır (1,27-1,39).

### 9.3 Arama

- **Sızıntı katsayısı en etkili ayardır:** β = 0,8 ile 1,801; 0,9 ile 1,644; 0,95 ile 1,350 (kat 1-2). En iyi değer ızgaranın kenarındadır; 0,8'den küçük değerler denenmedi. Bu bir sınırlılıktır; plan gereği ızgara genişletilmedi.
- **Yinelemeli bağlantı şarttır:** yinelemesiz ağ 1,153.
- **Kapasite farkı kapatmıyor:** 256 birim 1,722; 3 katman 1,674; 256 birim x 3 katman (657.921 parametre) 1,655. Bunlar yalnızca β = 0,9 ile denendi.
- Aynı iki katta RR-LSTM'in arama skoru 2,160 idi; spiking ağın en iyisi 1,801.
- Seçilen yapılandırma kat 1-2'de 1,801, beş katta 1,729 verdi. Durma adımı 1.800 / 3.000 seçildi; sonraki adımlarda eğitim kaybı düşerken doğrulama skoru artmadı.

### 9.4 Ablasyonlar (birincil spiking ağa göre fark)

- **Ateşleme cezası doğruluğa mal oluyor.** Cezasız ağ: U 1,807, atak F1 0,596 (fark +0,078; GA +0,023 ; +0,139; p = 0,004). Ceza 0,5: U 1,627, atak F1 0,403. Cezasız ağın ateşleme oranı 0,548'dir (ikinci katmanda 0,837); yani seyrek değildir ve enerjisi 2,6 kat fazladır (23,6 nJ / vuruş). Birincil modeldeki λ = 0,1 değeri gerçek veri görülmeden, yapay veriye bakılarak seçilmişti (plan 14.4, madde 4); bu seçim birincil modeli zayıflattı. Plan gereği birincil model değiştirilmez; cezasız ağ ablasyon olarak raporlanır. Cezasız ağ da RR-LSTM'in gerisindedir: -0,226 (-0,411 ; -0,082), atak F1 farkı -0,173.
- **Zaman adımı sayısı:** vuruş başına 2 adım +0,027 (-0,035 ; +0,115); 4 adım +0,077 (-0,059 ; +0,271). İkisi de ayırt edilemiyor; enerji 1,8 ve 3,5 katına çıkıyor. Dört adımlı ağ daha çok atak buluyor (kısa ataklarda duyarlılık 0,450) ama daha çok yanlış atak üretiyor (1.211).
- **Eşik:** 0,5 için -0,011; 2,0 için -0,026. Ateşleme oranı da değişmedi (0,159 ve 0,162). Ağırlıklar eşiğin ölçeğini telafi ediyor; bu ablasyon bu tasarımda bilgi vermiyor.
- **Damıtma yarar sağlamadı:** -0,026 (-0,077 ; +0,032). Öğretmen (Mamba, U 1,835) en iyi sürekli modelden zayıftı; bu sonuç "damıtma işe yaramaz" demek değildir, "bu öğretmenle yaramadı" demektir.
- **Tek yönlü ağ belirgin biçimde kötü:** -0,312 (-0,415 ; -0,221); AF dışı kayıtlarda özgüllük 0,657. Gerçek zamanlı kullanım için bu tasarım yeterli değildir.
- **Delta kodlu EKG başarısız:** U 0,573; atak F1 0,074; 9.563 yanlış atak; AF dışı kayıtlarda özgüllük 0. Eğitim kaybı beş katta 0,43-0,48'de kaldı ve son adımlarda hâlâ düşüyordu; ağ bu bütçede öğrenemedi. Bu sonuç yalnızca bu tasarım için geçerlidir (ardışık örnek farkına dayalı delta kodu, 10 Hz güncelleme, 3.000 adım, ayarsız); dalga biçimiyle çalışan spiking ağlar hakkında genel bir yargı değildir.

### 9.5 Doğruluk-enerji eğrisi

| Model | nJ / vuruş | Kat dışı U | Atak F1 |
|---|---|---|---|
| Tek yönlü | 4,27 | 1,417 | 0,441 |
| Ateşleme cezası 0,5 | 5,87 | 1,627 | 0,403 |
| Birincil (ceza 0,1) | 9,09 | 1,729 | 0,490 |
| Vuruş başına 2 adım | 16,25 | 1,756 | 0,531 |
| Ateşleme cezası yok | 23,61 | 1,807 | 0,596 |
| Vuruş başına 4 adım | 31,73 | 1,806 | 0,487 |
| RR-LSTM (çözümsel sayım) | 4.826 | 2,034 | 0,769 |

- Spiking ağların hepsi tahmini enerjide RR-LSTM'den 150-1.100 kat ucuz, U'da 0,23-0,62 geridedir. Spiking ağların kendi içinde enerji arttıkça skor yavaşça artıyor; dört adımlı ağ cezasız ağın gerisinde kalıyor (daha pahalı, daha iyi değil).
- **Bu oran dikkatle okunmalıdır.** RR-LSTM 1.055.489 parametrelidir; spiking ağ 99.585. Enerji farkının büyük kısmı model boyutundan gelir. Aynı enerji düzeyinde küçük bir sürekli model çalıştırılmadı. Kaba bir hesapla 16 birimli, tek katmanlı çift yönlü bir LSTM vuruş başına yaklaşık 4.176 MAC, yani 19 nJ harcar; bu, spiking ağlarla aynı aralıktadır. Böyle bir modelin doğruluğu bilinmiyor. Dolayısıyla eldeki veriler "spiking nöronlar aynı enerjide daha iyidir" iddiasını desteklemez; yalnızca "bu spiking ağ, bu büyük LSTM'den çok daha ucuz ve daha az doğrudur" der.
- Enerji, işlem sayısına dayalı bir tahmindir; bellek erişimi ve vuruş saptama sayılmamıştır. Gerçek bir cihazda vuruş saptama ve ön işleme büyük olasılıkla bu sayıların üzerindedir (ölçülmedi).

### 9.6 H3 için anlamı

- Geliştirme katlarında atak F1 farkı birincil spiking ağ için -0,279, en iyi spiking ablasyon için -0,173'tür; sınır 0,05'tir. Faz 5'teki doğrulayıcı sınamanın (dış veri, P2) eşdeğerlik altı olmamayı göstermesi beklenmez. Sınama plandaki gibi yapılır ve sonuç ne olursa olsun raporlanır.
- Makale için dürüst çerçeve: spiking ağ bir "eşdeğer ve ucuz" model olarak değil, doğruluk-enerji ödünleşiminin bir ucu olarak sunulur; olumsuz bulgular (damıtma, delta kodlu EKG, tek yön) açıkça yazılır.

### 9.7 Sınırlılıklar

- Ateşleme cezası yapay veride seçildi ve birincil modelin doğruluğunu düşürdü.
- En iyi β ızgaranın kenarında; daha küçük değerler denenmedi.
- Eşik ablasyonu bilgi vermedi; damıtmanın öğretmeni zayıftı; delta kodlu EKG ablasyonu ayarsız ve yetersiz eğitimli.
- Enerji tahmindir; sabitlerin sayıları ikincil kaynaklardan alınmıştır (şekil üzerinden doğrulama Faz 6'da); aynı enerjide sürekli bir karşılaştırma modeli yoktur.
- Ablasyonlar tek tohumludur; p değerleri düzeltilmemiştir.

### 9.8 Karar bekleyenler

1. Faz 5'e geçiş onayı. Son modeller hazır: `checkpoints/faz4b/snn__seed{1,2,3}.pt` ve her ablasyon için bir son model.
2. Öneri (plan dışı, keşifsel; karar çalışma sahibinin): Faz 5'e, spiking ağlarla aynı tahmini enerji aralığında küçük bir RR-LSTM (örneğin 16 ve 32 birim) eklemek. Bu olmadan enerji oranı yalnızca model boyutunu yansıtıyor olabilir. Eklenirse plan bölüm 14'e sonuçlar görülmeden kaydedilir; H3'ün doğrulayıcı sınaması değişmez.
