# Faz 2 raporu: ön işleme, bölme ve analiz planı

Üretim: `src/faz2_checks.py`, 2026-11-23 00:07. Sayılar işlenmiş veriden hesaplanmıştır. Kurallar ve gerekçeleri `docs/analiz_plani.md` dosyasındadır.

## 1. İşlenmiş veri

Ortak frekans 100 Hz; 4. dereceden sıfır fazlı Butterworth bant geçiren 0,5-40 Hz; int16 mikrovolt. Kalite: 10 sn'lik pencere düz, yüksek genlikli ya da eksik örnekli ise sorunlu.

| Veri seti | Sinyalli kayıt | Saat | Eksik dosya | Uzunluk uyuşmazlığı | Sorunlu pencere % k1: medyan (en çok) | Sorunlu pencere % k2: en çok | Kırpılan örnek %: en çok | Eksik örnek %: en çok | Std medyanı k1 (µV) |
|---|---|---|---|---|---|---|---|---|---|
| CPSC2021 | 1425 | 480,2 | 0 | 0 | 0,00 (80,5) | 16,7 | 0,052 | 0,000 | 93 |
| SHDB-AF | 128 | 3.050,4 | 0 | 0 | 0,00 (3,4) | 0,3 | 0,000 | 0,000 | 256 |
| LTAFDB | 84 | 1.960,6 | 0 | 0 | 0,33 (33,3) | 33,6 | 0,000 | 0,000 | 201 |
| AFDB | 23 | 234,3 | 0 | 0 | 0,00 (0,7) | 0,3 | 0,000 | 0,000 | 250 |
| NSRDB | 18 | 437,5 | 0 | 0 | 12,16 (20,4) | 20,4 | 0,000 | 0,000 | 294 |

İşlenmiş EKG boyutu: 8,27 GB; kayıt sayısı: 1680; hata veren kayıt: 0.

## 2. Resmî CPSC2021 skorunun taşınması

Özgün `python_entry/score_2021.py` ile `src/cpsc2021_score.py` 400 kayıtta ve 1.901 tahmin üzerinde karşılaştırıldı (kusursuz, boş, tüm kayıt, kaydırılmış uç noktalar, fazladan atak, yanlış alarm).

| Öğe | Değer |
|---|---|
| En büyük mutlak fark | 0.00e+00 |
| Farklı sonuç veren karşılaştırma | 0 |
| İki kodun da hata verdiği durum | 0 |
| Yalnız birinin hata verdiği durum | 0 |

Özgün kodda yapılan tek değişiklik: `np.float` adının `float` ile karşılanması (güncel NumPy'de bu ad yok).

Kusursuz tahminin skoru (açık verideki tavan):

| Sınıf | Kayıt | Ortalama U |
|---|---|---|
| AF dışı | 721 | 1,0000 |
| kalıcı AF | 475 | 3,0000 |
| paroksismal AF | 229 | 6,9127 |
| Tümü | 1425 | 2,6168 |

## 3. Etiket kuralları uygulandıktan sonra

Dış setlerde ataklar CPSC2021 tanımına uyumlandı (en az 5 vuruş; iki AF aralığı arasındaki 5 vuruştan kısa AF dışı boşluk AF sayılır; 5 vuruştan kısa AF aralığı yok sayılır). İki kanalda birden düz olan 10 sn'lik pencereler sinyal kaybıdır; CPSC2021 dışındaki setlerde yok sayılır (CPSC2021 satırındaki sinyal kaybı yalnızca bilgi içindir, etikete uygulanmaz).

| Veri seti | Kural | Kayıt | AF içeren kayıt | Atak | AF saat | AF dışı saat | Yok sayılan saat (toplam) | Bunun sinyal kaybı olan kısmı (saat) | Atak medyanı sn | < 30 sn | >= 30 sn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPSC2021 | resmî tanım (AFIB+AFL) | 1425 | 704 | 1152 | 164,9 | 315,3 | 0,0 | 0,0 | 52,2 | 503 | 649 |
| SHDB-AF | birincil (AFL yok sayılır) | 98 | 77 | 739 | 456,0 | 1.838,7 | 36,1 | 0,0 | 61,5 | 260 | 479 |
| SHDB-AF | duyarlılık: AFL = AF | 98 | 77 | 729 | 491,8 | 1.838,6 | 0,2 | 0,0 | 60,2 | 255 | 474 |
| SHDB-AF | duyarlılık: AFL = AF dışı | 98 | 77 | 739 | 456,0 | 1.874,5 | 0,2 | 0,0 | 61,5 | 260 | 479 |
| LTAFDB | birincil (AFL yok sayılır) | 84 | 83 | 3990 | 1.011,7 | 877,2 | 71,7 | 48,2 | 18,0 | 2405 | 1585 |
| LTAFDB | duyarlılık: AFL = AF | 84 | 83 | 3990 | 1.011,7 | 877,2 | 71,7 | 48,2 | 18,0 | 2405 | 1585 |
| LTAFDB | duyarlılık: AFL = AF dışı | 84 | 83 | 3990 | 1.011,7 | 877,2 | 71,7 | 48,2 | 18,0 | 2405 | 1585 |
| AFDB | birincil (AFL yok sayılır) | 25 | 25 | 295 | 95,1 | 157,5 | 1,7 | 0,0 | 99,3 | 62 | 233 |
| AFDB | duyarlılık: AFL = AF | 25 | 25 | 289 | 96,8 | 157,5 | 0,0 | 0,0 | 100,4 | 60 | 229 |
| AFDB | duyarlılık: AFL = AF dışı | 25 | 25 | 295 | 95,1 | 159,1 | 0,0 | 0,0 | 99,3 | 62 | 233 |
| NSRDB | tamamı AF dışı | 18 | 0 | 0 | 0,0 | 384,7 | 52,8 | 52,8 | - | 0 | 0 |

## 4. Kişi düzeyi bölme

Kayıtlı bölme yeniden üretildi: **evet**. Tohum 20261122; dosya `configs/splits/cpsc2021_splits.json`.

| bölüm | hasta | AF dışı | kalıcı | paroksismal | kayıt | paroksismal kayıt | saat | paroksismal atak | AFL atağı |
|---|---|---|---|---|---|---|---|---|---|
| iç test | 17 | 8 | 5 | 4 | 269 | 47 | 78.5 | 113 | 1 |
| kat 1 | 16 | 8 | 5 | 3 | 260 | 39 | 88.6 | 71 | 0 |
| kat 2 | 19 | 9 | 5 | 5 | 211 | 43 | 85.5 | 257 | 183 |
| kat 3 | 17 | 8 | 5 | 4 | 259 | 39 | 70.9 | 106 | 0 |
| kat 4 | 18 | 9 | 5 | 4 | 212 | 30 | 81.9 | 60 | 0 |
| kat 5 | 18 | 9 | 5 | 4 | 214 | 31 | 74.7 | 70 | 0 |

İç test hastaları: 1, 8, 12, 17, 18, 24, 32, 34, 52, 54, 55, 56, 64, 66, 79, 83, 99.

## 5. Değerlendirme

Faz 2'nin teknik bölümü tamamlandı; plan, onayınızla dondurulmayı bekliyor.

### Sonuçlar

- **Ön işleme:** 1.680 kaydın tamamı hatasız işlendi (1,7 dakika, 8,27 GB). Eksik dosya ve uzunluk uyuşmazlığı yok. Kırpılan örnek oranı en çok %0,05 (CPSC2021 `data_12_7`, 2. kanal; Faz 0'da görülen ölçek anormalliği).
- **Resmî skor:** Taşınan kod, yarışmanın özgün koduyla 400 kayıtta 1.901 tahmin üzerinde birebir aynı sonucu verdi (en büyük fark 0). Karşılaştırmaya 229 paroksismal kaydın tamamı girdi.
- **Bölme:** Kayıtlı bölme iş istasyonunda aynen yeniden üretildi.

### Dikkat çeken bulgular

1. **Açık veride kusursuz tahmin 2,6168 puan alıyor** (AF dışı kayıtlar 1, kalıcı AF 3, paroksismal ortalama 6,91). Yarışma birincisinin gizli test ortalaması 3,2275 olduğuna göre gizli testte kayıt başına daha çok atak var. Bu, iç test skorumuzun yarışma sıralamasıyla karşılaştırılamayacağını sayısal olarak da gösteriyor. Planın ikincil uç noktalarına "kusursuz tahmin skoruna oran" eklendi.
2. **NSRDB ve LTAFDB kayıtlarında sinyalsiz bölümler var.** NSRDB'de kalite işaretli pencere oranı kayıt başına medyan %12,2 (en çok %20,4) ve iki kanalda neredeyse aynı. İncelenen örnekte (16265) kaydın son yaklaşık 3,2 saati iki kanalda da düz çizgi ve içinde hiç vuruş etiketi yok. LTAFDB'de 1. kanalda 14 kayıtta bu oran %5'i geçiyor (en çok %33, kayıt 117). Setlerin tamamı için sinyal kaybı saatleri yukarıdaki tabloda (bölüm 3) verilmiştir. Bu bölümler değerlendirmede kalırsa saat başına yanlış alarm olduğundan düşük çıkar. **Bu yüzden plana bir kural eklendi:** iki kanalda birden düz pencereler CPSC2021 dışındaki setlerde yok sayılır. Kural hiçbir model eğitilmeden, yalnızca sinyale bakılarak konuldu.
3. **Atak tanımının uyumlanması LTAFDB'yi belirgin biçimde değiştiriyor:** 7.358 ham AFIB aralığı 3.286 atağa iniyor (medyan 27 sn). SHDB-AF'te 794 aralık 739 atağa, AFDB'de 299 aralık 295 atağa iniyor.
4. **CPSC2021'de 58 numaralı hastanın 1. kanalı çok düşük genlikli** (ör. `data_58_7`: standart sapma 10 µV, pencerelerin %80,5'i "düz" işaretli) ama kayıtta vuruş etiketleri var; yani sinyal var, yalnızca küçük. Bu hasta kalıcı AF sınıfında ve çapraz doğrulama katlarında. Birincil değerlendirme 1. kanalla yapıldığı için bu kayıtlar zor örnekler olacak; dışlanmıyorlar.
5. **Kat 2 diğerlerinden farklı:** 257 paroksismal atağın 183'ü tek hastanın (25) kısa AFL atakları. Kat dışı skorlar katlar arasında bu yüzden oynayabilir; kat bazında sonuçlar ayrıca raporlanacak.

### Plan taslağına sonradan eklenenler (dondurmadan önce)

- Sinyal kaybı kuralı (bölüm 3, 4 ve 11).
- İkincil uç nokta: resmî skorun kusursuz tahmin skoruna oranı (bölüm 8).
- AFL içeren iki hastanın ayrı tabaka olması (bölüm 5); ilk bölme denemesinde ikisi de iç teste düşmüştü.

### Sonraki adım

Plan dondurulduktan sonra Faz 3: temel modellerin GPU'da eğitimi.
