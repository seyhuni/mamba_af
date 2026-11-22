# Faz 0 raporu: kurulum ve veri hazırlığı

Üretim: `src/faz0_eda.py`, 2026-11-22 23:26. Bu dosyadaki bütün sayılar açılan veriden hesaplanmıştır; elle yazılmış sayı yoktur. Ham tablolar `results/eda/` altındadır.

## 1. Ortam ve GPU

| Öğe | Değer |
|---|---|
| Python | 3.11.17 |
| PyTorch | 2.7.1+cu128 |
| PyTorch CUDA derlemesi | 12.8 |
| NVIDIA sürücüsü | 610.88 |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| VRAM (GB) | 15.93 |
| Mimari bu derlemede destekleniyor | True |
| GPU matris çarpımı doğru | True |
| 4096x4096 matris çarpımı (ms) | 7.76 |
| bf16 autocast | True |
| GPU kullanılabilir | True |

## 2. Veri bütünlüğü

| Veri seti | Durum | Arşiv SHA-256 | Üye SHA-256 (eşleşen/liste) | Uyuşmayan | Eksik | Açılmış boyut (GB) |
|---|---|---|---|---|---|---|
| cpsc2021_1.0.0 | ok | beklenen değer yok | 4293/4293 | 0 | 0 | 1,30 |
| shdb-af_1.0.1 | ok | eşleşti | 488/488 | 0 | 0 | 8,28 |
| ltafdb_1.0.0 | ok | eşleşti | 339/339 | 0 | 0 | 3,40 |
| afdb_1.0.0 | ok | eşleşti | 155/155 | 0 | 0 | 0,59 |
| nsrdb_1.0.0 | ok | eşleşti | 96/96 | 0 | 0 | 0,57 |

Not: CPSC2021 için sağlayıcı arşiv özeti kayıtlı olmadığından doğrulama üye dosyaların `SHA256SUMS.txt` değerleriyle yapılmıştır.

## 3. Kayıt envanteri

| Veri seti | Rol | Kayıt | Sinyali olan | Ritim etiketi olan | fs (Hz) | Kanal | Toplam saat | Kayıt süresi dk: medyan (en az - en çok) |
|---|---|---|---|---|---|---|---|---|
| CPSC2021 | Eğitim ve ana kıyaslama | 1425 | 1425 | 1425 | 200 | 2 | 480,2 | 9,3 (0,1 - 411,1) |
| SHDB-AF | Dış doğrulama 1 | 128 | 128 | 98 | 200 | 2 | 3.050,4 | 1.440,0 (540,0 - 1.445,0) |
| LTAFDB | Dış doğrulama 2 | 84 | 84 | 84 | 128 | 2 | 1.960,6 | 1.440,0 (368,0 - 1.581,0) |
| AFDB | Dış doğrulama 3 | 25 | 23 | 25 | 250 | 0, 2 | 254,3 | 613,7 (555,0 - 613,7) |
| NSRDB | Yanlış alarm testi | 18 | 18 | 18 | 128 | 2 | 437,5 | 1.450,7 (1.388,0 - 1.557,3) |

Derivasyon adları ve birimler:

| Veri seti | Kanal adları (en sık) | Birim | Vuruş etiketi kaynağı | Toplam vuruş |
|---|---|---|---|---|
| CPSC2021 | I;II (x1425) | mV;mV | atr (x1425) | 2.122.819 |
| SHDB-AF | ECG1;ECG2 (x128) | mV;mV | qrs (x128) | 13.532.154 |
| LTAFDB | ECG;ECG (x84) | mV;mV | atr (x84) | 8.995.973 |
| AFDB | ECG1;ECG2 (x23); sinyal yok (x2) | mV;mV | qrs (x23); qrsc (x2) | 1.223.170 |
| NSRDB | ECG1;ECG2 (x18) | mV;mV | atr (x18) | 1.729.629 |

## 4. AF atakları ve AF yükü

Atak = `.atr` dosyasında `(AFIB` ile başlayıp bir sonraki ritim işaretine kadar süren aralık. AF yükü = AFIB süresi / ritim etiketli kayıtların toplam süresi.

| Veri seti | AF içeren kayıt | AF atağı | AF saat | AF yükü % | Atak süresi sn: medyan (Ç1 - Ç3) | < 30 sn | < 5 dk | >= 30 dk | AFL aralığı | AFL saat |
|---|---|---|---|---|---|---|---|---|---|---|
| CPSC2021 | 682 | 968 | 164,4 | 34,2 | 107,4 (14,5 - 463,9) | 327 | 658 | 67 | 184 | 0,44 |
| SHDB-AF | 77 | 794 | 455,9 | 19,6 | 51,9 (16,7 - 317,3) | 310 | 592 | 102 | 45 | 35,82 |
| LTAFDB | 83 | 7358 | 1.030,9 | 52,6 | 14,7 (3,8 - 54,8) | 4704 | 6771 | 202 | 0 | 0,00 |
| AFDB | 25 | 299 | 95,1 | 37,4 | 97,6 (39,7 - 347,9) | 66 | 220 | 28 | 14 | 1,63 |
| NSRDB | 0 | 0 | 0,0 | 0,0 | - | - | - | - | 0 | 0,00 |

Kayıt türleri (ritim etiketli kayıtlar, AF yüküne göre) ve ilk ritim işaretinden önceki etiketsiz bölüm:

| Veri seti | AF yok | Kısmi AF (yük < %95) | AF yükü >= %95 | Etiketsiz baş: medyan sn | Etiketsiz baş: en uzun sn (kayıt) |
|---|---|---|---|---|---|
| CPSC2021 | 743 | 201 | 481 | 577,7 | 16.602,6 (Training_set_I/data_43_8) |
| SHDB-AF | 21 | 74 | 3 | 7,9 | 8,7 (034) |
| LTAFDB | 1 | 52 | 31 | 106,5 | 67.945,1 (64) |
| AFDB | 0 | 22 | 3 | 0,3 | 0,7 (04048) |
| NSRDB | 18 | 0 | 0 | 87.040,0 | 93.440,0 (16483) |

Atak tanımına duyarlılık: iki AFIB aralığı arasındaki, belirtilen süreden kısa AFIB dışı aralıklar AF sayılıp birleştirilirse atak sayısı (medyan süre sn; 30 sn'den kısa atak sayısı):

| Veri seti | Birleştirme yok | < 5 sn boşluk birleşir | < 30 sn boşluk birleşir |
|---|---|---|---|
| CPSC2021 | 968 (107,4; 327) | 954 (114,0; 313) | 838 (176,4; 201) |
| SHDB-AF | 794 (51,9; 310) | 734 (58,9; 267) | 492 (118,7; 125) |
| LTAFDB | 7358 (14,7; 4704) | 4243 (14,9; 2665) | 1819 (25,2; 975) |
| AFDB | 299 (97,6; 66) | 296 (98,9; 63) | 261 (103,5; 51) |

Ritim etiketlerinin toplam süresi (saat) ve aralık sayısı:

- **CPSC2021**: etiketsiz: 294,66 sa (923 aralık); AFIB: 164,44 sa (968 aralık); N: 20,65 sa (1126 aralık); AFL: 0,44 sa (184 aralık)
- **SHDB-AF**: N: 1.829,95 sa (910 aralık); AFIB: 455,94 sa (794 aralık); AFL: 35,82 sa (45 aralık); AT: 7,18 sa (57 aralık); AB: 1,02 sa (3 aralık); PAT: 0,33 sa (1 aralık); NOD: 0,26 sa (8 aralık); etiketsiz: 0,22 sa (98 aralık)
- **LTAFDB**: AFIB: 1.030,89 sa (7358 aralık); N: 828,55 sa (22834 aralık); SBR: 55,58 sa (11326 aralık); etiketsiz: 25,68 sa (84 aralık); AB: 9,66 sa (4472 aralık); B: 4,67 sa (2696 aralık); SVTA: 3,33 sa (3268 aralık); T: 1,71 sa (785 aralık); VT: 0,40 sa (828 aralık); IVR: 0,13 sa (137 aralık)
- **AFDB**: N: 152,32 sa (292 aralık); AFIB: 95,13 sa (299 aralık); J: 5,20 sa (18 aralık); AFL: 1,63 sa (14 aralık); etiketsiz: 0,00 sa (25 aralık)
- **NSRDB**: etiketsiz: 437,49 sa (18 aralık)

`etiketsiz` = ilk ritim işaretinden önceki bölüm ya da hiç ritim işareti olmayan kayıt.

## 5. CPSC2021 ayrıntısı (kişi kimliği ve sınıflar)

Kayıt adı `data_<hasta>_<parça>` biçimindedir; hasta kimliği addan, sınıf başlık yorumundan okunmuştur.

| Öğe | Değer |
|---|---|
| Hasta sayısı | 105 |
| Hasta başına kayıt: medyan (en az - en çok) | 11,0 (2 - 29) |
| Kayıt düzeyinde sınıflar | non-AF: 721; persistent AF: 475; paroxysmal AF: 229 |
| Sınıfa göre toplam saat | non-AF: 286,6; paroxysmal AF: 45,9; persistent AF: 147,6 |
| Hasta düzeyinde sınıf birleşimleri | non-AF: 51; persistent AF: 29; non-AF + paroxysmal AF: 17; non-AF + paroxysmal AF + persistent AF: 5; paroxysmal AF + persistent AF: 2; non-AF + persistent AF: 1 |
| Birden fazla sınıfta kaydı olan hasta | 25 |
| Alt küme: kayıt sayısı | Training_set_I: 719; Training_set_II: 706 |
| Alt küme: hasta sayısı | Training_set_I: 54; Training_set_II: 51 |
| İki alt kümede de bulunan hasta | 0 |

Kayıt uzunlukları (bağlam uzunluğu ablasyonu için):

| Eşik | Kayıt | Kayıtların %'si | Toplam sürenin %'si | Paroksismal kayıt | Hasta |
|---|---|---|---|---|---|
| >= 1 dk | 1380 | 96,8 | 99,9 | 223 | 105 |
| >= 5 dk | 972 | 68,2 | 95,5 | 125 | 105 |
| >= 30 dk | 335 | 23,5 | 66,7 | 15 | 65 |
| >= 60 dk | 69 | 4,8 | 29,2 | 6 | 30 |

Hasta başına toplam kayıt süresi (saat): medyan 3,8 (0,2 - 18,1).

Paroksismal sınıfındaki kayıtlar (ataklar: `(AFIB` ve `(AFL` birlikte, resmî puanlamadaki gibi):

| Öğe | Değer |
|---|---|
| Kayıt / hasta | 229 / 24 |
| Kayıt süresi medyanı (dk) | 5,1 |
| Atak sayısı | 677 |
| Atak süresi sn: medyan (Ç1 - Ç3) | 9,7 (4,5 - 33,8) |
| 30 sn'den kısa atak | 495 |
| AFL içeren kayıt (yalnızca AFL içeren) | 22 (22) |
| AFL içeren hasta kimlikleri | 25, 79 |

## 6. Sinyal kalitesi (kaba göstergeler)

10 sn'lik pencereler; düz = standart sapma < 0,01 mV, yüksek genlik = tepe-tepe > 10 mV. Değerler kayıt başına yüzdelerin veri seti içindeki medyanı (en yükseği). Bunlar yalnızca keşif amaçlıdır; kalite kuralı Faz 2'de ayrıca tanımlanacak.

| Veri seti | Düz % k1 | Yüksek genlik % k1 | Düz % k2 | Yüksek genlik % k2 | NaN % | Pencere std medyanı k1 (mV) | Pencerelerinin > %20'si sorunlu kayıt (k1) |
|---|---|---|---|---|---|---|---|
| CPSC2021 | 0,00 (0,0) | 0,00 (15,8) | 0,00 (0,0) | 0,00 (90,0) | 0,00 (0,0) | 0,11 (0,6) | 0 |
| SHDB-AF | 0,00 (0,1) | 0,00 (3,1) | 0,00 (0,2) | 0,00 (0,1) | 0,00 (0,0) | 0,25 (0,7) | 0 |
| LTAFDB | 0,03 (3,5) | 0,00 (0,3) | 0,09 (10,3) | 0,00 (5,1) | 0,00 (0,0) | 0,19 (0,4) | 0 |
| AFDB | 0,00 (0,0) | 0,00 (1,2) | 0,00 (0,0) | 0,00 (0,4) | 0,00 (0,0) | 0,25 (0,8) | 0 |
| NSRDB | 0,77 (20,2) | 0,00 (0,0) | 0,00 (5,3) | 0,00 (0,0) | 0,00 (0,0) | 0,27 (0,5) | 1 |

Veri seti başına en sorunlu üç kayıt (sorunlu pencere % k1 / k2; pencere std medyanı mV k1 / k2):

- CPSC2021 `Training_set_I/data_12_7`: 0,0 / 90,0; 0,08 / 14,44
- CPSC2021 `Training_set_I/data_9_10`: 3,3 / 25,6; 0,33 / 0,64
- CPSC2021 `Training_set_II/data_93_2`: 0,0 / 16,7; 0,22 / 0,37
- SHDB-AF `113`: 3,1 / 0,0; 0,26 / 0,16
- SHDB-AF `112`: 1,1 / 0,0; 0,41 / 0,10
- SHDB-AF `131`: 0,3 / 0,3; 0,13 / 0,13
- LTAFDB `117`: 3,5 / 10,3; 0,23 / 0,06
- LTAFDB `113`: 0,5 / 5,5; 0,15 / 0,09
- LTAFDB `70`: 1,0 / 3,3; 0,21 / 0,13
- AFDB `04015`: 1,2 / 0,0; 0,44 / 0,41
- AFDB `06426`: 0,2 / 0,4; 0,61 / 1,60
- AFDB `08455`: 0,4 / 0,3; 0,37 / 0,56
- NSRDB `19090`: 20,2 / 3,5; 0,20 / 0,13
- NSRDB `19088`: 14,9 / 5,3; 0,17 / 0,08
- NSRDB `19093`: 12,1 / 0,0; 0,43 / 0,29

## 7. Ham annotation metinleri (en sık 15)

- **CPSC2021**: `(N` x1152; `(AFIB` x968; `(AFL` x184
- **SHDB-AF**: `(N` x910; `(AFIB` x794; `(AT` x57; `(AFL` x45; `(NOD` x8; `(AB` x3; `(PAT` x1
- **LTAFDB**: `(N` x22834; `(SBR` x11326; `(AFIB` x7358; `PSE` x5224; `(AB` x4472; `(SVTA` x3268; `(B` x2696; `(VT` x828; `(T` x785; `MISSB` x511; `(IVR` x137; `M` x133; ` Aux` x84; `MB` x7
- **AFDB**: `(AFIB` x299; `(N` x292; `(J` x18; `(AFL` x14

## 8. Şekiller

- `figures/eda/fig1_kayit_sureleri.png`
- `figures/eda/fig2_af_atak_sureleri.png`
- `figures/eda/fig3_af_yuku.png`
- `figures/eda/fig4_cpsc_siniflar.png`
- `figures/eda/fig5_ritim_dagilimi.png`
- `figures/eda/fig6_ornek_af_baslangici.png`

## 9. Sorunlar

Okuma hatası yok.

Sinyal dosyası olmayan kayıtlar (süreleri son annotation konumundan kestirildi; yalnızca RR tabanlı analizde kullanılabilir): AFDB `00735`, AFDB `03665`

## 10. Değerlendirme ve sonraki adım

_Aşağıdaki metin `docs/faz_0_degerlendirme.md` dosyasından alınmıştır (elle yazılmış yorum; sayılar yukarıdaki tablolara dayanır)._

### Durum

Faz 0 tamamlandı. Sayılar 22.11.2026 tarihli ilk çalıştırmanın `results/eda/` tablolarından alınmıştır.

- **GPU:** NVIDIA GeForce RTX 5060 Ti, 15,93 GB VRAM (proje belgelerinde yazan ~8 GB'ın yaklaşık iki katı). Sürücü 610.88, PyTorch 2.7.1+cu128, `sm_120` destekleniyor, bf16 autocast çalışıyor. Python sürümü 3.11.17 (planlanan 3.12 değil; bu çalışma için sorun oluşturmaz). Test anında GPU belleğinin 5.817 MB'ı başka süreçlerce kullanılıyordu; eğitimlerde kullanılabilir bellek buna göre azalır.
- **Veri:** Beş setin tamamı doğrulandı ve açıldı. Dört sette hem arşiv SHA-256 değeri hem bütün üye dosyalar eşleşti; CPSC2021'de arşiv değeri kayıtlı olmadığı için 4.293 üye dosyanın tamamı tek tek doğrulandı.

### Çalışma tasarımını etkileyen bulgular

1. **CPSC2021 kayıtları kısa.** Kayıt süresi medyanı 9,3 dk. 30 dk ve üzeri 335 kayıt var (kayıtların %23,5'i, toplam sürenin %66,7'si); bunların yalnızca 15'i paroksismal sınıfta. 60 dk ve üzeri 69 kayıt var, 6'sı paroksismal. Sonuç: H1'deki "30 dk" ve "tam kayıt" bağlamları eğitim setinde çoğu kayıt için kayıt uzunluğuyla sınırlı kalır. Uzun bağlamın katkısı asıl olarak yaklaşık 24 saatlik dış setlerde (SHDB-AF, LTAFDB) ve 10 saatlik AFDB'de ölçülebilir. Bağlam ablasyonu Faz 2'de buna göre tanımlanmalı.
2. **Paroksismal veri az.** Paroksismal sınıfta 229 kayıt ve 24 hasta var (hasta düzeyinde: 51 AF dışı, 24 paroksismal, 30 kalıcı). Kişi düzeyinde 5 katlı çapraz doğrulama ve ayrı iç test bölümüyle her katta yaklaşık 4-5 paroksismal hasta kalır. Atak düzeyi metriklerde geniş güven aralıkları beklenmelidir; bu, H1 için bir güç riskidir.
3. **Ataklar çok kısa.** Paroksismal kayıtlardaki 677 atağın (AFIB ve AFL birlikte) medyan süresi 9,7 sn; 495'i 30 sn'den kısa. Dış setlerde de kısa ataklar baskın (SHDB-AF medyan 51,9 sn, LTAFDB 14,7 sn).
4. **AFL etiketi setler arasında tutarsız.** CPSC2021'de 184 AFL aralığı toplam 0,44 saat tutuyor ve yalnızca iki hastanın (25 ve 79) 22 kaydında bulunuyor; resmî puanlama kodu AFL'yi AF ile birlikte sayıyor. SHDB-AF'te 35,82 saat, AFDB'de 1,63 saat AFL var; LTAFDB'de AFL etiketi yok. Birincil analizde AF/AFL kuralı Faz 2'de dondurulacak, diğeri duyarlılık analizi olacak.
5. **25 hastanın birden fazla sınıfta kaydı var.** Katmanlama kayıt sınıfına göre değil, hasta düzeyinde yapılmalı.
6. **Atak tanımı sonucu doğrudan etkiliyor.** LTAFDB'de AFIB aralıkları başka ritim işaretleriyle (SBR, VT, B, AB ve benzeri) bölünüyor: birleştirme olmadan 7.358 aralık, 30 sn'den kısa boşluklar birleştirilince 1.819. Atak birleştirme kuralı Faz 2'de dondurulmalı ve bütün modellere aynı biçimde uygulanmalı.
7. **"Etiketsiz" bölümlerin anlamı sete göre değişiyor.** CPSC2021'de AF dışı 721 kayıtta hiç ritim işareti yok; etiketsiz bölüm AF dışı ritim anlamına geliyor. NSRDB'de de ritim işareti yok. LTAFDB'de ise kayıt 64'te ilk ritim işareti 67.945. saniyede (yaklaşık 18,9 saat); bu bölüm AF dışı sayılamaz, "bilinmiyor" olarak değerlendirme dışında tutulmalı.
8. **Kullanılabilir dış kayıt sayıları.** SHDB-AF'te ritim etiketi 98 kayıtta var (2.330,7 saat; 21 AF'siz, 74 kısmi AF, 3 kayıtta AF yükü %95 ve üzeri). LTAFDB'de 84 kayıt (1 AF'siz, 52 kısmi, 31 kayıtta %95 ve üzeri). AFDB'de 00735 ve 03665 kayıtlarının sinyali yok; ham EKG modelleri 23 kayıtla, RR tabanlı modeller 25 kayıtla değerlendirilebilir.
9. **SHDB-AF sayım farkı (doğrulanamadı).** Dosyalarda 794 `(AFIB` işareti var; kaynak sayfasındaki tabloda 809 aralık yazıyor. Farkın nedeni belirlenemedi. Ayrıca dosyalarda sayfada belgelenmeyen `(AB` etiketi var (3 aralık). AFL (45), AT (57) ve PAT+NOD (9) sayıları sayfayla uyuşuyor.
10. **Örnekleme frekansı ve kanallar.** CPSC2021 ve SHDB-AF 200 Hz, LTAFDB ve NSRDB 128 Hz, AFDB 250 Hz. Kaynak sayfasına göre SHDB-AF özgün olarak 125 Hz'de kaydedilip 200 Hz'e yeniden örneklenmiş. Bütün setlerde iki kanal var, ancak derivasyonlar farklı (CPSC2021'de I ve II; diğerlerinde ECG1/ECG2 ya da adsız). Model belirli bir derivasyona bağlı olmamalı; ortak frekans ve kanal seçimi Faz 2'de dondurulacak.
11. **Sinyal kalitesi.** Kaba göstergelere göre sorunlu pencere oranı genel olarak düşük. Aykırı durumlar: CPSC2021 `data_12_7` kaydının 2. kanalında pencere standart sapması medyanı 14,4 mV (ölçek anormalliği, pencerelerin %90'ı yüksek genlikli); NSRDB'de dört kayıtta (19090, 19088, 19093, 19830) 1. kanalda pencerelerin %9-20'si düz. Kalite kuralı Faz 2'de tanımlanacak.

### Resmî CPSC2021 puanlama kodu (`python_entry/score_2021.py` incelemesi)

- Atak başlangıcı `(AFIB` ya da `(AFL` taşıyan annotation, bitişi `(N` taşıyan annotation; uç noktalar annotation sırası üzerinden tanımlı ve puan aralıkları komşu vuruş konumlarına göre hesaplanıyor.
- Kayıt sınıfı başlık yorumundan okunuyor. Tahmin sınıfı uç nokta sayısından türetiliyor: hiç atak yoksa AF dışı, kaydın tamamını kaplayan tek atak varsa kalıcı, diğer durumlarda paroksismal.
- Kod `np.float` kullanıyor; bu ad güncel NumPy sürümlerinde yok. Puanlama birebir taşınacak, yalnızca bu uyumluluk düzeltmesi yapılacak ve taşınan sürümün özgün kodla aynı sonucu verdiği test edilecek.

### Betikte yapılan düzeltmeler

İlk çalıştırmada üç sorun görüldü ve `src/faz0_eda.py` düzeltildi: (a) AFDB'nin sinyalsiz iki kaydı "sinyali var" sayılıyor ve süreleri sıfır görünüyordu; artık süre son annotation konumundan kestiriliyor; (b) bu yüzden örnek AF başlangıcı şekli (`fig6`) üretilememişti; (c) CPSC2021 dosyalarındaki `None` metni annotation sayımına giriyordu. Düzeltme yalnızca AFDB satırlarını ve şekil 6'yı etkiler; diğer setlerin sayıları değişmez.

### Sonraki adım

Faz 1: literatür taraması, bu beş veri tabanında Mamba/durum-uzay ve spiking ağ çalışmalarının yenilik teyidi, CPSC2021 resmî skoru için geçilecek sonuç tablosu. GPU gerektirmez.

Çalışma süresi: 0,9 dk; işçi sayısı: 8; kalite analizi: evet; tohum: 20261122.
