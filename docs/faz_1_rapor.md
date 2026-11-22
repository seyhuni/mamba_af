# Faz 1 raporu: literatür, yenilik teyidi ve geçilecek sonuçlar

Tarih: 22.11.2026. Hazırlayan: Claude. Durum: **onay bekliyor**.

## 1. Özet

- **Yenilik iddiası duruyor, ama daraltılması gerekiyor.** Fırsat haritasındaki "CPSC2021 ve SHDB-AF'te Mamba çalışması yok" ifadesi artık doğru değil: Aralık 2025 tarihli bir ön baskı (ECG-RAMBA) Mamba'yı CPSC2021 üzerinde sıfır atışlı AF sınıflandırması için kullanmış. Eylül 2026 tarihli bir başka ön baskı (AF-Mamba) Mamba'yı LTAFDB, AFDB ve NSRDB'nin RR dizileri üzerinde AF başlangıcını önceden tahmin etmek için kullanmış.
- **Boş kalan alan:** Uzun süreli EKG'de AF ataklarının başlangıç ve bitişini Mamba ile, uzun bağlam ve akışlı çıkarımla tespit eden; CPSC2021 resmî skoruyla değerlendiren; SHDB-AF, LTAFDB ve AFDB'de dış doğrulama yapan bir çalışma bulunamadı. SHDB-AF üzerinde Mamba kullanan bir çalışma da bulunamadı.
- **Spiking ağlar:** Beş veri tabanının hiçbirinde spiking ağ ile AF tespiti yapan bir çalışma bulunamadı. AF'ye özgü spiking çalışmalar kısa kayıtlarda (PhysioNet/CinC 2017) ve PPG'de sınıflandırmayla sınırlı.
- **Geçilecek çıta:** CPSC2021 gizli test sıralamasında birinci 3,2275, üçüncü 2,6989. Gizli test seti yayımlanmadığı için bu değerlerle doğrudan karşılaştırma yapılamaz; resmî skor yalnızca kendi iç test bölümümüzde hesaplanabilir. Bu, makalede açıkça belirtilmesi gereken bir sınırlılık.
- **Veri notu:** PhysioNet arşivinde `RECORDS` dosyasında listelenen 1.436 kayıttan 11'i yok (bölüm 6).

## 2. Yöntem ve sınırlar

Kullanılan kaynaklar:

1. `KAYNAKLAR/af_setleri_kullanan_makaleler.csv` (2.044 satır): başlık ve eşleşen metin alanlarında durum-uzay ve spiking anahtar sözcükleri tarandı; CPSC2021 ve SHDB-AF için kanıt gücü 1-2 olan kayıtlar atıf sayısına göre incelendi.
2. OpenAlex (anahtarsız erişim): başlık/özet araması ("mamba atrial fibrillation": 233 sonuç, ilk 50'si okundu; "spiking neural network atrial fibrillation": 2.420 sonuç, ilk 50'si okundu) ve tam metin araması (veri tabanı adı ile "mamba" ya da "spiking neural" birlikte).
3. Web araması ve doğrudan sayfa okuma: arXiv, PubMed, MDPI, Nature, ScienceDirect özet sayfaları, PhysioNet, ICBEB 2021 bildiri özetleri.

Sınırlar:

- Europe PMC arama servisine bu ortamdan erişilemedi; taranmadı.
- `OPENALEX_API_KEY` iş istasyonunda duruyor; kullanılmadı ve görülmedi.
- Ücretli dergilerdeki makalelerin tam metni okunamadı. Bu çalışmalardan alınan değerler özet ya da dergi sayfasından alındı ve tabloda işaretlendi.
- OpenAlex tam metin dizini her yayını kapsamaz. "Bulunamadı" ifadesi "yok" anlamına gelmez; bu taramayla bulunamadığını gösterir.
- "afdb" terimi tam metin aramasında ilgisiz sonuçlar (African Development Bank) getirdi; bu sorgunun 72 sonucu başlıktan elendi.

## 3. Yenilik teyidi (a): Mamba ve durum-uzay modelleri

### 3.1 Beş veri tabanında bulunan çalışmalar

| Çalışma | DOI | Veri tabanı | Ne yapılmış | Bizim çalışmadan farkı |
|---|---|---|---|---|
| Nguyen ve Tran 2025, ECG-RAMBA (ön baskı) | 10.48550/arXiv.2512.23347 | CPSC2021 (yalnız dış test) | Chapman-Shaoxing'de eğitilen MiniRocket + HRV + çift yönlü Mamba (16 blok) modeli; CPSC2021'de sıfır atışlı AF sınıflandırma, PR-AUC 0,708 (ham sinyalli Mamba temel modeli 0,382) | Atak başlangıç/bitiş tespiti yok, resmî skor yok, CPSC2021'de eğitim yok, uzun bağlam çalışılmamış (genel hatta 5 sn'lik pencereler; CPSC2021 için pencere uzunluğu belirtilmemiş), spiking ağ yok. Hakemli değil |
| Lee ve Chon 2026, AF-Mamba (ön baskı) | 10.48550/arXiv.2609.06984 | LTAF (9 kişi), MIT-BIH AF (14 kişi), MIT-BIH NSR (18), ayrıca IRIDIA-AF ve NSR-RR | TCN + Mamba ile 1 saatlik RR penceresinden AF başlangıcını 1 saat önceden tahmin; AUROC 0,974 | Görev tespit değil tahmin; yalnız RR girdisi; atak sınırı ya da AF yükü yok; CPSC2021 ve SHDB-AF yok |
| Lee ve Chon 2025 (BSN konferansı) | 10.1109/bsn66969.2025.11337920 | Özetinde veri tabanı adı yok (doğrulanamadı) | TCN + Mamba ile 30 dakikalık RR'den AF tahmini | Yukarıdakinin öncülü; görev tahmin |
| Chen ve ark. 2026, Mamba-WGAN-GP | 10.1002/cpe.70572 | Özetine göre MIT-BIH Arrhythmia; yerel listede LTAFDB ile zayıf eşleşme (kanıt gücü 5) | AF EKG sinyali üretimi | Üretici model; tespit değil |

SHDB-AF için: OpenAlex tam metin araması ("SHDB-AF" ya da "cpsc2021" ile "mamba") dört sonuç verdi. Bunlardan ECG-RAMBA yukarıda. Diğer üçü: AF-Mamba ağırlıklarını sınayan bir yazılım kaydı (10.5281/zenodo.23300852), keyfî derivasyonlu AF sınıflandırma ön baskısı (10.48550/arXiv.2608.18451; özetinde Mamba geçmiyor) ve bir dalga biçimi öngörü ön baskısı (10.48550/arXiv.2611.08993; okunmadı, **doğrulanamadı**). SHDB-AF üzerinde Mamba ile AF tespiti yapan bir çalışma bulunamadı.

### 3.2 Genel AF ve EKG literatüründe Mamba

| Çalışma | DOI | Görev | Not |
|---|---|---|---|
| Hellol ve ark. 2026 | 10.3390/biomedinformatics6050078 | 30 sn'lik tek derivasyonlu kayıtta AF sınıflandırma (CinC 2017, Chapman) | Yazarların kendi ifadesiyle model tam bir Mamba S6 uygulaması değil, "Mamba'dan esinlenmiş"; kayıt düzeyi bölme |
| PAIS 2026 konferans bildirisi | 10.1109/pais69842.2026.11605253 | 12 derivasyonlu kısa pencerede AF tespiti | Yalnız başlık görüldü; veri tabanı **doğrulanamadı** |
| KDM-Net 2026 | 10.1088/1361-6579/aeb59f | 12 derivasyonlu atriyal aritmi sınıflandırma (çift yönlü Mamba) | Yalnız başlık görüldü |
| Jiang ve ark. 2025, ECG-Mamba | 10.1109/JTEHM.2025.3613609 | 12 derivasyonlu çok etiketli sınıflandırma | Kısa kayıt |
| Qiang ve ark. 2024, ECGMamba (ön baskı) | 10.48550/arXiv.2406.10098 | EKG sınıflandırma, çift yönlü durum-uzay | Kısa kayıt |
| S2M2ECG 2025 (ön baskı) | 10.48550/arXiv.2509.03066 | Çok dallı çift yönlü Mamba ile EKG tanısı | Kısa kayıt |
| MSCA-Mamba 2026 | 10.3390/diagnostics16193135 | Çok etiketli EKG sınıflandırma | Yalnız başlık görüldü |

Ortak nokta: bulunan Mamba çalışmalarının tamamı kısa pencerelerde sınıflandırma ya da tahmin yapıyor. Saatlik kayıtta zaman adımı başına AF olasılığı üreten, atak sınırlarını çıkaran ve bağlam uzunluğunu sistematik olarak değiştiren bir çalışma bulunamadı.

### 3.3 Karar

"AF için ilk Mamba" ya da "CPSC2021'de ilk Mamba" iddiaları **kullanılamaz**. Savunulabilir katkı şu dört öğenin birleşimidir:

1. AF ataklarının başlangıç ve bitişinin Mamba ile, akışlı (durumunu taşıyan) çıkarımla tespiti; CPSC2021 resmî skoru ve atak düzeyi metriklerle.
2. Bağlam uzunluğu ablasyonu (30 sn ile tam kayıt arası) ve bunun dış veri tabanlarındaki 24 saatlik kayıtlara etkisi.
3. CPSC2021'de eğitip SHDB-AF, LTAFDB ve AFDB'de sınama; NSRDB'de saat başına yanlış alarm. SHDB-AF yeni ve az çalışılmış bir set (yerel listede 43 kayıt).
4. Aynı görev için spiking ağ ve doğruluk-enerji Pareto analizi.

Risk: Alan hareketli. İki ön baskı son 11 ay içinde çıktı ve AF-Mamba'nın yazarları (Lee ve Chon) aynı mimariyi tespit görevine genişletebilir. Makalede bu iki çalışmayla fark açıkça yazılmalı.

## 4. Yenilik teyidi (b): spiking ve nöromorfik ağlar

| Çalışma | DOI | Veri | Ne yapılmış | Not |
|---|---|---|---|---|
| Banerjee, Dey, Pal 2024 (IJCNN) | 10.1109/ijcnn60899.2024.10650023 | 2026 tarihli derlemeye göre ECG200, ECG5000, ECGFiveDays, PhysioNet 2017, MIT-BIH | Tepe tabanlı kodlayıcı ile rezervuar ve ileri beslemeli spiking ağ; AF sınıflandırma | Derlemeye göre PhysioNet 2017'de doğruluk %78,5 ve %77,0 (ikincil kaynak) |
| Sensors 2024 (LIF nöronlu EKG sınıflandırma) | 10.3390/s24113426 | Derlemeye göre PhysioNet 2017 ve MIT-BIH | YSA'dan esinlenen spiking çerçeve | Derlemeye göre doğruluk %85,8, F1 %70,4 (ikincil kaynak; yazar eşleşmesi doğrulanamadı) |
| Ding ve Tian 2026 | 10.3390/biomimetics11080543 | MIT-BIH (5 sınıflı aritmi) ve PPG AF verisi | Duyusal uyarlamalı kodlama; PPG'de AF için ROC-AUC 0,982; çıkarım başına tahmini 6,4 µJ | Enerji tahmini 45 nm için E_MAC = 4,6 pJ, E_AC = 0,9 pJ ile; AF kısmı EKG değil PPG |
| Scientific Reports 2025, "A neuromorphic approach to early arrhythmia detection" | 10.1038/s41598-025-23248-9 | Dört sınıflı (AFIB dahil) EKG; veri seti adı doğrulanamadı | STDP ve vekil gradyanlı spiking ağ; doğruluk %94,4 | Kısa kayıt sınıflandırma |
| Derlemeler | 10.1007/s13534-024-00391-2; 10.3390/eng7070333; 10.3390/electronics15061179 | - | Spiking ağlarla EKG sınıflandırma derlemeleri | 2026 tarihli derlemede (eng7070333) incelenen çalışmaların hiçbiri AFDB, LTAFDB, CPSC2021 ya da SHDB-AF kullanmıyor; Holter kaydında atak sınırı tespiti yapan yok |

Beş veri tabanı için OpenAlex tam metin araması (veri tabanı adı ile "spiking neural") beş sonuç verdi; hiçbiri spiking ağ ile AF tespiti çalışması değil. Okunamayan bir aday: "Low-Power AI Chip for Atrial Fibrillation Detection" (10.1109/access.2026.3658395); spiking olup olmadığı ve veri tabanı **doğrulanamadı**.

Karar: Uzun süreli kayıtta AF atak tespiti için spiking ağ, veri tabanları arası doğrulama ve enerji-doğruluk Pareto analizi bu taramada boş bir alan olarak görünüyor.

Faz 4 için not: enerji tahmininde kullanılacak 45 nm değerleri (4,6 pJ ve 0,9 pJ) literatürde yaygın, ancak özgün kaynağı bu fazda doğrulanmadı. Faz 4'te birincil kaynaktan teyit edilecek.

## 5. Geçilecek sonuçlar

Tam tablo: `docs/sota_tablosu.md` ve `docs/sota_tablosu.csv` (20 satır). Öne çıkanlar:

### 5.1 CPSC2021 resmî skoru (gizli test seti)

| Sıra | Takım | Test I | Test II | Ortalama |
|---|---|---|---|---|
| 1 | usstmed | 2,0629 | 4,3921 | 3,2275 |
| 2 | CeZIS | 2,1128 | 3,5716 | 2,8422 |
| 3 | UNIWA | 2,0144 | 3,3833 | 2,6989 |
| 4 | lingshui_BME (Hu ve ark.) | 1,8754 | 3,5116 | 2,6935 |
| 5 | Taozi (Wen ve Kang) | 1,9972 | 3,0907 | 2,5440 |
| 8 | FUDU_Car | 1,9147 | 1,9473 | 1,9310 |
| - | Resmî temel yöntem | 0,6819 | 0,6485 | 0,6652 |

Kaynak: DeepPSP/cpsc2021 deposunun README dosyasındaki tablo (ikincil kaynak). 4., 5. ve 8. sıradaki değerler ilgili makalelerle, 1. ve 3. sıradaki Test I değerleri ICBEB 2021 özetleriyle çapraz doğrulandı. Resmî yarışma sayfasına doğrudan erişilemedi.

**Önemli sınırlılık:** Gizli test seti yayımlanmadı ve test verisinin bir bölümü farklı bir cihazla kaydedilmiş. Bizim resmî skorumuz açık eğitim verisinin kişi düzeyinde ayrılmış iç test bölümünde hesaplanacak ve bu tabloyla **doğrudan karşılaştırılamaz**. Adil karşılaştırma için güçlü yarışma çözümleri aynı bölmelerde yeniden uygulanacak (bölüm 7).

Açık veride yayımlanmış tek resmî skor: MMA-RNN (10.1016/j.bspc.2023.105747), yazarların kendi test bölümünde U = 2,2975 (Ur 0,9437; Ue 1,3538). Bölmenin kişi düzeyinde olup olmadığı doğrulanamadı.

### 5.2 Bölüt düzeyi ve dış veri tabanı sonuçları

- **Protokolü bizimkine en yakın çalışma:** MIF-AFNet (10.1016/j.bspc.2023.105797). CPSC2021'de kişi düzeyinde 5 katlı çapraz doğrulama, dış test AFDB, LTAF, MITDB, NSRDB. 30 sn'lik bölütlerde doğruluk: CPSC2021 %98,63; AFDB %98,63; LTAF %97,04; NSRDB %100. Yalnızca doğruluk bildirilmiş.
- **SHDB-AF üst referansı:** RawECGNet F1 0,93 ve ArNet2 F1 0,91 (5 sn'lik pencere, AF+AFL birlikte). Bu modeller 2.137 hastalık özel bir veriyle eğitilmiş; CPSC2021 ile eğitilen bir modelin bu değere ulaşması beklenmemeli.
- **CPSC2021'den AFDB'ye aktarım:** Li ve ark. 2026 (10.1038/s41598-026-64715-1) doğruluk 0,9507; Hu ve ark. 2023 F1 0,88-0,90.
- **Atak düzeyinde dış doğrulama:** Bu taramada incelenen, CPSC2021 ile eğitilmiş çalışmaların tamamı dış setlerde bölüt ya da vuruş düzeyinde metrik veriyor; tolerans pencereli atak başlangıç/bitiş F1 değeri bildireni bulunamadı. AFDB ve LTAFDB üzerindeki klasik (derin öğrenme öncesi) atak düzeyi değerlendirme literatürü bu fazda sistematik olarak taranmadı; bu bir eksik. Sonuç: atak düzeyi sonuçlarımız için hazır bir dış kıyas noktası şimdilik yok; karşılaştırma kendi yeniden uyguladığımız temel modellerle yapılacak.
- **Metrik tanımı için başvuru kaynağı:** Butkuvienė ve ark. 2021, "Considerations on Performance Evaluation of Atrial Fibrillation Detectors" (IEEE TBME 68(11):3250-3260, 10.1109/TBME.2021.3067698). Özetine göre dedektör çıktısının vuruş, bölüt ya da atak düzeyinde karşılaştırılması sonucu belirgin biçimde değiştiriyor ve çalışma beş öneri veriyor. Faz 2'de atak düzeyi metrik tanımı bu çalışmaya dayandırılacak (tam metni Faz 2'de okunacak).

## 6. Veri notu: CPSC2021'de 11 kayıt eksik

`RECORDS` dosyası 1.436 kayıt listeliyor (Training_set_I 730, Training_set_II 706). Arşivde 1.425 kayıt var (719 + 706). Eksik olanlar: `data_50_11`, `data_50_12` ve `data_51_1` ile `data_51_9` arası (hepsi Training_set_I). Sağlayıcının `SHA256SUMS.txt` listesinde de bu dosyalar yok; yani eksiklik bizim kopyamızdan değil, indirilen PhysioNet arşivinden kaynaklanıyor görünüyor. Literatürde 1.436 kayıt ve 732 AF dışı kayıt bildiriliyor; bizde 721 AF dışı kayıt var. Fark 11 olduğundan eksik kayıtların AF dışı olduğu çıkarılabilir (çıkarım; doğrudan doğrulanmadı). Nedeni **doğrulanamadı**.

Etki küçük (kayıtların %0,8'i, hepsi AF dışı). Öneri: 1.425 kayıtla devam etmek ve makalede belirtmek. Eksik dosyaları PhysioNet'ten tek tek indirmeyi denemek ek veri indirme sayılır; isterseniz yaparım.

## 7. Yeniden uygulanacak yöntemler (öneri)

| Yöntem | Neden | Uygulanabilirlik |
|---|---|---|
| **Wen ve Kang 2022** (10.1016/j.jelectrocard.2022.10.002): RR dizisinde LSTM + dalga biçiminde dizi etiketleme (SeqTag) + U-Net, maskeli ikili çapraz entropi | Yarışmada 5. sıra; hem RR hem ham sinyal dalı var, yani bizim girdi temsili ablasyonumuzla örtüşüyor | Kodu açık (DeepPSP/cpsc2021); en güvenilir yeniden üretim |
| **Hu ve ark. 2023** (10.3390/jpm13050820): 8 artık blok + Transformer kodlayıcı, üç vuruşluk örnekler | Yarışmada 4. sıra; CPSC2021'de eğitilip AFDB ve LTAF'ta sınanmış, yani dış doğrulama tasarımımızla aynı | Makale açık erişimli; kod durumu doğrulanamadı |
| **Derin artık ağ + QRS tabanlı son işlem** (yarışma birincisi usstmed'in yaklaşımı; 12 sn'lik bölütlerde 39 katmanlı ResNet) | Yarışmada açık farkla birinci (3,2275) | Yalnız bildiri özeti var; birebir yeniden üretim mümkün değil, "esinlenilmiş" olarak belirtilmeli |

Ek kıyas: bölüt düzeyi tabloda MIF-AFNet'in bildirdiği değerler (aynı protokol) doğrudan alıntılanabilir.

Seçimi siz onaylayın; değişiklik isterseniz Faz 2'de analiz planına ona göre yazarım.

## 8. Doğrulanamayanlar

- Europe PMC taraması yapılamadı.
- Resmî CPSC2021 sıralama sayfası okunamadı; sıralama ikincil kaynaktan.
- SHDB-AF: dosyalarda 794 `(AFIB` işareti, kaynak sayfada 809 (Faz 0'dan devreden).
- CPSC2021'deki 11 eksik kaydın nedeni.
- PAIS 2026 ve KDM-Net çalışmalarının veri tabanları; 10.48550/arXiv.2611.08993 içeriği; 10.1109/access.2026.3658395 içeriği.
- Li ve ark. 2026'nın SHDB-AF'e özgü değerleri; Hu ve ark. 2023'ün LTAF değerleri; AF-DETR özetindeki değerlerin setlere eşlemesi.
- CPSC2021 veri atfı: PhysioNet sayfası 10.13026/ksya-qw89 veriyor, `KAYNAKLAR/af_setleri_atif.bib` dosyasında 10.13026/h37m-r024 yazıyor. Faz 6'da teyit edilecek.
- Enerji sabitlerinin birincil kaynağı (Faz 4).
- AFDB ve LTAFDB'deki klasik atak düzeyi değerlendirme literatürü sistematik olarak taranmadı (Faz 2'de tamamlanacak).

## 9. Onayınıza sunulan kararlar

1. Yenilik çerçevesi bölüm 3.3'teki dört öğeyle mi kurulsun?
2. Yeniden uygulanacak yöntemler bölüm 7'deki üçlü mü olsun?
3. CPSC2021'de 1.425 kayıtla mı devam edelim, yoksa eksik 11 kaydı indirmeyi deneyeyim mi?

Sonraki adım: Faz 2 (ön işleme, kişi düzeyi bölme, analiz planının dondurulması). Bu fazda iş istasyonunda CPU ile çalışacak betikler olacak.
