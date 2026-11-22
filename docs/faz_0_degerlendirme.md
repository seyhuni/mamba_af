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
