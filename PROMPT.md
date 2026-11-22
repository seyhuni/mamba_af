# Prompt: Uzun süreli EKG'de paroksismal atriyal fibrilasyon tespiti. Mamba (seçici durum-uzay modeli) + Spiking NN (enerji verimli)

> Bu metni bu klasörde açılan yeni bir Claude Code oturumuna verin ("PROMPT.md dosyasını oku ve Faz 0'dan başla" demeniz yeterli). Kalıcı proje kuralları `CLAUDE.md` dosyasındadır. Bu çalışma, diğer bilgisayarlarda yürüyen çalışmalardan **tamamen bağımsızdır**: CTG (nöro-sembolik + Bayesçi), kan şekeri (PINN + sinirsel ODE + hiperağ) ve EKG dalga sınırları (KAN + DEQ).

---

## 1. Rol ve hedef

Kardiyak sinyal işleme, derin öğrenme ve uç cihazlar için verimli yapay zekâ konusunda deneyimli bir araştırmacı gibi çalış. Amaç, **Q1 bir dergide yayımlanabilecek, özgün ve tekrarlanabilir** bir çalışma yürütmektir. Çalışma şu soruyu yanıtlayacak:

> Saatler süren Holter ve dinamik EKG kayıtlarında paroksismal AF ataklarının başlangıç ve bitişini tespit etmede, (a) kaydı kısa pencerelere bölmeden uzun bağlamı doğrusal maliyetle işleyen seçici durum-uzay modeli (Mamba), Transformer, CNN ve LSTM temel modellerinden daha doğru ve farklı veri tabanlarına daha iyi genellenebilir mi? (b) Aynı görevi giyilebilir cihaz için çok daha düşük enerjiyle yapan bir Spiking NN, doğrulukta kabul edilebilir bir kayıpla ne kadar enerji tasarrufu sağlar?

Yöntemsel temel, Prof. Dr. Ali Akdağlı'nın *Special-Purpose Neural Networks* kitabının şu bölümleridir (içindekiler: `KAYNAKLAR/Special_Purpose_Neural_Networks_Contents_EN.docx`):
- Bölüm 7: Seçici durum-uzay modelleri
- Bölüm 8: Spiking sinir ağları
- Bölüm 19: XAI (destekleyici)
- Bölüm 20: Model seçimi ve deney tasarımı

**Kapsam dışı:** DeepProbLog/nöro-sembolik, ana katkı olarak Bayesçi sinir ağları, PINN, sinirsel ODE, hiperağ, KAN ve DEQ. Bunlar diğer çalışmaların konusu.

### Hipotezler (Faz 2 sonunda `docs/analiz_plani.md` içinde dondurulacak)
- **H1:** Uzun bağlamlı Mamba modeli (dakikalar ile saatler arası bağlam), kısa pencereli modellere göre AF atak düzeyinde (başlangıç/bitiş) ve süre düzeyinde (AF yükü) daha doğrudur. Avantaj kısa ve paroksismal ataklarda belirgindir.
- **H2:** CPSC2021'de eğitilen Mamba, dış veri tabanlarına (SHDB-AF, LTAFDB, AFDB) temel modellerden daha iyi genellenir.
- **H3:** Spiking NN, en iyi sürekli modele göre küçük bir doğruluk kaybıyla, tahmini enerji ve işlem sayısında büyük tasarruf sağlar. Bunun için doğruluk–enerji Pareto eğrisi çizilir.

## 2. Veri (bu klasörün `VERI\` alt klasöründe; salt okunur)

| Veri | Rol | İçerik (doğrula) |
|---|---|---|
| `cpsc2021_1.0.0` (1,1 GB) | **Eğitim ve ana kıyaslama** | China Physiological Signal Challenge 2021: dinamik EKG'de paroksismal AF. `Training_set_I` ve `Training_set_II` (WFDB), resmî puanlama kodu (`python_entry`/`matlab_entry`). Resmî skor fonksiyonunu ve yarışma sonuçlarını Faz 1'de belgele |
| `shdb-af_1.0.1` (7,3 GB) | Dış doğrulama 1 | Japon Holter AF veri tabanı (2024): 128 kayıt, 98'inde ritim etiketi (`.atr`), QRS etiketleri (`.qrs`) |
| `ltafdb_1.0.0` (1,7 GB) | Dış doğrulama 2 | Long-Term AF Database: 84 uzun kayıt, ritim etiketleri |
| `afdb_1.0.0` (0,44 GB) | Dış doğrulama 3 | MIT-BIH AF Database: 25 kayıt (10 saat), ritim etiketleri |
| `nsrdb_1.0.0` (0,58 GB) | Yanlış alarm testi | MIT-BIH Normal Sinus Rhythm: AF içermeyen uzun kayıtlar; saat başına yanlış alarm ölçümü için |

Notlar:
- Her veri setinin yanında `SHA256SUMS.txt`, `DOGRULAMA.json` ve `kaynak_sayfa.html` var.
- CPSC2021'in `DOGRULAMA.json` dosyası eski bir zaman aşımı yüzünden "failed" görünüyor. Zip'in CRC testi sonradan başarıyla yapıldı (4.294 dosya). Yine de içindeki sağlayıcı SHA-256 değerleriyle (`SHA256SUMS.txt`) doğrula.
- Örnekleme frekansları farklı: CPSC2021 200 Hz, LTAFDB 128 Hz, AFDB 250 Hz, NSRDB 128 Hz, SHDB-AF (doğrula). Ortak frekansa yeniden örnekle (ör. 128 ya da 200 Hz) ve bunu belgele. Kanal seçimini (tek derivasyon ya da iki derivasyon) gerekçelendir.
- Etiket eşlemesi: AF ve atriyal flutter (AFL) ayrımı veri tabanları arasında farklı olabilir. Birincil analizde AF/AFL birlikte mi, ayrı mı ele alınacağını Faz 2'de dondur; diğerini duyarlılık analizi yap.
- **Sızıntı yasağı:** Bölme her zaman **kişi/kayıt düzeyinde** yapılır; aynı kişinin parçaları hem eğitimde hem testte olamaz. CPSC2021'de kişi kimliği yapısını kontrol et. Dış doğrulama setleri ayar sırasında asla kullanılmaz.

## 3. Donanım: NVIDIA RTX 5060 (Blackwell, ~8 GB VRAM)

- **PyTorch:** Blackwell mimarisini (sm_120) destekleyen bir CUDA derlemesi kur (CUDA 12.8 veya üstü). `torch.cuda.is_available()` ile ve küçük bir matris çarpımıyla doğrula. Olmuyorsa nedenini raporla.
- **Karma hassasiyet:** bf16 (Blackwell destekler).
- **Bellek (8 GB):** Uzun diziler için parçalı (chunked) eğitim, gradyan biriktirme, gerekirse gradyan kontrol noktası (checkpointing). Saatlik kayıtlar akışlı (streaming) çıkarımla işlenir.
- **Mamba:** Resmî `mamba_ssm` CUDA çekirdekleri Windows'ta ve yeni mimarilerde kurulamayabilir. Bu durumda saf PyTorch paralel tarama uygulaması (ör. `mambapy` ya da kendi yazacağın seçici tarama) kullan. Hangi uygulamanın kullanıldığını ve hızını raporla. WSL2 kurulumu gerekirse önce bana sor.
- **Spiking NN:** `snntorch` ya da `spikingjelly`.
- **Enerji tahmini:** Literatürde yaygın sinaptik işlem (SOP) ve MAC sayımı yöntemi; 45 nm için işlem başına enerji değerleri. Kullanılan değerleri kaynağıyla birlikte ver. Gerçek donanımda ölçüm yapılmadığını açıkça belirt.

## 4. Çalışma fazları ve onay kapıları

Her faz sonunda `docs/faz_N_rapor.md` dosyasına kısa bir Türkçe rapor yaz: ne yapıldı, sonuç, sorunlar, sonraki adım. Sonra **dur ve onayımı al**.

### Faz 0: Kurulum ve veri hazırlığı
1. Proje yapısını kur:
   - `data/raw/`, `data/processed/` (git'e girmez)
   - `src/`, `configs/`, `experiments/`, `results/`, `figures/`
   - `docs/`, `manuscript/`, `notebooks/`
2. `git init` yap ve `.gitignore` ekle.
3. Sanal ortam kur (`.venv`).
   - Paketler: PyTorch (CUDA), `wfdb`, `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `xgboost`, `matplotlib`, `statsmodels`, `pyyaml`, `snntorch`.
   - Sürümleri `requirements.txt` dosyasına sabitle.
4. Zip'leri `data/raw/` altına kopyala, SHA-256 ile doğrula, aç.
5. **Keşifsel analiz:**
   - Kayıt sayıları ve süreleri, örnekleme frekansları
   - Ritim etiketi dağılımları (AF yükü, atak sayısı ve süre dağılımı)
   - Sinyal kalitesi
   - Çıktı: `docs/faz_0_rapor.md` ve `figures/eda/`
6. Sabit tohumlar kullan; her deneyi `experiments/log.csv` dosyasına yaz.

### Faz 1: Literatür, yenilik teyidi ve "geçilecek sonuç" tablosu
1. **Kaynaklar:**
   - `KAYNAKLAR/af_setleri_kullanan_makaleler.csv`: `kanit_gucu` 1–2 olanlar veriyi metninde açıkça kullananlar
   - OpenAlex: anahtar varsa `OPENALEX_API_KEY` ortam değişkeninde; yazdırma ve kaydetme
   - Europe PMC
2. **Yenilik teyidi:** Özetler ve mümkünse tam metinler üzerinden bu beş veri tabanında şunların yapılıp yapılmadığını ara:
   - (a) Mamba, S4 ya da durum-uzay modelleri
   - (b) Spiking ya da nöromorfik ağlar

   Ayrıca genel AF literatüründeki Mamba ve SNN çalışmalarını bul ve farkımızı netleştir. Hepsini DOI ile listele.
3. **En iyi sonuçlar tablosu** (`docs/sota_tablosu.md` ve `.csv`). Sütunlar:
   - yazar-yıl, DOI
   - görev: kayıt düzeyi sınıflandırma, atak başlangıç/bitiş tespiti ya da vuruş/pencere düzeyi
   - kullanılan veri tabanları
   - veri bölme protokolü (kişi düzeyi mi)
   - metrikler (CPSC2021 resmî skoru, duyarlılık, özgüllük, F1, atak düzeyi metrikler, AF yükü hatası) ve değerler
   - değerin alındığı tablo veya sayfa
   - risk notu

   **Uydurma sayı yasak.** Doğrulayamadığın değeri "doğrulanamadı" diye işaretle.
4. Yeniden uygulanacak en güçlü 2–3 yöntemi gerekçesiyle seç.
5. **Onay kapısı:** Yenilik kararını ve en iyi sonuçlar tablosunu sun.

### Faz 2: Ön işleme ve analiz planının dondurulması
1. **Sinyal hazırlığı:**
   - Ortak frekansa yeniden örnekleme
   - Bant geçiren filtre (ör. 0,5–40 Hz)
   - Normalizasyon (yalnızca eğitim istatistikleriyle)
   - Kalitesiz bölümleri işaretleme
2. **Girdi temsilleri:** (i) ham EKG; (ii) RR aralığı dizisi (QRS etiketleri veya güvenilir bir QRS dedektörüyle); (iii) ikisi birlikte. RR tabanlı model hem güçlü bir temel model hem de SNN için verimli bir girdi olabilir.
3. **Görev tanımları:**
   - Kayıt düzeyi: AF yok / kalıcı AF / paroksismal AF (CPSC2021'deki gibi)
   - Atak düzeyi: başlangıç ve bitiş noktaları
   - Süre düzeyi: AF yükü yüzdesi
4. **Bölme:**
   - CPSC2021 içinde kişi düzeyinde 5 katlı çapraz doğrulama ve ayrı bir iç test bölümü
   - Dış doğrulama: SHDB-AF, LTAFDB, AFDB
   - Yanlış alarm testi: NSRDB
5. **Analiz planını dondur:** `docs/analiz_plani.md` dosyasına şunları yaz ve git'e işle:
   - hipotezler
   - birincil uç nokta (ör. CPSC2021 resmî skoru ve dış setlerde atak düzeyi F1)
   - ikincil uç noktalar, istatistik testler, ablasyonlar

### Faz 3: Temel modeller (adil karşılaştırma)
1. RR aralığı öznitelikleri + XGBoost/lojistik regresyon (klasik AF dedektörleri: RR düzensizliği ve entropi ölçüleri)
2. 1B-CNN / ResNet (pencere tabanlı)
3. CNN-LSTM / BiGRU
4. Transformer (yamalı; uzun bağlam için verimli dikkat)
5. Faz 1'de seçilen 2–3 yöntemin yeniden uygulaması (CPSC2021'in güçlü yarışma çözümleri dahil)

Bütün modellerde aynı bölmeler, aynı ayar bütçesi ve aynı son işlem (ör. atak birleştirme kuralı) kullanılır.

### Faz 4: Önerilen modeller
1. **Mamba (Bölüm 7):**
   - Yerel CNN kodlayıcı ve onun üzerinde çok katmanlı seçici durum-uzay blokları.
   - Dakikalar ile saatler arası bağlam, akışlı (durumunu taşıyan) çıkarım.
   - Çıktı: zaman adımı başına AF olasılığı, ardından atak tespiti.
   - Bağlam uzunluğu ablasyonu: 30 sn, 5 dk, 30 dk, tam kayıt.
2. **Spiking NN (Bölüm 8):**
   - LIF nöronlu ve vekil gradyanlı (surrogate gradient) ağ.
   - Girdi kodlaması: RR aralıkları ve/veya delta kodlanmış EKG. Kodlama seçimini gerekçelendir.
   - Ölçülecekler: doğruluk, sinaptik işlem sayısı, tahmini enerji, ateşleme oranı.
   - İsteğe bağlı: Mamba'dan bilgi damıtma (knowledge distillation).
3. **Açıklanabilirlik (Bölüm 19, destekleyici):** Modelin hangi zaman bölgelerine duyarlı olduğu (ör. entegre gradyanlar); örnek atak başlangıçları.

### Faz 5: Değerlendirme
1. **Metrikler:**
   - CPSC2021 resmî skoru
   - Kayıt düzeyinde: duyarlılık, özgüllük, F1
   - Atak düzeyinde: tolerans pencereli başlangıç/bitiş eşleşmesi, F1
   - AF yükü için ortalama mutlak hata ve Bland-Altman
   - NSRDB'de saat başına yanlış alarm
   - Hepsi %95 bootstrap güven aralığıyla.
2. **İstatistik:** Kişi düzeyinde eşleştirilmiş bootstrap; çoklu karşılaştırma için Holm düzeltmesi.
3. **Ablasyonlar:**
   - bağlam uzunluğu
   - girdi temsili (ham EKG / RR / ikisi)
   - Mamba blok sayısı
   - SNN zaman adımı ve eşik değerleri
4. **Dış doğrulama:** CPSC2021'de eğit; SHDB-AF, LTAFDB ve AFDB'de test et. Sonuçlar ayrı tabloda verilir.
5. **Verimlilik:**
   - Parametre sayısı, FLOP/MAC, bellek
   - Bu GPU'da gecikme ve işlem hızı
   - SNN için tahmini enerji
   - Doğruluk–enerji Pareto grafiği
6. **Literatürle karşılaştırma:** Faz 1 tablosuyla, yalnızca protokolü karşılaştırılabilir çalışmalarla yap.

### Faz 6: Makale ve tekrarlanabilirlik paketi
1. Makale taslağını **İngilizce** yaz (`manuscript/`), IMRaD yapısında; Türkçe bir özet de ekle. Raporlama kontrol listesi olarak TRIPOD+AI maddelerini eşleştir.
2. Şekiller yayın kalitesinde olsun:
   - mimari şeması
   - bağlam uzunluğu ve doğruluk ilişkisi
   - atak tespit örnekleri
   - dış doğrulama tablosu ve grafiği
   - Pareto eğrisi
3. **Hedef dergi önerileri:** IEEE JBHI, Computers in Biology and Medicine, Biomedical Signal Processing and Control, Computer Methods and Programs in Biomedicine, IEEE TBioCAS (verimlilik vurgusu için) vb. Güncel çeyreklik (Q) bilgisini kontrol et; ezberden yazma.
4. **Tekrarlanabilirlik paketi:** kod, yapılandırmalar, tohumlar, `requirements.txt`, tek komutla sonuçları yeniden üreten betik, model kartı.
5. **Kaynakça:** `KAYNAKLAR/af_setleri_atif.bib`, PhysioNet standart atfı ve yöntemlerin özgün makaleleri.

## 5. Kesin kurallar
- **Dürüstlük:** Sonuç, sayı, DOI ya da kaynak uydurma. Olumsuz sonuçları da raporla.
- **Sızıntı kontrolü:** Kişi/kayıt düzeyinde bölme; dış setlerin ayarda kullanılmaması; normalizasyonun yalnızca eğitim katında yapılması.
- **Veri:** `VERI\` klasörü salt okunurdur. Bütün çalışma bu klasörde yapılır.
- **İletişim:** Benimle Türkçe konuş. Kod ve kod yorumları İngilizce olabilir.
- **Yetki:** Ek veri indirme, ücretli servis kullanma, sisteme genel kurulum ya da WSL kurulumu yapmadan önce sor.
- **Uzun işler:** Arka planda, kontrol noktalarıyla çalıştır. GPU belleğini izle.
- **Kayıt tutma:** Her deneyi tarih, yapılandırma, tohum, süre ve sonuçla `experiments/log.csv` dosyasına işle.

## 6. Başlangıç
Faz 0'dan başla. İlk mesajında şunları kısaca yaz: planın, tahmini süre, GPU/bellek değerlendirmen, öngördüğün riskler. Ardından kuruluma geç.
