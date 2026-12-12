# Faz 6 raporu: makale taslağı ve tekrarlanabilirlik paketi

Tarih: 2 Aralık 2026 (ikinci tur: bölüm 13; üçüncü tur: bölüm 14). Durum: **makale v1.0 ve gönderim paketi hazır; yazarların son okuması ve onayı bekleniyor.** Bu fazda yeni deney yapılmadı; bütün sayılar Faz 0-5 çıktılarından alındı.

## 1. Kullanıcı kararları (2 Aralık 2026)

1. Faz 6'ya geçildi.
2. Faz 5'te ertelenen işler (ikinci kanal, kalite duyarlılık analizi, bütün modeller için MAC sayımı, gecikme ölçümü) Faz 6'ya **dahil edilmedi**; makalede "bu sürümde yapılmadı" diye yazıldı (bölüm 2.11, madde 4).
3. Makale çerçevesi için öneri istendi; öneri bölüm 2'dedir.

## 2. Makale çerçevesi önerisi

### 2.1 Önerilen çerçeve

**Planı önceden dondurulmuş bir karşılaştırma ve dış doğrulama çalışması.** Ana ileti başlıkta: süre düzeyindeki doğruluk atak düzeyindeki doğruluğu güvence altına almaz.

Katkılar, kanıt gücüne göre sıralı:

1. **Değerlendirme düzeyi bulgusu.** CPSC2021'de eğitilen modeller 4.546 saatlik dış veride süre düzeyinde F1 0,89-0,98 veriyor; atak düzeyinde hiçbiri 0,44'ü aşamıyor. Neden: uzun atakların parçalanması (SHDB-AF'te 739 referans atağa karşı 2.638-3.530 tahmin). Etki büyük, üç veri tabanında da görülüyor ve duyarlılık analizlerinde yön değiştirmiyor.
2. **Bağlam uzunluğu.** Tam bağlamlı durum-uzay modeli 30 saniyelik sürümünü P2'de 0,249 geçiyor (Holm p < 0,001); kazanç 30 dakikada doyuyor. Bu, önceden tanımlanmış ve desteklenen tek "olumlu" hipotez testidir.
3. **Yalın RR modeli en güçlü rakip.** Durum-uzay modeli on temel modelin dokuzundan iyi, RR-LSTM'den iyi değil. Sıralama veri tabanına göre tersine dönüyor (AFDB'de RR-LSTM, LTAFDB ve SHDB-AF'te durum-uzay modeli önde).
4. **Enerji karşılaştırması için yöntem uyarısı.** Spiking ağın büyük LSTM'e göre yaklaşık 540 kat düşük (8,9 nJ'e karşı 4.826 nJ) tahmini enerjisi model boyutundan kaynaklanıyor; 8-32 birimli LSTM'ler aynı enerji ve doğruluk aralığında.

### 2.2 Neden bu çerçeve

- **Veriyle tutarlı tek çerçeve bu.** H1 kısmen, H2 on karşılaştırmanın dokuzunda desteklendi; H3 desteklenmedi. "Önerilen Mamba + spiking mimari mevcut yöntemleri geçiyor" biçimindeki bir sunum, makalenin kendi Tablo 2'siyle çelişir ve hakem tarafından ilk okumada çürütülür.
- **Olumsuz sonuçlar burada zayıflık değil, güvenilirlik kanıtı.** Plan dondurma kaydı, tarihli ekler ve bütün olumsuz sonuçların raporlanması, alandaki çalışmaların çoğunda bulunmayan bir güçtür.
- **Yenilik iddiası savunulabilir.** Faz 1 taramasında, CPSC2021'de eğitilip uzun süreli dış veri tabanlarında atak düzeyinde değerlendirilen bir çalışma bulunamadı; SHDB-AF için atak düzeyinde dış doğrulama sonucu da bulunamadı. Makalede bu "we found no study" ve "we are not aware" diye, taramanın sınırını aşmayan bir dille yazıldı.

### 2.3 Değerlendirilip bırakılan çerçeveler

| Çerçeve | Neden bırakıldı |
|---|---|
| "Yeni Mamba mimarisi" makalesi | RR-LSTM'i geçemiyor (P2 farkı -0,050; GA sıfırı içeriyor); iç testte ilk dört model ayrılamıyor |
| "Enerji verimli spiking AF dedektörü" makalesi | Aşağı olmama (non-inferiority) gösterilemedi (alt sınır -0,182; pay -0,05); enerji üstünlüğü boyutu eşlenmiş LSTM'lerde kayboluyor |
| Yalnızca bağlam uzunluğu çalışması | Bulgu güçlü ama tek başına dar; karşılaştırma ve spiking sonuçları dışarıda kalır. Makalenin ikinci ayağı olarak tutuldu |

### 2.4 Bu çerçevede beklenen hakem itirazları ve taslaktaki karşılıkları

| Olası itiraz | Taslaktaki karşılık |
|---|---|
| "Parçalanma 3 saniyelik son işlem sabitlerinin sonucu" | Bölüm 3.4: 10 sn sabitleri ve 30 sn'lik klinik tanımla keşifsel analiz; "sonuçlar görüldükten sonra yapıldı" diye işaretli. P2 en fazla 0,59'a çıkıyor; süre düzeyiyle fark kapanmıyor |
| "Temel modeller zayıf kurulmuş" | Bölüm 4.2: süre düzeyi sonuçlar literatürdeki aralıkta. Bölüm 2.6: her aileye aynı 12 yapılandırmalık bütçe |
| "Önerilen modele daha çok ayar yapılmış" | Bölüm 2.11 ve 4.4: durum-uzay ailesinin iki arama aldığı açıkça yazılı |
| "Ablasyonlar tek tohumlu, birincil modeller üç tohumlu" | Bölüm 4.4: yanlılığın büyüklüğü (P2'de yaklaşık 0,03-0,05) ve hangi karşılaştırmaları etkilediği yazılı |
| "Plan kamuya açık kayıtlı değil" | Bölüm 2.1 ve 4.4: özel depoda dondurulduğu yazılı. Depo açılırsa git geçmişi kanıt olur |
| "Enerji değerleri ölçüm değil" | Bölüm 2.10 ve 4.4: işlem sayımı tahmini; sabitlerin birincil kaynaktan doğrulanmadığı işaretli |

### 2.5 Çerçeveyi güçlendirebilecek, bu fazda yapılmayan işler

Bunlar öneridir; karar sizindir. Hiçbiri taslaktaki sonuçları değiştirmek için gerekli değil.

- Ertelenen dört analiz (ikinci kanal, kalite duyarlılığı, MAC sayımı, gecikme). Hakem "yalnızca birinci kanal" sınırlılığını sorabilir; ikinci kanal analizi en ucuz olanıdır (yeniden eğitim gerekmez).
- Bağlam ablasyonlarının (30 sn, 5 dk) ve küçük LSTM'lerin üç tohumla yinelenmesi. Bölüm 4.4'teki tohum yanlılığı sınırlılığını ortadan kaldırır. Yeni eğitim gerektirir ve plana "plan dışı" eki olarak yazılmalıdır.
- Enerji sabitlerinin birincil kaynaktan (Horowitz 2014, Şekil 1.1.9) okunması. Tam metne üniversite erişimiyle bakılabilir.

## 3. Üretilen dosyalar

| Dosya | İçerik |
|---|---|
| `manuscript/manuscript.md` | İngilizce taslak v0.3 (IMRaD; yaklaşık 6.100 sözcük, beyanlar, kaynakça ve şekil altyazıları dahil); 3 tablo, 5 şekil altyazısı, 22 kaynak |
| `manuscript/highlights.md`, `manuscript/cover_letter.md` | Öne çıkanlar (5 madde) ve kapak mektubu taslağı |
| `requirements.txt`, `requirements-min.txt` | Ortamın tam paket listesi (iş istasyonunda üretildi) ve yalnızca kodun kullandığı paketler |
| `manuscript/ozet_tr.md` | Türkçe başlık, özet ve anahtar sözcükler |
| `manuscript/references.bib` | Kaynakça (BibTeX); doğrulanamayan alanlar `note` içinde "TO VERIFY" diye işaretli |
| `manuscript/tripod_ai.md` | TRIPOD+AI 52 alt maddesinin makaleye eşlemesi |
| `manuscript/hedef_dergiler.md` | Hedef dergi önerileri ve güncel çeyreklik bilgisi |
| `src/faz6_sekiller.py` | Beş şekli `results/faz5/ozet.json` dosyasından çizer (`figures/faz6/`, PNG 300 dpi ve PDF) |
| `src/faz6_dogrula.py` | Makaledeki sayıları sonuç dosyasıyla karşılaştırır |
| `reproduce.bat` | Tek komutla yeniden üretim (tam ya da yalnızca analiz) |
| `MODEL_CARD.md` | Model kartı (durum-uzay modeli, spiking ağ, en güçlü temel model) |

## 4. Şekiller

| Şekil | Dosya | Veri | Durum |
|---|---|---|---|
| 1. Çalışma tasarımı ve model şemaları | `sekil_1_tasarim` | - | Çizildi ve gözle kontrol edildi |
| 2. Bağlam uzunluğu ve doğruluk | `sekil_2_baglam` | `ozet.json` | Çizildi ve gözle kontrol edildi |
| 3. Atak tespiti örneği (parçalanma) | `sekil_3_ornek` | `data/processed`, `data/preds` | İş istasyonunda gerçek veriyle üretildi ve incelendi; ardından iki panelli sürüme geçirildi (bölüm 13.1). **Yeni sürüm yeniden üretilmeli** |
| 4. Dış doğrulama (atak ve süre düzeyi F1) | `sekil_4_dis_dogrulama` | `ozet.json` | Çizildi ve gözle kontrol edildi |
| 5. Tahmini enerji ve doğruluk | `sekil_5_enerji` | `ozet.json` | Çizildi ve gözle kontrol edildi |

Şekil 1, 2, 4 ve 5 bulut ortamında gerçek `ozet.json` ile çizildi. Dört renkli palet renk körlüğü ayrımı için doğrulayıcıdan geçirildi; kimlik yalnızca renge bırakılmadı (işaretçi biçimleri ve etiketler var). PROMPT'taki "Pareto eğrisi" Şekil 5'tir; yalnızca enerji tahmini olan modelleri (spiking ağlar ve RR-LSTM'ler) içerir, çünkü diğer modeller için MAC sayımı yapılmadı.

## 5. Sayı doğrulaması

- `src/faz6_dogrula.py` Tablo 2'nin tamamını, Tablo 3'ün tamamını ve metindeki 38 değeri `results/faz5/ozet.json` ile karşılaştırır. Bulut ortamında gerçek sonuç dosyasıyla çalıştırıldı: **119 değer kontrol edildi, uyuşmayan yok.**
- Bu kontrol sırasında taslakta düzeltilenler: Yamalı Transformer P1 1,594 -> 1,593; Hu ve ark. modeli P1 1,291 -> 1,290 (yuvarlama); AFDB'de dalga biçimi modellerinin özgüllüğü "0,91-0,94" -> "0,91-0,92"; özetteki süre düzeyi F1 alt sınırı 0,88 -> 0,89 (en iyi beş model); AF yükü hatası ve LTAFDB uzun atak duyarlılığı aralıkları.
- Betiğin kapsamadığı ve elle kontrol edilen değerler: Tablo 1 (Faz 0 raporu ve `ozet.json`), geliştirme kümesi skorları ve parametre sayıları (Faz 3, 4A, 4B raporları), bölüm 3.4 ve 3.9'daki keşifsel ve duyarlılık değerleri (Faz 5 raporu), veri notları (Faz 0 ve Faz 1 raporları).
- Tablo 1'e "değerlendirilen saat" sütunu eklendi: dış veri tabanlarında kayıtlı 4.546 saatin 4.436 saati puanlandı (kalan süre yok sayma kurallarına giriyor).

## 6. Kaynakça durumu

22 kaynak. 2 Aralık 2026'da her DOI'nin OpenAlex dizin kaydı tek tek okundu.

- **Doğrulandı (başlık, yıl, dergi, cilt, sayfa, yazar soyadları):** 1, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20.
- **Kısmen doğrulandı, işaretli:**
  - Kaynak 2 (CPSC2021 verisi): PhysioNet sayfasındaki DOI `10.13026/ksya-qw89`; `KAYNAKLAR/af_setleri_atif.bib` dosyasındaki `10.13026/h37m-r024`. Hangisinin geçerli olduğu doğrulanamadı; ikisi de PhysioNet önekli.
  - Kaynak 3 (SHDB-AF makalesi): 11 yazarlı; tam yazar listesi makale sayfasından alınmalı.
  - Kaynak 14 (Horowitz): makale doğrulandı; **enerji sabitleri (4,6 pJ, 0,9 pJ, 3,7 pJ) birincil şekilden okunamadı**, ikincil kaynaklardan alındı.
  - Kaynak 18 (Li ve ark.): son yazarın adı dizin kaydında iki farklı biçimde.
  - Kaynak 21 (U-Net): dizi cilt numarası kayıtta yok. Kaynak 22 (Transformer): arXiv kaydı verildi; konferans sürümü ayrıntıları doğrulanmadı.
  - Kaynak 5 ve 6 (AFDB, NSRDB): veri kaydı `KAYNAKLAR/af_setleri_atif.bib` dosyasından; AFDB'nin özgün bildirisi eklenmedi (doğrulanmadı).
- Yazar adlarının açık biçimi yalnızca doğrulananlarda yazıldı; diğerlerinde baş harf kullanıldı.

## 7. Hedef dergi (özet)

Ayrıntı: `manuscript/hedef_dergiler.md`. Scimago verisine göre (ikincil kaynaklardan, 2 Aralık 2026): Computers in Biology and Medicine SJR 1,375, Q1; Biomedical Signal Processing and Control SJR 1,336, Q1; IEEE JBHI SJR 1,624, Q1; Computer Methods and Programs in Biomedicine SJR 1,233, Q1; IEEE TBME SJR 1,083, Q1; Physiological Measurement SJR 0,626, Q2. **JCR çeyreklikleri doğrulanamadı.** Önerilen ilk hedef: Computers in Biology and Medicine ya da Biomedical Signal Processing and Control.

## 8. TRIPOD+AI (özet)

İkinci turdan sonra: 52 alt maddeden 29'u raporlandı, 13'ü kısmen raporlandı, 5'i raporlanmadı, 5'i uygulanamaz. Raporlanmayanlar: 3c, 5b, 6a, 14, 27b. (İlk turda 25 / 13 / 9 / 5 idi; etik, fon, çıkar çatışması ve hasta katılımı beyanları eklendi.) Madde listesi yayımlanmış kontrol formundan okundu; gönderimde resmî form sayfa numaralarıyla doldurulmalıdır.

## 9. Tekrarlanabilirlik paketi

| Bileşen | Durum |
|---|---|
| Kod (`src/`), yapılandırmalar (`configs/`), bölme dosyası | Depoda |
| Tohumlar | `configs/*.json` (`final_seeds`: 1, 2, 3) ve `experiments/log.csv` |
| Dondurulmuş plan ve ekleri | `docs/analiz_plani.md`, `docs/analiz_plani_dondurma.json`, git geçmişi |
| Model ağırlıkları | `checkpoints/faz3`, `faz4v2`, `faz4b`, `faz5` (depoya eklenip eklenmeyeceği boyut nedeniyle karara bağlı) |
| `requirements.txt` | İş istasyonunda üretildi (`pip freeze`, `mlst` ortamı). Ortam başka projelerle paylaşıldığı için ilgisiz paketler de içeriyor; yalnızca kodun kullandığı paketler `requirements-min.txt` dosyasında |
| Tek komut | `reproduce.bat` (tam) ve `reproduce.bat analiz` (kayıtlı tahminlerden) |
| Model kartı | `MODEL_CARD.md` |

**Sınırlılık:** `reproduce.bat` fazlarda tek tek çalıştırılan komutları zincirler; baştan sona tek seferde henüz çalıştırılmadı. `reproduce.bat analiz` seçeneği bölüm 11'deki komutla sınanabilir (yeniden eğitim yapmaz; bootstrap yeniden hesaplanır).

## 10. Açık konular ve sizden beklenenler

Yalnızca çalışma ekibinin tamamlayabileceği alanlar:

1. Yazarlar, kurumlar, yazışma adresi, yazar katkıları.
2. Etik beyanı (bütün veriler açık ve kimliksizleştirilmiş; kurumun ve derginin istediği ifade).
3. Fon bilgisi ve çıkar çatışması beyanı; hasta ve toplum katılımı beyanı.
4. Kod deposunun açık adresi ve lisans.
5. Teşekkür bölümü; yapay zekâ kullanım beyanı (çoğu dergi istiyor; taslak ve kod Claude ile hazırlandı).

Doğrulanması gerekenler (taslakta **[TO VERIFY]** ile işaretli): enerji sabitleri; CPSC2021 veri DOI'si; kaynak 3, 18, 21, 22'deki ayrıntılar; JCR çeyreklikleri.

Bilimsel açık konular: Şekil 3'ün gerçek veriyle üretilip incelenmesi; bölüm 2.5'teki isteğe bağlı güçlendirmeler; hedef dergi seçildikten sonra sözcük ve biçim sınırlarına göre kısaltma.

## 11. İş istasyonunda çalıştırılacak komut

```bat
cd /d "C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN"
conda activate mlst
python src\faz6_sekiller.py && python src\faz6_dogrula.py && pip freeze > requirements.txt
```

Beklenen çıktı: `figures\faz6\` altında beş şekil (PNG ve PDF) ve "Bütün değerler sonuç dosyasıyla uyuşuyor." satırı. Yeni deney yapılmadığı için `experiments/log.csv` dosyasına satır eklenmedi.

## 12. Onay

Bölüm 13'teki ikinci turla birlikte bu rapor ve `manuscript/` altındaki taslak onayınızı bekliyor.

## 13. İkinci tur (2 Aralık 2026): şekil incelemesi, yazar bilgileri, dergi uyarlaması

### 13.1 Şekil 3'ün incelenmesi

İş istasyonunda üretilen şekilde kural gereği LTAFDB'nin en uzun referans atağını içeren kayıt (kayıt 44, yaklaşık 25 saatlik atak) seçildi. Pencerede referansta 22 atak var; tahmin edilen atak sayıları: 30 saniyelik bağlamlı durum-uzay modeli 80, tam bağlamlı durum-uzay modeli 22, CNN-GRU 22, RR-LSTM 1, spiking ağ 72.

- Şekil parçalanmayı gösteriyor, ancak 25 saatlik ölçekte birkaç saniyelik kesintiler neredeyse görünmüyordu. Şekil iki panelli yapıldı: (a) bütün atak, (b) atağın içinde en çok tahmin sınırı bulunan 20 dakikalık pencere. Pencere bir kuralla seçilir, gözle değil; altyazıda yazılı.
- Yeni sürüm bulut ortamında yalnızca yapay veriyle sınandı. Gerçek veriyle yeniden üretilmesi gerekiyor (bölüm 13.6).
- Bu örnekte tam bağlamlı durum-uzay modeli ve CNN-GRU referansla aynı sayıda atak veriyor; RR-LSTM bütün pencereyi tek atak olarak veriyor. Şekil, "bütün modeller parçalıyor" demiyor; altyazı sayıları olduğu gibi veriyor.

### 13.2 Eklenen yazar bilgileri ve beyanlar

| Alan | Yazılan | Açık kalan |
|---|---|---|
| Yazarlar | Ali Akdağlı, Ali Yıldız (Mersin Üniversitesi, Elektrik-Elektronik Mühendisliği), Hüseyin Yanık (Bilişim Sistemleri ve Teknolojileri) | Yazar sırası; sorumlu yazar ve e-postası; bölüm ve fakültelerin resmî İngilizce adları; Hüseyin Yanık'ın kurumu (taslakta Mersin Üniversitesi varsayıldı, doğrulanmalı) |
| Etik | Yalnızca açık, kimliksizleştirilmiş PhysioNet verisi; etik kurul onayı gerekmedi | Kurumunuz açık veri çalışmaları için yazılı muafiyet istiyorsa eklenmeli |
| Fon | Özel bir fon alınmadı (Elsevier'in standart cümlesi) | - |
| Çıkar çatışması | Yok (Elsevier'in standart cümlesi) | - |
| Veri ve kod | Veriler PhysioNet DOI'leriyle; kod `https://github.com/seyhuni/` | Depo adı, lisans, model ağırlıklarının eklenip eklenmeyeceği |
| Yazar katkıları (CRediT) | Şablon | Her yazarın rolleri |
| Hasta ve toplum katılımı | Yok | Onaylanmalı |

Veri tabanlarının lisans adları bu çalışmada doğrulanmadı; taslakta "her veri tabanının sayfasında belirtilen koşullarla" diye yazıldı.

### 13.3 Yapay zekâ kullanımı: beyan ve yöntem bölümü

Elsevier politikası iki ayrı yer istiyor; ikisi de eklendi:

- **Makale hazırlama beyanı** (kaynakçadan önce, derginin kalıp başlığı ve cümlesiyle): Claude'un literatür taraması ve özeti, metin, tablo ve altyazı taslağı ve dil düzeltmesi için kullanıldığı yazıldı.
- **Bölüm 2.12, araştırma sürecinde kullanım:** analiz planı ve eklerinin, bütün kodun ve faz raporlarının Claude tarafından, yazarların yönlendirmesiyle hazırlandığı; bütün hesaplamaların yazarlarca kendi iş istasyonlarında çalıştırıldığı; planın ve her faz raporunun yazarlarca onaylandığı; şekillerin betikle sonuç dosyalarından çizildiği yazıldı.

**Bu beyanlar ancak siz gereğini yaptıktan sonra doğru olur.** Kalıp cümle "yazarlar içeriği gözden geçirdi, gerektiği gibi düzenledi ve içeriğin tüm sorumluluğunu üstleniyor" der. Politika ayrıca gerçek düşünsel katkı olmadan üretilmiş bölümlerin gönderilmesini yasaklar ve metnin yazarların kendi çözümlemesini yansıtacak biçimde düzenlenmesini ister. Taslak metni ben yazdım. Bu yüzden gönderimden önce üç yazarın metni satır satır okuması, yorum ve vurguyu kendi değerlendirmesine göre düzeltmesi, kaynakları açıp denetlemesi gerekir. Bölüm 2.12'de iki yer sizin doldurmanız için işaretli: önceki oturumlarda kullanılan model sürümleri ve kodu ne ölçüde incelediğiniz.

### 13.4 Dergi koşullarına uyarlama (Computers in Biology and Medicine)

- Özet 328 sözcükten 247 sözcüğe indirildi (sınır 250). Sayılar değişmedi; Türkçe özet buna göre güncellendi.
- Öne çıkanlar eklendi: 5 madde, 63-74 karakter (sınır 85).
- Anahtar sözcükler 8'den 7'ye indirildi (sınır doğrulanamadı; Elsevier dergilerinde yaygın üst sınır 7'dir, bu bilgi bellekten).
- Hakemlik tek taraflı kör olduğu için yazar bilgileri makale dosyasında bırakıldı.
- Kılavuz sayfası doğrudan açılamadı. Okunabilen ve okunamayan koşullar `manuscript/hedef_dergiler.md` bölüm 4'te.

### 13.5 Doğrulama

- `src/faz6_dogrula.py` v0.3 taslağıyla yeniden çalıştırıldı: 119 değer, uyuşmayan yok. Betik özeti kapsamaz; kısaltılmış özetteki sayılar elle karşılaştırıldı (metindeki ve Tablo 2-3'teki değerlerle aynı).
- `requirements.txt` okundu: PyTorch 2.7.1+cu128, NumPy 2.2.6, pandas 3.0.6, SciPy 1.17.1, scikit-learn 1.9.1, XGBoost 3.2.0, wfdb 5.0.0, Matplotlib 3.11.2.

### 13.6 Çalıştırılacak komut

```bat
python src\faz6_sekiller.py && python src\faz6_dogrula.py
```

Şekil 3'ün iki panelli sürümünü üretir (birkaç saniye sürer).

### 13.7 Sizden beklenenler (güncel)

1. Metnin üç yazarca satır satır incelenmesi ve düzeltilmesi (bölüm 13.3).
2. Yazar sırası, sorumlu yazar, kurum adlarının resmî İngilizce biçimi, CRediT rolleri.
3. GitHub depo adı ve lisans; model ağırlıklarının paylaşılıp paylaşılmayacağı.
4. Bölüm 2.12'deki iki işaretli yer.
5. Gönderim dosyası biçimi: Word mü, LaTeX mi.
6. Taslakta **[TO VERIFY]** ile işaretli kaynak ayrıntıları, enerji sabitleri ve CPSC2021 veri DOI'si.

## 14. Üçüncü tur (2 Aralık 2026): makale v1.0 ve gönderim paketi

### 14.1 Kullanıcı girdisi

Kullanıcı Word dosyasını düzenleyip v0.4 olarak kaydetti: sorumlu yazar (Ali Akdağlı), kurumlar, CRediT rolleri, depo adresi (`https://github.com/seyhuni/blackmamba`) eklendi; işaretler ve kaynak notları kaldırıldı. Ardından üç istek geldi: bölüm 2'deki alt başlıkların azaltılması, makalenin en ayrıntılı ve içerik olarak en dolu hâline getirilmesi, paketin hazırlanması.

### 14.2 Yapılanlar

- **Yeniden yapılandırma:** Yöntem 12 alt başlıktan 5'e, Bulgular 9'dan 7'ye indirildi; Tartışma'ya 4.2 eklendi.
- **Genişletme:** makale yaklaşık 6.100 sözcükten yaklaşık 11.500 sözcüğe çıktı (tablolar ve kaynakça dahil); 3 tablo yerine 7 tablo, ek dosyada 5 tablo ve TRIPOD+AI listesi; 22 yerine 27 kaynak. Yeni içeriğin tamamı kayıtlı sonuç dosyalarından, faz raporlarından ve koddan alındı; yeni deney yapılmadı.
- **Tablolar koddan üretiliyor:** `src/faz6_tablolar.py` bütün tabloları `results/faz3`, `faz4v2`, `faz4b`, `faz5` özetlerinden yazar. Metindeki sayılar da derleme sırasında sonuç dosyalarından yerleştirildi.
- **Doğrulama betiği yenilendi:** `src/faz6_dogrula.py` 11 tabloyu yeniden üretip karakter karakter karşılaştırır ve metindeki 137 değeri denetler. Bulut ortamında gerçek sonuçlarla: 148 öğe, uyuşmayan yok.
- **Kod incelemesiyle doğrulanan yöntem ayrıntıları:** RR öznitelikleri (27), temel modellerin çıkarım pencereleri (CNN-GRU 30 sn, Transformer 60 sn, U-Net 30 sn; yarı örtüşmeli), durum-uzay modelinin yapısı ve ileri bakışı, resmî skorun bileşenleri, eğitim ayarları.

### 14.3 Yeni bulgu ve düzeltmeler

Genişletme sırasında sonuç dosyalarından çıkan ve önceki sürümde yer almayan ya da eksik yazılan noktalar:

- 10 saniyelik son işlem sabitleri P1'i dört modelin dördünde de düşürüyor (spiking ağda 1,688'den 1,678'e); önceki sürüm üç model diyordu.
- 8 birimli LSTM'in P1'i spiking ağdan düşük (1,429'a karşı 1,688; fark -0,258, GA -0,581 ile 0,022). Önceki sürüm yalnızca P2'yi veriyordu. Sonuç değişmiyor (boyutu eşlenmiş LSTM'lere karşı üstünlük gösterilemedi), ama ifade yumuşatıldı.
- Klinik atak tanımı altında CNN-GRU'nun P2'si 0,395; spiking ağın (0,502) altında kalıyor.
- LTAFDB'deki 3.990 referans atağın 2.405'i 30 saniyeden kısa; durum-uzay modeli bunların %64'ünü, RR-LSTM %25'ini yakalıyor. Veri tabanına göre sıralama değişiminin bir açıklaması olarak eklendi.
- CNN-GRU 30 saniyelik pencerelerle (çift yönlü) P2'de 0,335 veriyor; 30 saniyelik durum-uzay modeli 0,139. Bağlam etkisinin yalnızca aynı mimari içinde gösterildiği tartışmaya açıkça yazıldı.
- Çift yönlü durum-uzay modeli iç testte en yüksek skoru veriyor (1,938) ama dış veride fark yok.

### 14.4 Doğrulanamayanlar (güncel)

- Enerji sabitleri: üçüncü bir ikincil kaynak aynı değerleri veriyor; özgün makalenin metni okundu ama Şekil 1.1.9'daki sayılar metin olarak çıkarılamadı. Makalede sabitler Horowitz'e atıfla verildi; yazarların şekle bakması gerekir.
- 2024 ESC kılavuzundaki 30 saniye ölçütü: kılavuz metni okunmadı; yalnızca künye doğrulandı.
- Derginin yazar kılavuzu sayfası açılamadı (bölüm 13.4).
- Sun ve ark. ile Zou ve ark. için cilt yılı; Biton ve ark. özgün makalesi okunmadı.

### 14.5 Gönderim paketi

`submission_CBM\` klasörü: kapak mektubu, öne çıkanlar, makale, ek dosya (Word), beş şekil (PDF ve PNG) ve `README_GONDERIM.md`. Depo için `README.md` (İngilizce) eklendi; `MODEL_CARD.md`, `references.bib`, `tripod_ai.md`, `ozet_tr.md` ve `KOMUTLAR.md` güncellendi.

### 14.6 Onay

v1.0 metni ve paket onayınızı bekliyor. Gönderimden önce yapılacaklar `submission_CBM\README_GONDERIM.md` bölüm 2'de.
