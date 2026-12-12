# Anaconda Prompt komutları

Komutlar sırayla çalıştırılır. Her yeni Anaconda Prompt penceresinde önce şu iki satır yazılır:

```bat
cd /d "C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN"
conda activate mlst
```

Faz 0 `mlst` ortamında çalıştırıldı (Python 3.11.17, PyTorch 2.7.1+cu128); sonraki fazlar da aynı ortamı kullanır. Aşağıdaki Faz 0 adımlarında geçen `mamba` ortam adı yerine `mlst` geçerlidir.

---

## Faz 0: kurulum ve veri hazırlığı

### Adım 1. Klasöre geçin ve ekran kartını kontrol edin

```bat
cd /d "C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN"
nvidia-smi
```

Tabloda ekran kartının adı, bellek miktarı ve sürücü sürümü görünmeli. RTX 50 serisi için sürücü 570 veya daha yeni olmalı. Komut bulunamazsa NVIDIA sürücüsü kurulu değildir.

### Adım 2. Ortamı oluşturun (bir kez)

```bat
conda create -n mamba python=3.12 pip -y
conda activate mamba
python --version
```

Ortamın adı `mamba`; Anaconda'nın `envs` klasöründe oluşur ve yalnızca bu ortama kurulum yapılır. Satır başında `(mamba)` görünmeli ve sürüm `Python 3.12.x` olmalı.

`conda create` kanal koşullarını kabul etmenizi isterse ekranda yazan `conda tos accept ...` komutlarını çalıştırıp `conda create` satırını yeniden deneyin.

### Adım 3. PyTorch'un GPU derlemesini kurun (yaklaşık 3 GB indirir)

```bat
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### Adım 4. Diğer paketleri kurun ve sürümleri sabitleyin

```bat
pip install -r requirements-base.txt
pip freeze > requirements.txt
```

### Adım 5. GPU testini çalıştırın

```bat
python src\faz0_check_gpu.py
```

Son satırda `SONUÇ: GPU KULLANIMA HAZIR` yazmalı. Yazmıyorsa ekrandaki çıktıyı Claude'a gönderin ve sonraki adımlara geçmeyin.

### Adım 6. Veriyi kopyalayın, doğrulayın ve açın

```bat
python src\faz0_prepare_data.py
```

`VERI\` klasörüne dokunmaz; zip'leri `data\raw\` altına kopyalar, SHA-256 ile doğrular ve açar. Yaklaşık 11 GB kopyalanır; açılmış dosyalarla birlikte tahminen 25-35 GB yer tutar (komut başlarken boş alanı yazar). Süre diske bağlıdır (SSD'de tahminen 10-30 dakika). Yarıda kesilirse aynı komutu yeniden çalıştırın; biten veri setlerini atlar.

Sonunda beş satırın hepsinde `ok` ve `Beş veri setinin tamamı doğrulandı ve açıldı.` yazmalı.

Disk yeri darsa kopyalanan zip'leri açma sonrası silen sürüm (asıl zip'ler `VERI\` altında kalır):

```bat
python src\faz0_prepare_data.py --remove-zip-copy
```

### Adım 7. Keşifsel analizi çalıştırın

```bat
python src\faz0_eda.py
```

Bütün kayıtların başlıklarını, ritim etiketlerini ve sinyallerini okur (CPU işi; GPU kullanmaz). Süre tahminen 10-40 dakika. Çıktılar:

- `docs\faz_0_rapor.md`: Faz 0 raporu
- `results\eda\`: kayıt envanteri, ritim aralıkları, özet
- `figures\eda\`: altı şekil

Yalnızca hızlı bir ön bakış için (sinyal okumadan, birkaç dakika): `python src\faz0_eda.py --skip-quality`

### Adım 8. Git deposunu başlatın (analiz planını Faz 2'de tarihli dondurmak için gerekli)

```bat
git --version
```

"git tanınmıyor" derse: `conda install -c conda-forge git -y`

```bat
git init
git config user.name "Adınız Soyadınız"
git config user.email "eposta@adresiniz"
git add .gitignore requirements-base.txt requirements.txt KOMUTLAR.md PROMPT.md CLAUDE.md src docs results figures experiments
git commit -m "Faz 0: kurulum, veri dogrulama, kesifsel analiz"
```

### Adım 9. Claude'a haber verin

Sohbete **"Faz 0 komutları bitti"** yazın. Claude raporu ve sonuç dosyalarını klasörden kendisi okur; çıktı yapıştırmanız gerekmez. Bir adım hata verirse yalnızca o adımın ekran çıktısını gönderin.

Faz 0 tamamlandı (22.11.2026). Faz 1 (literatür) Claude tarafından yapıldı; komut gerektirmedi.

---

## Faz 2: ön işleme, bölme ve analiz planı

Bu fazda GPU kullanılmaz: iş dosya okuma ve filtreleme ağırlıklıdır, CPU'da paralel çalışır ve birkaç dakika sürer.

### Adım 1. Eksik paket varsa kurun

```bat
pip install pyarrow
```

### Adım 2. Ön işleme, bölme doğrulaması ve kontroller (tek satır)

```bat
python src\faz2_preprocess.py && python src\faz2_make_splits.py && python src\faz2_checks.py
```

- `faz2_preprocess.py`: bütün kayıtları 100 Hz'e getirir, 0,5-40 Hz bant geçiren filtre uygular ve `data\processed\` altına yazar (yaklaşık 9 GB). Yarıda kesilirse aynı komut kaldığı yerden devam eder.
- `faz2_make_splits.py`: kişi düzeyi bölmenin (`configs\splits\cpsc2021_splits.json`) birebir yeniden üretildiğini doğrular.
- `faz2_checks.py`: taşınan resmî skor kodunu yarışmanın özgün koduyla karşılaştırır, etiket ve bölme istatistiklerini çıkarır, `docs\faz_2_rapor.md` raporunu yazar.

Son satırda `SONUÇ: TÜM KONTROLLER GEÇTİ` yazmalı.

### Adım 3. Claude'a haber verin

Sohbete **"Faz 2 komutları bitti"** yazın. Claude raporu klasörden okur.

### Adım 4. Analiz planını dondurun (Claude'un değerlendirmesinden ve sizin onayınızdan sonra)

Önce `docs\analiz_plani.md` dosyasını okuyun. Uygunsa (ilk komut raporu son kurallarla yeniden üretir, ikincisi planı dondurur):

```bat
python src\faz2_checks.py && python src\freeze_plan.py
```

Bu komut planın ve bölmenin özet değerlerini `docs\analiz_plani_dondurma.json` dosyasına yazar ve git kuruluysa depoya işler. Git kurulu değilse önce `conda install -c conda-forge git -y` çalıştırın.

---

Faz 2 tamamlandı; analiz planı 23.11.2026 tarihinde donduruldu (git: 8a8352b).

---

## Faz 3: temel modeller (GPU)

Dokuz model ailesi CPSC2021'in geliştirme katlarında eğitilir. İç test seti ve dış veri tabanları bu fazda açılmaz.

### Adım 1. Eksik paket varsa kurun

```bat
pip install xgboost scikit-learn
```

### Adım 2. Duman testi ve ardından tam çalıştırma (tek satır)

```bat
python src\faz3_run.py --smoke && python src\faz3_run.py
```

- İlk komut birkaç dakika sürer: her model ailesini küçük bir alt kümede uçtan uca çalıştırır, hız ölçer ve tam çalıştırma için tahmini süreyi yazar. `DUMAN TESTİ GEÇTİ` yazarsa ikinci komut kendiliğinden başlar.
- İkinci komut saatler sürer (tahmin duman testinin sonunda yazar). Sırasıyla: yapılandırma araması (kat 1 ve 2), 5 katlı çapraz doğrulama, 88 hastayla üç tohumlu son eğitim, rapor.
- **Kesilirse aynı komutu yeniden çalıştırın;** biten koşular atlanır.
- Yalnızca bazı aileleri çalıştırmak için: `python src\faz3_run.py --families crnn transformer`

Çıktılar: `docs\faz_3_rapor.md`, `results\faz3\ozet.json`, `results\faz3\runs\` (koşu başına ölçümler), `checkpoints\faz3\` (son model ağırlıkları; git'e girmez).

### Adım 3. Claude'a haber verin

Sohbete **"Faz 3 komutları bitti"** yazın. Duman testi hata verirse yalnızca o çıktıyı gönderin.

### Adım 4. İkinci arama turu (birinci turun değerlendirmesinden sonra; 23.11.2026'da kararlaştırıldı)

Aile başına 8 yapılandırma daha denenir (toplam 12; analiz planının izin verdiği üst sınır). Birinci turun koşuları yeniden kullanılır; yalnızca yeni yapılandırmalar eğitilir. Bir ailede en iyi yapılandırma değişirse o ailenin çapraz doğrulaması ve üç tohumlu son eğitimi kendiliğinden yenilenir.

```bat
conda activate mlst
cd /d C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN
python src\faz3_run.py --smoke && python src\faz3_run.py
```

- Tahmini süre 4-5 saat (birinci tur 2,5 saat sürmüştü). **Kesilirse aynı komutu yeniden çalıştırın.**
- Konsol çıktısı `results\faz3\konsol.log` dosyasına da yazılır.
- **Süreç çökerse kendiliğinden yeniden başlar** (23.11.2026 16:17'de ekran kartı kitaplığında erişim ihlaliyle durmuştu). Ekranda `!!! ... Süreç beklenmedik biçimde durdu ... yeniden başlatılıyor` satırını görürseniz bir şey yapmanız gerekmez. Aynı yerde art arda üç kez durursa bırakır; o zaman sohbete yazın.
- Birinci turun raporu `docs\faz_3_rapor_tur1.md`, özeti `results\faz3\ozet_tur1.json` olarak saklandı.
- Bitince sohbete **"ikinci tur bitti"** yazın.

---

## Faz 4A: önerilen Mamba modeli ve ablasyonları (GPU)

Birincil model (ham EKG, tek yönlü Mamba) için 12 yapılandırmalık arama, 5 kat çapraz doğrulama, üç tohumlu son eğitim; ardından ablasyonlar (bağlam uzunluğu, girdi temsili, çift yönlü, blok sayısı). İç test seti ve dış veri tabanları açılmaz.

### Adım 1. Plan netleştirmelerini tarihleyin (eğitimden ÖNCE, bir kez)

Analiz planının 14. bölümüne Faz 4 öncesi netleştirmeler yazıldı (birincil girdi ham EKG, karar gecikmesi vb.). Bu komut kaydı tarihler ve git'e işler; hiçbir Mamba sonucu görülmeden çalıştırılmalıdır.

```bat
conda activate mlst
cd /d C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN
python src\freeze_plan.py --amend "Faz 4 oncesi netlestirmeler (bolum 14.1)"
```

`Bölüm 14 kaydı işlendi` yazmalı. `DİKKAT` ile başlayan bir satır çıkarsa durun ve çıktıyı gönderin.

### Adım 2. Duman testi ve ardından tam çalıştırma (tek satır)

```bat
python src\faz4_run.py --smoke && python src\faz4_run.py
```

- Duman testi önce öz sınama yapar (tarama, akışlı çıkarım, nedensellik), sonra bütün akışı küçük bir alt kümede çalıştırır ve **tahmini toplam süreyi** yazar. Tahmin 30 saati geçiyorsa tam çalıştırmayı Ctrl+C ile durdurup sohbete yazın.
- Tam çalıştırma uzun sürer (72 koşu). Kesilirse aynı komutu yeniden çalıştırın: biten koşular atlanır, yarım kalan koşu son ara kaydından devam eder. Süreç çökerse kendiliğinden yeniden başlar.
- GPU belleği yetmezse yığın kendiliğinden parçalara bölünür (etkin yığın değişmez).
- Yalnızca birincil modeli çalıştırmak için: `python src\faz4_run.py --stage main`

Çıktılar: `docs\faz_4a_rapor.md`, `results\faz4\ozet.json`, `results\faz4\konsol.log`, `checkpoints\faz4\` (ağırlıklar; git'e girmez).

### Adım 3. Claude'a haber verin

Sohbete **"Faz 4A bitti"** yazın. Duman testi hata verirse yalnızca o çıktıyı gönderin.

---

## Faz 4A, ikinci çalıştırma (düzeltilmiş eğitim; plan 14.2)

İlk çalıştırmada birincil model yakınsamadı (`docs\faz_4a_rapor.md`, bölüm 8). Bu çalıştırmada eğitim iki aşamalıdır; ızgara ve ablasyonlar aynıdır. İlk çalıştırmanın dosyalarına dokunulmaz; yeni çıktılar `results\faz4v2\` ve `docs\faz_4a_v2_rapor.md` altına yazılır.

### Adım 1. Plan kaydını tarihleyin, duman testini ve ön denemeyi çalıştırın

```bat
conda activate mlst
cd /d C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN
python src\freeze_plan.py --amend "Faz 4A ikinci calistirma (bolum 14.2)"
python src\faz4_run.py --config configs\faz4_v2.json --smoke && python src\faz4_run.py --config configs\faz4_v2.json --pilot
```

Ön deneme tek bir tam koşudur (yapılandırma 0, kat 1). Sonunda `ÖN DENEME` başlıklı bir özet yazar: eğitim kaybının seyri, hız ve tahmini toplam süre. **Bu özeti sohbete yapıştırın; tam çalıştırmayı Claude'un değerlendirmesinden sonra başlatın.**

### Adım 2. Tam çalıştırma (ön deneme değerlendirildikten sonra)

```bat
python src\faz4_run.py --config configs\faz4_v2.json
```

Ön denemenin koşusu yeniden kullanılır. Kesilirse aynı komutu yeniden çalıştırın. Bitince sohbete **"Faz 4A ikinci çalıştırma bitti"** yazın.

---

## Faz 4B: spiking sinir ağı, damıtma ve enerji tahmini (GPU)

Tasarım ve ön kayıt: `docs\analiz_plani.md`, bölüm 14.4. Birincil spiking ağ RR aralıklarıyla çalışır (vuruş başına bir adım); 12 yapılandırmalık arama, 5 kat, 3 son model, ardından 9 ablasyon (zaman adımı, eşik, tek yön, ateşleme cezası, Mamba'dan damıtma, delta kodlu EKG) ve işlem sayısına dayalı enerji tahmini. Çıktılar: `results\faz4b\`, `checkpoints\faz4b\`, `docs\faz_4b_rapor.md`. Önceki fazların dosyalarına dokunulmaz.

### Adım 1. Plan kaydını tarihleyin, duman testini ve tam çalıştırmayı başlatın (tek satır)

```bat
conda activate mlst
cd /d C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN
python src\freeze_plan.py --amend "Faz 4B on kaydi (bolum 14.4)" && python src\faz4b_run.py --smoke && python src\faz4b_run.py
```

- Duman testi birkaç dakika sürer ve sonunda kaba bir toplam süre tahmini yazar; `DUMAN TESTİ GEÇTİ` görülürse tam çalıştırma kendiliğinden başlar.
- Tam çalıştırmanın ilk koşusu bir kapıdır: ağ öğrenmezse (`KAPI:` ile başlayan satır) çalıştırma kendiliğinden durur. O durumda çıktıyı sohbete yapıştırın.
- Kesilirse yalnızca `python src\faz4b_run.py` komutunu yeniden çalıştırın; biten koşular atlanır.
- Ekran kartı belleği bekçisi ve `izleme.csv` günlüğü Faz 4A'daki gibi etkindir. Uzaktan durdurmak için proje klasörüne `DUR.txt` adlı bir dosya koymak yeterlidir.

### Adım 2. Claude'a haber verin

Bitince sohbete **"Faz 4B bitti"** yazın.

---

## Faz 5: iç test, dış doğrulama, istatistik (GPU)

Ön kayıt: `docs\analiz_plani.md`, bölüm 14.5. Bu fazda hiçbir ayar yapılmaz; iç test seti ve dış veri tabanları ilk kez açılır. Çıkarım betiği etiket okumaz; puanlama ayrı betiktir.

### Adım 1. Plan kaydını tarihleyin, duman testlerini ve tam çalıştırmayı başlatın (tek satır)

```bat
conda activate mlst
cd /d C:\Users\Workstation\Desktop\Makale\03_AF_Mamba_SNN
python src\freeze_plan.py --amend "Faz 5 on kaydi (bolum 14.5)" && python src\faz5_run.py --smoke && python src\faz5_analiz.py --smoke && python src\faz5_run.py && python src\faz5_analiz.py
```

- Duman testi her veri tabanından üç kısa kayıtla bütün modelleri dener ve tam çıkarım için kaba bir süre tahmini yazar.
- Tam çalıştırma önce üç küçük RR-LSTM'i eğitir (plan 14.5, madde 6), sonra bütün modellerin tahminlerini üretir (`data\preds\faz5\`), en sonda puanlama ve raporu yazar (`docs\faz_5_rapor.md`, `results\faz5\ozet.json`).
- Kesilirse `python src\faz5_run.py && python src\faz5_analiz.py` komutunu yeniden çalıştırın; biten gruplar atlanır.
- Ekran kartı belleği bekçisi, `izleme.csv` ve `DUR.txt` ile durdurma etkindir.

### Adım 2. Claude'a haber verin

Bitince sohbete **"Faz 5 bitti"** yazın.

---

## Faz 6: makale taslağı, şekiller ve tekrarlanabilirlik paketi

Yeni eğitim yoktur; GPU gerekmez. Taslak `manuscript/` klasöründe, rapor `docs/faz_6_rapor.md` dosyasındadır.

### Adım 1. Şekilleri üretin, makale sayılarını kontrol edin, paket sürümlerini sabitleyin (tek satır)

```bat
python src\faz6_sekiller.py && python src\faz6_dogrula.py && pip freeze > requirements.txt
```

- Şekiller `figures\faz6\` altına PNG (300 dpi) ve PDF olarak yazılır. Şekil 3, `data\processed` ve `data\preds` klasörlerini kullanır; bulunamazsa atlanır ve ekrana yazılır.
- `faz6_dogrula.py` makaledeki ve ek dosyadaki 11 tabloyu sonuç dosyalarından (`results\faz3`, `faz4v2`, `faz4b`, `faz5`) yeniden üretip karşılaştırır ve metindeki değerleri denetler. Son satırda `Bütün değerler sonuç dosyalarıyla uyuşuyor.` yazmalı. Tabloların kendisi `python src\faz6_tablolar.py` ile yazdırılır.
- `requirements.txt` ortamdaki paket sürümlerinin tam listesidir.

### Adım 2. Claude'a haber verin

"Faz 6 şekilleri üretildi" yazmanız yeterli. Şekil 3'ü birlikte değerlendireceğiz.

### Gönderim paketi

Dergiye yüklenecek dosyalar `submission_CBM\` klasöründedir; yükleme sırası ve göndermeden önce bakılacaklar `submission_CBM\README_GONDERIM.md` dosyasında yazılıdır.

### İsteğe bağlı: sonuçları yeniden üretme

```bat
reproduce.bat analiz
```

Kayıtlı tahminlerden istatistikleri, Faz 5 raporunu, şekilleri ve makale kontrolünü yeniden üretir (eğitim yapmaz). `reproduce.bat` (seçeneksiz) bütün hattı ham arşivlerden başlatır; günler sürer ve tamamlanan koşuları atlar.

### Depoyu GitHub'a gönderme (12 Aralık 2026)

Depo: `https://github.com/seyhuni/mamba_af`. Gönderim paketleri, `manuscript\`, `KAYNAKLAR\`, kişisel klasörler ve `results\tani\` (iş istasyonu tanı çıktıları) `.gitignore` ile dışarıda tutulur.

```bat
git rm -r -q --cached --ignore-unmatch results/tani
git add .gitignore README.md MODEL_CARD.md KOMUTLAR.md reproduce.bat requirements.txt requirements-min.txt requirements-base.txt src configs docs experiments figures results
git status --short
git commit -m "Faz 3-6: modeller, degerlendirme, sekiller, tekrarlanabilirlik paketi" -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01LjMek7heL85dyazGVtQwWx"
git branch -M main
git remote add origin https://github.com/seyhuni/mamba_af.git
git push -u origin main
```

`git status --short` çıktısında `??` ile başlayan satır kalmamalıdır. `git push` sırasında Git kendi oturum açma penceresini açar.

## Uzun işler için

- Windows uyku modunu kapatın: Ayarlar > Sistem > Güç > Uyku: Hiçbir zaman.
- Anaconda Prompt penceresini kapatmayın; pencere kapanırsa çalışan iş durur.
- GPU kullanımını ikinci bir pencerede `nvidia-smi -l 5` ile izleyebilirsiniz.
