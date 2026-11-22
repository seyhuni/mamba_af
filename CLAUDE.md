# Proje kuralları: Uzun süreli EKG'de paroksismal AF tespiti (Mamba + Spiking NN)

- Görev tanımı ve fazlar `PROMPT.md` dosyasında. Her faz sonunda `docs/faz_N_rapor.md` yaz ve kullanıcının onayını bekle.
- Kullanıcıyla Türkçe konuş. Kod ve yorumlar İngilizce olabilir.
- Donanım: **NVIDIA RTX 5060 (Blackwell, ~8 GB VRAM)**. CUDA 12.8 veya üstü PyTorch derlemesi, bf16, parçalı eğitim. `mamba_ssm` kurulamazsa saf PyTorch Mamba uygulaması kullanılır.
- Ham veri `VERI\` alt klasöründe ve **salt okunurdur**; yalnızca `data/raw/` altına kopyalanıp orada açılır.
- Kişi/kayıt düzeyinde veri bölme kullan. Dış doğrulama setleri (SHDB-AF, LTAFDB, AFDB, NSRDB) ayarda kullanılmaz.
- `docs/analiz_plani.md` dondurulduktan sonra yapılan değişiklikler "plan dışı" diye işaretlenir.
- Sayı, sonuç, DOI veya kaynak uydurma. Doğrulanamayan bilgi "doğrulanamadı" diye yazılır. Olumsuz sonuçlar da raporlanır.
- Kapsam dışı: nöro-sembolik, ana katkı olarak Bayesçi sinir ağı, PINN, sinirsel ODE, hiperağ, KAN, DEQ (diğer çalışmaların konusu).
- OpenAlex anahtarı varsa `OPENALEX_API_KEY` ortam değişkenindedir; yazdırılmaz ve kaydedilmez.
- Sanal ortam: `.venv`. Sisteme genel kurulum, WSL, ek veri indirme veya ücretli servis kullanımı için önce sor.
- Her deney `experiments/log.csv` dosyasına işlenir (tarih, yapılandırma, tohum, süre, metrikler).
- Kitap referansı: *Special-Purpose Neural Networks* (A. Akdağlı). İçindekiler: `KAYNAKLAR/`.
