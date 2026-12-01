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
