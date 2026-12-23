# Web Kamerasından Temassız Nabız Ölçer (rPPG)

Bilgisayar kamerasına **15 saniye sakin baktığında**, alın ve yanak cildindeki gözle görülmeyen mikro **yeşil ışık yansıma değişimlerini** analiz ederek canlı **nabız dalgasını**, **FFT güç spektrumunu** ve **tahmini BPM (atım/dakika)** değerini ekrana çizen OpenCV + Python projesidir.

> **Uyarı:** Bu uygulama eğitim ve demonstrasyon amaçlı geliştirilmiştir; tıbbi tanı cihazı değildir.

## Nasıl Çalışır? (rPPG Yöntemi)
1. **Yüz ve Cilt Bölgesi (ROI) Seçimi (`src/face_roi.py`):**
   - Haar Cascade ile yüz tespit edilir ve titremeyi azaltmak için EMA yumuşatma uygulanır.
   - Alın ve iki yanak bölgesi alınır; YCrCb cilt maskesiyle saç, gözlük ve gölge pikselleri dışlanır.
   - Kan hacmi değişimine en duyarlı kanal olan **yeşil (G) kanal** ortalaması zaman serisi olarak toplanır.
2. **Sinyal İşleme ve FFT Bant Geçiren Filtre (`src/signal_processor.py`):**
   - Web kamerasındaki FPS dalgalanmasını gidermek için sinyal eşit zaman aralıklarına yeniden örneklenir (`np.interp`).
   - Doğrusal trend temizleme (detrending) ile yavaş ortam ışığı değişimleri bastırılır.
   - Hann penceresi ve zero-padded **FFT** uygulanarak yalnızca insan nabız aralığı (**0.7 – 3.0 Hz / 42 – 180 BPM**) filtrelenir.
   - Baskın tepe frekansı `BPM = f_peak * 60` ile bulunur ve tepe enerjisi üzerinden **sinyal kalitesi (SNR)** hesaplanır.
3. **Canlı HUD Arayüzü (`src/visualizer.py`):**
   - Kamera görüntüsü üzerinde alın/yanak ROI çerçeveleri
   - Büyük BPM göstergesi, 15 sn ölçüm çubuğu, SNR kalitesi
   - Gerçek zamanlı filtrelenmiş **nabız dalgası** ve **FFT frekans spektrumu** grafiği

## Kurulum
> Windows'ta `python` komutu Microsoft Store kısayoluna giderse `py` kullanabilirsiniz.

```bash
pip install -r requirements.txt
```

## Kullanım

### 1. Canlı Web Kamerası Modu
```bash
py main.py
```
- İyi aydınlatılmış bir ortamda kameraya 15 saniye sakin bakın.
- **`r`**: Ölçümü sıfırlar ve baştan başlatır.
- **`q`**: Çıkış.

### 2. Kamerasız Sentetik Demo (Sunum / Hızlı Test)
```bash
py main.py --demo --bpm 72
```
Bilinen bir nabız değeriyle (ör. `72`, `88`, `105` BPM) mikro yeşil titreşim simüle ederek canlı arayüzü test eder.

### 3. Video Dosyası ile Test
```bash
py main.py --video video_dosyasi.mp4
```

## Visual Studio / VS Code ile Açma
- **Visual Studio 2022:** *"Open a local folder"* ile bu klasörü açıp `main.py` dosyasını çalıştırabilirsiniz.
- **VS Code:** Klasörü açıp **F5** ile `.vscode/launch.json` içindeki **Canlı Kamera** veya **Sentetik Demo (72 BPM)** profillerinden birini başlatabilirsiniz.

## Otomatik Test
```bash
py -m unittest discover -s tests -v
```

## Proje Yapısı
```text
rppg-heart-rate-monitor/
├── main.py                # Ana giriş noktası (webcam / demo / video)
├── requirements.txt       # Bağımlılıklar (opencv-python, numpy, Pillow)
├── src/
│   ├── face_roi.py        # Yüz tespiti ve alın/yanak cilt ROI seçimi
│   ├── signal_processor.py# Zaman serisi, detrending ve FFT bant geçiren filtre
│   ├── visualizer.py      # Canlı nabız dalgası, FFT spektrumu ve BPM HUD arayüzü
│   └── demo_generator.py  # Bilinen BPM ile sentetik test/demo üreteci
└── tests/
    └── test_rppg.py       # Otomatik doğrulama testleri
```

## Başlangıç ekranı (yeni)

`py main.py` artık bir başlangıç ekranı açar: kullanıcı adınızı girip **Ölçümü Başlat** ile ölçüme geçersiniz, adınız ölçüm panelinde görünür. **Ayarlar** bölümünden ölçüm modunu (canlı kamera / demo), kamera numarasını, demo nabzını ve süresini değiştirebilirsiniz; ayarlar `~/.rppg_settings.json` dosyasına kaydedilir. Başlangıç ekranını atlamak için `py main.py --camera` kullanılabilir.

## Kulak ve boğaz bölgeleri (yeni)

Alın ve yanaklara ek olarak artık iki kulak ve boğaz (karotis atardamarı) bölgesinden de sinyal toplanır. Bu bölgeler ekranda mavi kutuyla gösterilir. Saç, yaka veya arka plan ile kapanıp yeterince cilt görünmüyorsa (cilt oranı %45'in altındaysa) o bölge o karede hesaba katılmaz, böylece ölçüm bozulmaz. En iyi sonuç için kulakları açıkta bırakın, boynu görünecek şekilde kameraya karşıdan bakın ve ortamı iyi aydınlatın.

## Doğruluk, performans ve arayüz güncellemesi (21.12.2026)

- **POS algoritması:** Nabız artık yalnızca yeşil kanaldan değil, cilt piksellerinin R, G, B ortalamalarından Wang ve ark. (2017) "Plane-Orthogonal-to-Skin" yöntemiyle çıkarılıyor. Bu yöntem ışık titremesini ve küçük baş hareketlerini büyük ölçüde bastırır. Işık dalgalanmalı sentetik testte ortalama hata yeşil kanal yönteminde 25 BPM iken POS ile 0,1 BPM'ye indi.
- **Daha hassas BPM:** Spektrum tepesi parabolik interpolasyonla alt-bin hassasiyetinde bulunuyor, nabzın 2. harmoniği yanlışlıkla seçilirse temel frekansa düzeltiliyor ve son tahminlerin medyanı alınarak ani sıçramalar atılıyor.
- **Performans:** Yüz tespiti her karede değil, yarı çözünürlükte ve 3 karede bir yapılıyor; aradaki karelerde yumuşatılmış yüz kutusu kullanılıyor. Cilt ortalamaları `cv2.mean` ile maskeli olarak hesaplanıyor.
- **Yeni arayüz:** Kart tasarımlı koyu panel, nabızla atan kalp simgesi, Düşük / Normal / Yüksek etiketi, oturum Min / Ort / Maks değerleri ve kullanılan yöntemi gösteren rozet. `r` tuşu istatistikleri de sıfırlar.

## Ölçüm doğruluğu güncellemesi (23.12.2026)

- **Hareket reddi:** POS algoritmasında ani baş hareketi veya ışık sıçraması içeren kısa pencereler tespit edilip hesaba katılmıyor, boşluklar komşu temiz verilerle dolduruluyor. Kalan ani tepeler medyan mutlak sapmaya göre ±3 sigma ile sınırlanıyor.
- **Welch spektrumu:** Tek bir FFT yerine, tüm pencere ile %50 örtüşen 8 saniyelik alt pencerelerin spektrumlarının ortalaması alınıyor. Bu, rastgele gürültü tepelerinin yanlışlıkla nabız sanılmasını azaltıyor.
- **Nabız takibi:** Nabız birkaç saniyede aniden 30-40 BPM sıçramadığı için, önceki güvenilir değere yakın tepeler hafifçe öne çıkarılıyor. Harmonik düzeltmesi de daha seçici hale getirildi.
- **Kamera:** Windows'ta DirectShow ile 640x480 çözünürlük ve 30 FPS isteniyor; düzenli kare hızı frekans ölçümünü iyileştiriyor.

Hareket, ışık kayması ve sensör gürültüsü içeren 30 sentetik ölçümde ortalama hata **28,2 BPM'den 2,4 BPM'ye** indi; 5 BPM'den fazla sapan ölçümlerin oranı %93'ten %7'ye düştü.

## Kullanıcı yönlendirme ve sesli uyarı (23.12.2026)

Philipp Rouast'ın rPPG demosundan (heartbeat / VitalLens) esinlenilerek ölçüm koşullarını canlı izleyen bir yönlendirme sistemi eklendi.

- **Canlı yönlendirme:** Kamera görüntüsünün üstündeki şerit tek ve en önemli ipucunu gösterir: yüz bulunamadı, kameraya yaklaşın / uzaklaşın, sağa / sola kayın, ortam karanlık veya çok parlak, başınızı sabit tutun, saçınızı kulak arkasına alın, sinyal zayıf. Koşullar iyiyse yeşil "Mükemmel koşullar" görünür.
- **Kritik nabız uyarısı:** Güvenilir bir ölçümde nabız 4 saniye boyunca kritik sınırların dışında kalırsa ekranda kırmızı uyarı çıkar ve **erkek sesiyle** sesli uyarı verilir (25 saniyede en fazla bir kez). Varsayılan sınırlar 50 ve 120 BPM'dir; **Ayarlar** ekranından değiştirilebilir, sesli uyarı kapatılabilir (`--no-voice`) ve **Sesi test et** düğmesiyle hoparlör denenebilir.
- **Ses:** Uyarılar `assets/sounds` klasöründeki hazır **Türkçe erkek ses** kayıtlarıyla (Microsoft Ahmet sesi, `edge-tts` ile bir kez üretildi) çalınır; internet veya ek kurulum gerekmez. Kayıtlar bulunamazsa Windows'un konuşma motoru yedek olarak kullanılır.

> Bu uygulama tıbbi cihaz değildir; uyarılar yalnızca bilgilendirme amaçlıdır.
