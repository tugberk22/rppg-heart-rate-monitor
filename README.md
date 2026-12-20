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
