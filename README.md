# Web Kamerasından Temassız Nabız Ölçer (rPPG)

Bilgisayar kamerasına yaklaşık **15 saniye sakin bakıldığında**, ciltteki gözle görülmeyen renk değişimlerinden **nabzı (BPM)** ölçen, canlı nabız dalgasını ve frekans spektrumunu gösteren bir Python + OpenCV uygulaması.

> **Uyarı:** Eğitim ve demonstrasyon amaçlıdır, tıbbi tanı cihazı değildir.

![Ölçüm ekranı](docs/ekran.png)

## Öne Çıkan Özellikler

| Özellik | Açıklama |
|---|---|
| **POS algoritması** | Cildin R, G, B değerlerinden ışık ve ten renginden bağımsız nabız sinyali (Wang ve ark., 2017) |
| **Çoklu bölge** | Alın, iki yanak, iki kulak ve boğaz (karotis); yalnızca cilt pikselleri kullanılır |
| **Hareket reddi** | Ani baş hareketi veya ışık sıçraması olan anlar hesaba katılmaz |
| **Kararlı BPM** | Welch spektrumu, alt-bin tepe hassasiyeti, harmonik düzeltme, medyan filtre ve nabız takibi |
| **Canlı yönlendirme** | "Yaklaşın", "sola kayın", "ortam karanlık", "başınızı sabit tutun" gibi anlık ipuçları |
| **Isı haritası** | Yanaklarda nabızla birlikte parlayan yeşil noktalı sinyal haritası |
| **Sesli uyarı** | Kritik nabızda Türkçe erkek sesiyle uyarı (varsayılan < 50 veya > 120 BPM) |
| **Başlangıç ekranı** | Kullanıcı adı girişi ve ayarlar (mod, kamera, uyarı sınırları, ses testi) |

## Nasıl Çalışır?

1. **Yüz ve cilt bölgeleri** (`src/face_roi.py`): Haar Cascade ile yüz bulunur (yarı çözünürlükte, 4 karede bir), kutu titremesi yumuşatılır. Her bölgede YCrCb cilt maskesiyle saç, gölge ve parlama dışlanır; cilt piksellerinin R, G, B ortalaması alınır.
2. **Sinyal işleme** (`src/signal_processor.py`): Örnekler eşit zaman aralıklarına yeniden örneklenir. POS ile nabız sinyali çıkarılır, hareketli pencereler atılır, trend temizlenir ve 0,7–3,0 Hz (42–180 BPM) bandı süzülür. Welch spektrumunun tepesi BPM'i verir.
3. **Arayüz** (`src/visualizer.py`, `src/guidance.py`, `src/alerts.py`): Atan kalp, BPM, Düşük / Normal / Yüksek etiketi, ölçüm ve kalite çubukları, oturum Min / Ort / Maks, canlı dalga ve spektrum grafikleri, yönlendirme şeridi ve kritik uyarı.

## Test Sonuçları

Hareket, ışık kayması ve sensör gürültüsü içeren 30 sentetik ölçümde:

| Yöntem | Ortalama hata | 5 BPM'den fazla sapma |
|---|---|---|
| Klasik yeşil kanal + tek FFT | 28,2 BPM | %93 |
| **Bu uygulama** | **2,4 BPM** | **%7** |

Gürültüsüz demoda 55, 72, 95 ve 130 BPM değerlerinin tamamı doğru ölçülür.

## Kurulum

```bash
py -m pip install -r requirements.txt
```

## Kullanım

```bash
py main.py
```

Kullanıcı adınızı yazıp **Ölçümü Başlat**'a basın, ekranın üstündeki ipuçlarına uyarak kameraya sabit bakın. `r` ölçümü sıfırlar, `q` çıkar.

| Komut | Açıklama |
|---|---|
| `py main.py --camera` | Başlangıç ekranı olmadan canlı kamera |
| `py main.py --demo --bpm 72` | Kamerasız demo (sunum için) |
| `py main.py --video dosya.mp4` | Kayıtlı video üzerinden ölçüm |
| `py main.py --no-voice` | Sesli uyarı kapalı |

**En iyi sonuç için:** yüzünüzü önden aydınlatın, kameradan 40–60 cm uzakta durun, saçınızı kulak arkasına alın, konuşmayın ve sakin nefes alın.

## Otomatik Testler

```bash
py -m unittest discover -s tests -v
```

## Proje Yapısı

```text
rppg-heart-rate-monitor/
├── main.py
├── requirements.txt
├── assets/sounds/          Türkçe erkek sesli uyarı kayıtları
├── docs/ekran.png          Ekran görüntüsü
├── src/
│   ├── launcher.py         Başlangıç ekranı ve ayarlar
│   ├── face_roi.py         Yüz tespiti ve cilt bölgeleri
│   ├── signal_processor.py POS, filtreleme ve BPM tahmini
│   ├── visualizer.py       Ölçüm arayüzü
│   ├── guidance.py         Canlı kullanıcı yönlendirme
│   ├── alerts.py           Kritik nabız uyarısı
│   ├── speak.ps1           Ses çalma
│   └── demo_generator.py   Sentetik demo ve test verisi
└── tests/
    └── test_rppg.py
```

## Kaynaklar

- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic Principles of Remote PPG", *IEEE Trans. Biomed. Eng.*, 2017 (POS).
- P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra", 1967.
- P. Rouast, *heartbeat* ve *VitalLens* rPPG demoları (kullanıcı yönlendirme fikri).
