"""rPPG sinyal işleme modülü: zaman serisi, trend temizleme ve FFT bant geçiren filtre.

Alın ve yanak bölgesinden toplanan yeşil kanal ortalamalarını eşit zaman
aralıklarına yeniden örnekler, yavaş ışık değişimlerini (trend) kaldırır,
Hann penceresi + FFT bant geçiren filtre (0.7 - 3.0 Hz / 42 - 180 BPM) ile
canlı nabız dalgasını ve tahmini BPM değerini hesaplar.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple
import numpy as np


@dataclass
class PulseEstimate:
    bpm: Optional[float]             # Yumuşatılmış tahmini BPM (hazır değilse None)
    raw_bpm: Optional[float]         # Anlık FFT tepe frekansından BPM
    confidence: float                # 0..100 arası sinyal kalitesi / SNR yüzdesi
    progress: float                  # 0..1 arası hedef pencere (ör. 15 sn) doluluk oranı
    elapsed_seconds: float           # Toplanan sinyal süresi (saniye)
    sample_rate: float               # Tahmini örnekleme frekansı (Hz)
    waveform: np.ndarray             # Grafikte çizilecek filtrelenmiş nabız dalgası
    freqs_bpm: np.ndarray            # FFT frekans ekseni (BPM cinsinden)
    spectrum: np.ndarray             # Bant içi normalize edilmiş güç spektrumu
    status_message: str              # Kullanıcıya gösterilecek kısa Türkçe durum


def _next_power_of_two(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class RPPGSignalProcessor:
    """Yeşil kanal zaman serisinden nabız (BPM) ve dalga formu çıkaran sınıf."""

    def __init__(
        self,
        window_seconds: float = 15.0,
        min_seconds: float = 5.0,
        low_hz: float = 0.7,    # 42 BPM
        high_hz: float = 3.0,   # 180 BPM
        bpm_smoothing: float = 0.22,
    ) -> None:
        self.window_seconds = window_seconds
        self.min_seconds = min_seconds
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.bpm_smoothing = bpm_smoothing

        self._timestamps: Deque[float] = deque()
        self._values: Deque[float] = deque()
        self._smoothed_bpm: Optional[float] = None

    def add_sample(self, timestamp: float, green_mean: float) -> None:
        """Yeni bir (zaman, yeşil kanal ortalaması) örneği ekler."""
        if self._timestamps and timestamp <= self._timestamps[-1]:
            return
        self._timestamps.append(timestamp)
        self._values.append(green_mean)

        cutoff = timestamp - self.window_seconds
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
            self._values.popleft()

    def reset(self) -> None:
        self._timestamps.clear()
        self._values.clear()
        self._smoothed_bpm = None

    def analyze(self) -> PulseEstimate:
        """Mevcut tampon üzerinde FFT bant geçiren filtre çalıştırıp sonucu döndürür."""
        empty = np.array([], dtype=np.float64)
        n = len(self._values)
        if n < 8:
            return PulseEstimate(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                progress=0.0,
                elapsed_seconds=0.0,
                sample_rate=0.0,
                waveform=empty,
                freqs_bpm=empty,
                spectrum=empty,
                status_message="Yüz bekleniyor... Kameraya sabit bakın",
            )

        t = np.asarray(self._timestamps, dtype=np.float64)
        y = np.asarray(self._values, dtype=np.float64)
        elapsed = float(t[-1] - t[0])
        progress = min(1.0, elapsed / self.window_seconds)

        if elapsed < 1.0:
            return PulseEstimate(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                progress=progress,
                elapsed_seconds=elapsed,
                sample_rate=n / max(elapsed, 1e-3),
                waveform=empty,
                freqs_bpm=empty,
                spectrum=empty,
                status_message="Veri toplanıyor... Sabit durun",
            )

        # Eşit zaman aralıklı yeniden örnekleme (webcam FPS dalgalanmasını giderir)
        fs = float(n - 1) / elapsed
        uniform_t = np.linspace(t[0], t[-1], n)
        uniform_y = np.interp(uniform_t, t, y)

        # Doğrusal trend temizleme (yavaş ışık değişimlerini bastırır)
        poly = np.polyfit(uniform_t - uniform_t[0], uniform_y, 1)
        detrended = uniform_y - np.polyval(poly, uniform_t - uniform_t[0])

        std = float(np.std(detrended))
        if std < 1e-7:
            return PulseEstimate(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                progress=progress,
                elapsed_seconds=elapsed,
                sample_rate=fs,
                waveform=np.zeros(n, dtype=np.float64),
                freqs_bpm=empty,
                spectrum=empty,
                status_message="Sinyal çok zayıf, ışığı artırın",
            )
        normalized = detrended / std

        # Bant geçiren filtre (FFT alanında [low_hz, high_hz] dışını sıfırla)
        sig_fft = np.fft.rfft(normalized)
        sig_freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        band_mask_wave = (sig_freqs >= self.low_hz) & (sig_freqs <= self.high_hz)
        sig_fft[~band_mask_wave] = 0.0
        filtered_wave = np.fft.irfft(sig_fft, n=n)

        # Görsel dalga formunu son ~6 saniyelik bölüme odakla
        display_samples = min(len(filtered_wave), max(40, int(fs * 6.0)))
        waveform = filtered_wave[-display_samples:]
        w_max = float(np.max(np.abs(waveform)))
        if w_max > 1e-8:
            waveform = waveform / w_max

        if elapsed < self.min_seconds:
            remaining = max(0.0, self.min_seconds - elapsed)
            return PulseEstimate(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                progress=progress,
                elapsed_seconds=elapsed,
                sample_rate=fs,
                waveform=waveform,
                freqs_bpm=empty,
                spectrum=empty,
                status_message=f"Kalibrasyon sürüyor... ({remaining:.1f} sn)",
            )

        # Yüksek çözünürlüklü FFT spektrumu (Hann pencere + zero padding)
        window = np.hanning(n)
        windowed = normalized * window
        n_fft = max(1024, 4 * _next_power_of_two(n))
        fft_vals = np.fft.rfft(windowed, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
        power = np.abs(fft_vals) ** 2

        band_mask = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        band_freqs = freqs[band_mask]
        band_power = power[band_mask]

        if band_power.size == 0 or float(np.sum(band_power)) <= 1e-12:
            return PulseEstimate(
                bpm=None,
                raw_bpm=None,
                confidence=0.0,
                progress=progress,
                elapsed_seconds=elapsed,
                sample_rate=fs,
                waveform=waveform,
                freqs_bpm=empty,
                spectrum=empty,
                status_message="Frekans analizi yapılamadı",
            )

        peak_idx = int(np.argmax(band_power))
        peak_freq = float(band_freqs[peak_idx])
        raw_bpm = peak_freq * 60.0

        # Sinyal kalitesi (SNR benzeri: tepe etrafındaki enerji / toplam bant içi enerji)
        peak_window = np.abs(band_freqs - peak_freq) <= 0.14
        peak_energy = float(np.sum(band_power[peak_window]))
        total_energy = float(np.sum(band_power))
        snr_ratio = peak_energy / max(total_energy, 1e-12)
        confidence = float(np.clip(snr_ratio * 100.0, 0.0, 99.9))

        # BPM yumuşatma (ekranda sayı zıplamasını azaltır)
        if self._smoothed_bpm is None:
            self._smoothed_bpm = raw_bpm
        else:
            alpha = self.bpm_smoothing if confidence >= 25.0 else self.bpm_smoothing * 0.4
            self._smoothed_bpm = alpha * raw_bpm + (1.0 - alpha) * self._smoothed_bpm

        norm_spectrum = band_power / float(np.max(band_power) + 1e-12)

        if elapsed < self.window_seconds - 0.15:
            status = f"Ölçüm sürüyor (en iyi sonuç: {self.window_seconds:.0f} sn)"
        elif confidence >= 40.0:
            status = "Sinyal iyi — sakin nefes alın"
        else:
            status = "Başınızı sabit tutun ve ışığı artırın"

        return PulseEstimate(
            bpm=float(self._smoothed_bpm),
            raw_bpm=raw_bpm,
            confidence=confidence,
            progress=progress,
            elapsed_seconds=elapsed,
            sample_rate=fs,
            waveform=waveform,
            freqs_bpm=band_freqs * 60.0,
            spectrum=norm_spectrum,
            status_message=status,
        )
