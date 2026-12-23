from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, Tuple
import numpy as np


@dataclass
class PulseEstimate:
    bpm: Optional[float]
    raw_bpm: Optional[float]
    confidence: float
    progress: float
    elapsed_seconds: float
    sample_rate: float
    waveform: np.ndarray
    freqs_bpm: np.ndarray
    spectrum: np.ndarray
    status_message: str
    method: str = "GREEN"


def _next_power_of_two(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def pos_projection(rgb: np.ndarray, fs: float, window_seconds: float = 1.6) -> np.ndarray:
    n = rgb.shape[0]
    win = max(8, int(round(window_seconds * fs)))
    if n < win:
        win = n
    windows = np.lib.stride_tricks.sliding_window_view(rgb, win, axis=0)
    means = windows.mean(axis=2, keepdims=True)
    cn = windows / np.maximum(means, 1e-6)
    s1 = cn[:, 1, :] - cn[:, 2, :]
    s2 = -2.0 * cn[:, 0, :] + cn[:, 1, :] + cn[:, 2, :]
    alpha = s1.std(axis=1, keepdims=True) / np.maximum(s2.std(axis=1, keepdims=True), 1e-9)
    h = s1 + alpha * s2
    h = h - h.mean(axis=1, keepdims=True)

    stds = h.std(axis=1)
    typical = float(np.median(stds)) + 1e-12
    keep = stds <= 2.0 * typical

    out = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    for k in np.nonzero(keep)[0]:
        out[k : k + win] += h[k]
        counts[k : k + win] += 1.0
    valid = counts > 0
    if valid.sum() >= 2 and not valid.all():
        idx = np.arange(n)
        out[~valid] = np.interp(idx[~valid], idx[valid], out[valid])
    return out


class RPPGSignalProcessor:
    def __init__(
        self,
        window_seconds: float = 15.0,
        min_seconds: float = 5.0,
        low_hz: float = 0.7,
        high_hz: float = 3.0,
        bpm_smoothing: float = 0.22,
        max_rate: float = 2.0,
        catchup_rate: float = 8.0,
        catchup_after: float = 2.5,
        warmup_rate: float = 5.0,
        hold_confidence: float = 25.0,
        median_size: int = 31,
    ) -> None:
        self.window_seconds = window_seconds
        self.min_seconds = min_seconds
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.bpm_smoothing = bpm_smoothing
        self.max_rate = max_rate
        self.catchup_rate = catchup_rate
        self.catchup_after = catchup_after
        self.warmup_rate = warmup_rate
        self.hold_confidence = hold_confidence

        self._timestamps: Deque[float] = deque()
        self._values: Deque[float] = deque()
        self._rgb: Deque[Optional[Tuple[float, float, float]]] = deque()
        self._smoothed_bpm: Optional[float] = None
        self._recent_bpms: Deque[float] = deque(maxlen=median_size)
        self._display_bpm: Optional[float] = None
        self._display_time: Optional[float] = None
        self._far_since: Optional[float] = None

    def add_sample(
        self,
        timestamp: float,
        green_mean: float,
        rgb: Optional[Sequence[float]] = None,
    ) -> None:
        if self._timestamps and timestamp <= self._timestamps[-1]:
            return
        self._timestamps.append(timestamp)
        self._values.append(green_mean)
        self._rgb.append(tuple(float(v) for v in rgb) if rgb is not None else None)

        cutoff = timestamp - self.window_seconds
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
            self._values.popleft()
            self._rgb.popleft()

    def reset(self) -> None:
        self._timestamps.clear()
        self._values.clear()
        self._rgb.clear()
        self._smoothed_bpm = None
        self._recent_bpms.clear()
        self._display_bpm = None
        self._display_time = None
        self._far_since = None

    def _update_display(self, now: float, confidence: float, progress: float) -> None:
        target = float(self._smoothed_bpm)
        if self._display_bpm is None or self._display_time is None:
            self._display_bpm, self._display_time = target, now
            return
        dt = max(0.0, now - self._display_time)
        self._display_time = now
        if progress < 0.95:
            step = self.warmup_rate * dt
            self._display_bpm += float(np.clip(target - self._display_bpm, -step, step))
            return
        if confidence < self.hold_confidence:
            return
        gap = target - self._display_bpm
        if abs(gap) > 10.0:
            if self._far_since is None:
                self._far_since = now
        else:
            self._far_since = None
        fast = self._far_since is not None and now - self._far_since >= self.catchup_after
        step = (self.catchup_rate if fast else self.max_rate) * dt
        self._display_bpm += float(np.clip(gap, -step, step))

    def analyze(self) -> PulseEstimate:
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

        fs = float(n - 1) / elapsed
        uniform_t = np.linspace(t[0], t[-1], n)
        method = "GREEN"
        if all(v is not None for v in self._rgb):
            rgb = np.asarray(self._rgb, dtype=np.float64)
            rgb_u = np.stack([np.interp(uniform_t, t, rgb[:, c]) for c in range(3)], axis=1)
            uniform_y = pos_projection(rgb_u, fs)
            method = "POS"
        else:
            uniform_y = np.interp(uniform_t, t, y)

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
        mad = float(np.median(np.abs(normalized - np.median(normalized)))) * 1.4826
        if mad > 1e-9:
            normalized = np.clip(normalized, -3.0 * mad, 3.0 * mad)
            normalized = (normalized - normalized.mean()) / (normalized.std() + 1e-12)

        sig_fft = np.fft.rfft(normalized)
        sig_freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        band_mask_wave = (sig_freqs >= self.low_hz) & (sig_freqs <= self.high_hz)
        sig_fft[~band_mask_wave] = 0.0
        filtered_wave = np.fft.irfft(sig_fft, n=n)

        tail = min(int(fs * 1.0), max(0, len(filtered_wave) - 40))
        usable = filtered_wave[: len(filtered_wave) - tail] if tail > 0 else filtered_wave
        display_samples = min(len(usable), max(40, int(fs * 6.0)))
        waveform = usable[-display_samples:]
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

        n_fft = max(1024, 4 * _next_power_of_two(n))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

        def _periodogram(seg: np.ndarray) -> np.ndarray:
            seg = seg - seg.mean()
            pw = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=n_fft)) ** 2
            return pw / (pw.sum() + 1e-12)

        spectra = [_periodogram(normalized)]
        seg_len = int(8.0 * fs)
        if n >= int(1.5 * seg_len):
            step = max(1, seg_len // 2)
            for start in range(0, n - seg_len + 1, step):
                spectra.append(_periodogram(normalized[start : start + seg_len]))
        power = np.mean(spectra, axis=0)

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

        search_power = band_power
        if self._smoothed_bpm is not None and len(self._recent_bpms) >= 3:
            prior_hz = self._smoothed_bpm / 60.0
            prior = 0.35 + 0.65 * np.exp(-0.5 * ((band_freqs - prior_hz) / (18.0 / 60.0)) ** 2)
            search_power = band_power * prior
        interior = np.arange(1, search_power.size - 1)
        is_peak = (search_power[interior] >= search_power[interior - 1]) & (
            search_power[interior] >= search_power[interior + 1]
        )
        candidates = interior[is_peak]
        if candidates.size:
            peak_idx = int(candidates[np.argmax(search_power[candidates])])
        else:
            peak_idx = int(np.argmax(search_power))
        peak_freq = float(band_freqs[peak_idx])

        half_freq = peak_freq / 2.0
        if half_freq >= self.low_hz:
            half_idx = int(np.argmin(np.abs(band_freqs - half_freq)))
            is_local_peak = 0 < half_idx < band_power.size - 1 and (
                band_power[half_idx] >= band_power[half_idx - 1]
                and band_power[half_idx] >= band_power[half_idx + 1]
            )
            if is_local_peak and band_power[half_idx] >= 0.85 * band_power[peak_idx]:
                peak_idx = half_idx
                peak_freq = float(band_freqs[peak_idx])

        if 0 < peak_idx < band_power.size - 1:
            a, b, c = np.log(band_power[peak_idx - 1 : peak_idx + 2] + 1e-12)
            denom = a - 2.0 * b + c
            if abs(denom) > 1e-12:
                offset = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
                step = float(band_freqs[1] - band_freqs[0])
                peak_freq = float(band_freqs[peak_idx]) + offset * step
        raw_bpm = peak_freq * 60.0

        peak_window = np.abs(band_freqs - peak_freq) <= 0.14
        peak_energy = float(np.sum(band_power[peak_window]))
        total_energy = float(np.sum(band_power))
        snr_ratio = peak_energy / max(total_energy, 1e-12)
        confidence = float(np.clip(snr_ratio * 100.0, 0.0, 99.9))

        if confidence >= 20.0 or not self._recent_bpms:
            self._recent_bpms.append(raw_bpm)
        robust_bpm = float(np.median(self._recent_bpms))
        if self._smoothed_bpm is None:
            self._smoothed_bpm = robust_bpm
        else:
            alpha = self.bpm_smoothing if confidence >= 25.0 else self.bpm_smoothing * 0.4
            self._smoothed_bpm = alpha * robust_bpm + (1.0 - alpha) * self._smoothed_bpm
        self._update_display(float(t[-1]), confidence, progress)

        norm_spectrum = band_power / float(np.max(band_power) + 1e-12)

        if elapsed < self.window_seconds - 0.15:
            status = f"Ölçüm sürüyor (en iyi sonuç: {self.window_seconds:.0f} sn)"
        elif confidence >= 40.0:
            status = "Sinyal iyi — sakin nefes alın"
        else:
            status = "Başınızı sabit tutun ve ışığı artırın"

        return PulseEstimate(
            bpm=float(self._display_bpm),
            raw_bpm=raw_bpm,
            confidence=confidence,
            progress=progress,
            elapsed_seconds=elapsed,
            sample_rate=fs,
            waveform=waveform,
            freqs_bpm=band_freqs * 60.0,
            spectrum=norm_spectrum,
            status_message=status,
            method=method,
        )
