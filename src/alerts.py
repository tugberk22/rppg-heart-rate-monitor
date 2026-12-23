"""Kritik nabız seviyelerinde Türkçe erkek sesiyle sesli uyarı.

Nabız, güvenilir bir ölçümle birkaç saniye boyunca belirlenen sınırların
dışında kalırsa Windows'un yerleşik konuşma motoruyla (Türkçe erkek ses
"Microsoft Tolga" yüklüyse Türkçe, değilse İngilizce erkek ses) uyarı verilir.
Konuşma ayrı bir süreçte çalışır, görüntü donmaz.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from src.signal_processor import PulseEstimate

SPEAK_SCRIPT = Path(__file__).with_name("speak.ps1")
SOUNDS_DIR = Path(__file__).resolve().parent.parent / "assets" / "sounds"


def speak(tr_text: str, en_text: str, audio_file: Optional[Path] = None) -> None:
    """Uyarıyı arka planda erkek sesiyle okur (yalnızca Windows).

    audio_file verilirse hazır Türkçe erkek ses kaydı (tr-TR Ahmet) çalınır; kayıt
    yoksa Windows konuşma motoru kullanılır.
    """
    if not sys.platform.startswith("win") or not SPEAK_SCRIPT.exists():
        print(f"[Sesli uyarı] {tr_text}")
        return

    def _run() -> None:
        try:
            subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(SPEAK_SCRIPT), "-TrText", tr_text, "-EnText", en_text,
                    "-AudioFile", str(audio_file) if audio_file is not None else "",
                ],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            print(f"[Sesli uyarı] {tr_text}")

    threading.Thread(target=_run, daemon=True).start()


class HeartRateAlarm:
    """Nabız kritik sınırların dışında kalınca sesli uyarı veren bekçi."""

    def __init__(
        self,
        low_bpm: float = 50.0,
        high_bpm: float = 120.0,
        enabled: bool = True,
        hold_seconds: float = 4.0,
        cooldown_seconds: float = 25.0,
        min_confidence: float = 35.0,
    ) -> None:
        self.low_bpm = low_bpm
        self.high_bpm = high_bpm
        self.enabled = enabled
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self.min_confidence = min_confidence
        self._out_since: Optional[float] = None
        self._last_alert = -1e9
        self.active_message: Optional[str] = None  # ekranda gösterilecek kırmızı uyarı

    def reset(self) -> None:
        self._out_since = None
        self.active_message = None

    def update(self, estimate: PulseEstimate, now: Optional[float] = None) -> Optional[str]:
        """Yeni tahmini değerlendirir; uyarı verildiyse metnini döndürür."""
        now = time.monotonic() if now is None else now
        bpm = estimate.bpm
        reliable = bpm is not None and estimate.confidence >= self.min_confidence and estimate.progress >= 0.95
        critical = reliable and (bpm < self.low_bpm or bpm > self.high_bpm)

        if not critical:
            self._out_since = None
            self.active_message = None
            return None

        if self._out_since is None:
            self._out_since = now
        high = bpm > self.high_bpm
        self.active_message = (
            f"KRİTİK: Nabız yüksek ({bpm:.0f} BPM)" if high else f"KRİTİK: Nabız düşük ({bpm:.0f} BPM)"
        )

        if now - self._out_since < self.hold_seconds or now - self._last_alert < self.cooldown_seconds:
            return None
        self._last_alert = now

        value = int(round(bpm))
        if high:
            tr = (f"Dikkat! Nabzınız çok yüksek, dakikada {value} atım. "
                  "Lütfen oturun, derin ve sakin nefes alın. Devam ederse bir sağlık uzmanına başvurun.")
            en = (f"Warning! Your heart rate is high, {value} beats per minute. "
                  "Please sit down and breathe slowly. If it continues, contact a health professional.")
        else:
            tr = (f"Dikkat! Nabzınız çok düşük, dakikada {value} atım. "
                  "Baş dönmesi veya halsizlik varsa bir sağlık uzmanına başvurun.")
            en = (f"Warning! Your heart rate is low, {value} beats per minute. "
                  "If you feel dizzy or weak, contact a health professional.")
        if self.enabled:
            clip = SOUNDS_DIR / ("nabiz_yuksek.mp3" if high else "nabiz_dusuk.mp3")
            speak(tr, en, clip if clip.exists() else None)
        return tr
