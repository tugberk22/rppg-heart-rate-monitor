"""Kullanıcıyı en iyi ölçüm koşullarına yönlendiren canlı ipuçları.

Yüz konumu, mesafe, ışık ve hareket kontrol edilir; ekranda tek ve en önemli
ipucu gösterilir. rPPG doğruluğu en çok bu koşullara bağlıdır.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.face_roi import FaceROIs
from src.signal_processor import PulseEstimate

OK, WARN, BAD = "ok", "warn", "bad"


@dataclass
class Guidance:
    text: str
    level: str  # ok | warn | bad


class MeasurementCoach:
    """Kare kare ölçüm koşullarını değerlendirip kullanıcıya ipucu üretir."""

    def __init__(self) -> None:
        self._last_center: Optional[Tuple[float, float]] = None
        self._motion = 0.0  # yumuşatılmış hareket miktarı (yüz genişliğine oranla)

    def reset(self) -> None:
        self._last_center = None
        self._motion = 0.0

    def evaluate(
        self,
        frame_shape: Tuple[int, ...],
        rois: Optional[FaceROIs],
        estimate: PulseEstimate,
    ) -> Guidance:
        img_h, img_w = frame_shape[:2]
        if rois is None:
            self._last_center = None
            return Guidance("Yüzünüzü kameraya çevirin ve çerçevenin ortasına gelin", BAD)

        fx, fy, fw, fh = rois.face_box
        cx, cy = fx + fw / 2.0, fy + fh / 2.0

        # Hareket: yüz merkezinin kareler arası kayması (yüz genişliğine göre)
        if self._last_center is not None:
            jump = np.hypot(cx - self._last_center[0], cy - self._last_center[1]) / max(fw, 1)
            self._motion = 0.8 * self._motion + 0.2 * jump
        self._last_center = (cx, cy)

        rgb = rois.rgb_mean
        brightness = float(np.mean(rgb)) if rgb is not None else rois.green_mean

        if fw < img_w * 0.18:
            return Guidance("Kameraya biraz yaklaşın", WARN)
        if fw > img_w * 0.55:
            return Guidance("Kameradan biraz uzaklaşın", WARN)
        if cx < img_w * 0.30:
            return Guidance("Biraz sağa kayın, yüzünüz ortada olsun", WARN)
        if cx > img_w * 0.70:
            return Guidance("Biraz sola kayın, yüzünüz ortada olsun", WARN)
        if brightness < 60:
            return Guidance("Ortam karanlık: yüzünüzü önden aydınlatın", BAD)
        if brightness > 215:
            return Guidance("Işık çok parlak: doğrudan ışıktan uzaklaşın", WARN)
        if self._motion > 0.02:
            return Guidance("Başınızı sabit tutun, konuşmayın", WARN)
        if not rois.extra_regions:
            return Guidance("İpucu: saçınızı kulak arkasına alın, boynunuz görünsün", WARN)
        if estimate.bpm is not None and estimate.progress >= 0.95 and estimate.confidence < 35.0:
            return Guidance("Sinyal zayıf: sakin nefes alın, ışığı artırın", WARN)
        if estimate.bpm is None:
            return Guidance("Harika, böyle sabit kalın. Ölçüm başlıyor...", OK)
        return Guidance("Mükemmel koşullar, böyle devam edin", OK)
