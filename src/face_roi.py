"""Yüz tespiti ve alın / yanak / kulak / boğaz cilt bölgesi (ROI) seçimi modülü.

Haar Cascade ile yüz kutusunu bulur, çerçeve titremesini azaltmak için
üstel hareketli ortalama (EMA) uygular ve alın + iki yanak bölgesinden
yalnızca cilt piksellerinin ortalama yeşil kanal değerini hesaplar.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np


Rect = Tuple[int, int, int, int]  # (x, y, w, h)


@dataclass
class FaceROIs:
    face_box: Rect
    forehead: Rect
    left_cheek: Rect
    right_cheek: Rect
    green_mean: float
    skin_pixel_count: int
    # Ek bölgeler: kulaklar ve boğaz (karotis). Yalnızca yeterli cilt görünürse kullanılır.
    extra_regions: List[Tuple[str, Rect]] = field(default_factory=list)


class FaceROIDetector:
    """Kameradan gelen karede yüzü ve alın/yanak bölgelerini (ROI) takip eder."""

    def __init__(self, smooth_alpha: float = 0.25) -> None:
        cascade_path = str(Path_join_cascade())
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Haar Cascade yüz modeli yüklenemedi: {cascade_path}")
        self.smooth_alpha = smooth_alpha
        self._smoothed_box: Optional[Tuple[float, float, float, float]] = None
        self._missed_frames = 0

    def _smooth_face_box(self, box: Rect) -> Rect:
        x, y, w, h = [float(v) for v in box]
        if self._smoothed_box is None:
            self._smoothed_box = (x, y, w, h)
        else:
            a = self.smooth_alpha
            sx, sy, sw, sh = self._smoothed_box
            self._smoothed_box = (
                a * x + (1 - a) * sx,
                a * y + (1 - a) * sy,
                a * w + (1 - a) * sw,
                a * h + (1 - a) * sh,
            )
        return tuple(int(round(v)) for v in self._smoothed_box)  # type: ignore[return-value]

    @staticmethod
    def _clip_rect(rect: Rect, img_w: int, img_h: int) -> Optional[Rect]:
        x, y, w, h = rect
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return None
        return (x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def _extract_skin_green_mean(roi_bgr: np.ndarray) -> Tuple[Optional[float], int]:
        """YCrCb cilt maskesiyle saç/gözlük/gölgeyi dışlayıp yeşil ortalamayı döndürür."""
        if roi_bgr.size == 0:
            return None, 0

        ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
        lower = np.array([40, 130, 75], dtype=np.uint8)
        upper = np.array([255, 178, 132], dtype=np.uint8)
        skin_mask = cv2.inRange(ycrcb, lower, upper)

        green = roi_bgr[:, :, 1]
        skin_pixels = green[skin_mask > 0]

        # Yeterli cilt pikseli varsa maskeli ortalamayı, yoksa tüm ROI ortalamasını kullan
        if skin_pixels.size >= max(25, int(green.size * 0.25)):
            return float(np.mean(skin_pixels)), int(skin_pixels.size)
        return float(np.mean(green)), int(green.size)

    @staticmethod
    def _skin_fraction(roi_bgr: np.ndarray) -> float:
        if roi_bgr.size == 0:
            return 0.0
        ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(
            ycrcb,
            np.array([40, 130, 75], dtype=np.uint8),
            np.array([255, 178, 132], dtype=np.uint8),
        )
        return float(np.count_nonzero(mask)) / float(mask.size)

    @staticmethod
    def extra_region_rects(face_box: Rect) -> List[Tuple[str, Rect, float]]:
        """Kulak ve boğaz bölgelerini yüz kutusuna göre konumlandırır (ad, kutu, ağırlık)."""
        fx, fy, fw, fh = face_box
        ear_w, ear_h = int(fw * 0.13), int(fh * 0.26)
        ear_y = fy + int(fh * 0.36)
        return [
            # Kulak memesi/kepçesi: yüz kutusunun hemen dışında, göz-burun hizasında
            ("Sol kulak", (fx - int(fw * 0.10), ear_y, ear_w, ear_h), 0.6),
            ("Sağ kulak", (fx + fw - int(fw * 0.03), ear_y, ear_w, ear_h), 0.6),
            # Boğaz / karotis: çenenin altında, nabız atımının güçlü olduğu bölge
            ("Boğaz", (fx + int(fw * 0.30), fy + fh + int(fh * 0.06), int(fw * 0.40), int(fh * 0.24)), 0.9),
        ]

    def detect(self, bgr_frame: np.ndarray) -> Optional[FaceROIs]:
        """Karedeki en büyük yüzü bulup alın ve yanak ROI değerlerini döndürür."""
        img_h, img_w = bgr_frame.shape[:2]
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(90, 90),
        )

        if len(faces) == 0:
            self._missed_frames += 1
            if self._missed_frames > 10 or self._smoothed_box is None:
                self._smoothed_box = None
                return None
            fx, fy, fw, fh = tuple(int(round(v)) for v in self._smoothed_box)
        else:
            self._missed_frames = 0
            largest = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            fx, fy, fw, fh = self._smooth_face_box(
                (int(largest[0]), int(largest[1]), int(largest[2]), int(largest[3]))
            )

        # Alın ve yanak bölgeleri (yüz kutusuna göre oransal konumlar)
        forehead_raw = (
            fx + int(fw * 0.26),
            fy + int(fh * 0.12),
            int(fw * 0.48),
            int(fh * 0.17),
        )
        left_cheek_raw = (
            fx + int(fw * 0.18),
            fy + int(fh * 0.54),
            int(fw * 0.22),
            int(fh * 0.20),
        )
        right_cheek_raw = (
            fx + int(fw * 0.60),
            fy + int(fh * 0.54),
            int(fw * 0.22),
            int(fh * 0.20),
        )

        forehead = self._clip_rect(forehead_raw, img_w, img_h)
        left_cheek = self._clip_rect(left_cheek_raw, img_w, img_h)
        right_cheek = self._clip_rect(right_cheek_raw, img_w, img_h)
        if forehead is None or left_cheek is None or right_cheek is None:
            return None

        weighted_sum = 0.0
        total_pixels = 0
        # Alın bölgesi damar yoğunluğu nedeniyle biraz daha yüksek ağırlık alır
        regions: List[Tuple[Rect, float]] = [
            (forehead, 1.3),
            (left_cheek, 1.0),
            (right_cheek, 1.0),
        ]

        total_weight = 0.0
        for (rx, ry, rw, rh), weight in regions:
            roi = bgr_frame[ry : ry + rh, rx : rx + rw]
            mean_g, count = self._extract_skin_green_mean(roi)
            if mean_g is not None and count > 0:
                weighted_sum += mean_g * weight
                total_weight += weight
                total_pixels += count

        # Kulak ve boğaz: yalnızca bölgenin büyük kısmı cilt ise (saç/arka plan/yaka değilse) ekle
        extras: List[Tuple[str, Rect]] = []
        for name, raw_rect, weight in self.extra_region_rects((fx, fy, fw, fh)):
            rect = self._clip_rect(raw_rect, img_w, img_h)
            if rect is None:
                continue
            rx, ry, rw, rh = rect
            roi = bgr_frame[ry : ry + rh, rx : rx + rw]
            if self._skin_fraction(roi) < 0.45:
                continue
            mean_g, count = self._extract_skin_green_mean(roi)
            if mean_g is not None and count > 0:
                weighted_sum += mean_g * weight
                total_weight += weight
                total_pixels += count
                extras.append((name, rect))

        if total_weight == 0.0:
            return None

        return FaceROIs(
            face_box=(fx, fy, fw, fh),
            forehead=forehead,
            left_cheek=left_cheek,
            right_cheek=right_cheek,
            green_mean=weighted_sum / total_weight,
            skin_pixel_count=total_pixels,
            extra_regions=extras,
        )

    def reset(self) -> None:
        self._smoothed_box = None
        self._missed_frames = 0


def Path_join_cascade() -> str:
    return cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
