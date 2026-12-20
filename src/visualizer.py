"""Canlı rPPG arayüzünü (kamera görüntüsü + nabız dalgası + FFT spektrumu + BPM) çizen modül."""

from pathlib import Path
from typing import Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.face_roi import FaceROIs
from src.signal_processor import PulseEstimate


FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

FONT_BOLD_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _load_font(size: int, bold: bool = False):
    for path in (FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class RPPGHUDRenderer:
    """Kamera karesi ve sağ taraftaki canlı sinyal analiz panelini birleştirir."""

    def __init__(self, panel_width: int = 380, frame_height: int = 480) -> None:
        self.panel_width = panel_width
        self.frame_height = frame_height
        self.font_title = _load_font(18, bold=True)
        self.font_bpm = _load_font(44, bold=True)
        self.font_label = _load_font(13, bold=True)
        self.font_small = _load_font(12, bold=False)

    def _draw_rois(self, frame: np.ndarray, rois: Optional[FaceROIs]) -> np.ndarray:
        out = frame.copy()
        if rois is None:
            return out

        fx, fy, fw, fh = rois.face_box
        cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (80, 190, 255), 2, cv2.LINE_AA)

        overlay = out.copy()
        for (rx, ry, rw, rh) in (rois.forehead, rois.left_cheek, rois.right_cheek):
            cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (34, 210, 120), -1)
            cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (52, 235, 145), 2, cv2.LINE_AA)

        # Kulak ve boğaz bölgeleri (mavi tonda)
        for _name, (rx, ry, rw, rh) in getattr(rois, "extra_regions", []):
            cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (235, 170, 60), -1)
            cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (250, 190, 80), 2, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.22, out, 0.78, 0, out)
        return out

    def _draw_waveform_plot(
        self,
        panel: np.ndarray,
        x0: int,
        y0: int,
        width: int,
        height: int,
        waveform: np.ndarray,
    ) -> None:
        cv2.rectangle(panel, (x0, y0), (x0 + width, y0 + height), (34, 25, 20), -1)
        cv2.rectangle(panel, (x0, y0), (x0 + width, y0 + height), (76, 58, 48), 1)
        mid_y = y0 + height // 2
        cv2.line(panel, (x0, mid_y), (x0 + width, mid_y), (62, 48, 40), 1)

        if waveform.size < 2:
            return

        xs = np.linspace(x0 + 6, x0 + width - 6, waveform.size)
        ys = mid_y - waveform * (height * 0.40)
        pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(panel, [pts], False, (80, 240, 130), 2, cv2.LINE_AA)

    def _draw_spectrum_plot(
        self,
        panel: np.ndarray,
        x0: int,
        y0: int,
        width: int,
        height: int,
        freqs_bpm: np.ndarray,
        spectrum: np.ndarray,
        raw_bpm: Optional[float],
    ) -> None:
        cv2.rectangle(panel, (x0, y0), (x0 + width, y0 + height), (34, 25, 20), -1)
        cv2.rectangle(panel, (x0, y0), (x0 + width, y0 + height), (76, 58, 48), 1)

        if freqs_bpm.size < 2 or spectrum.size != freqs_bpm.size:
            return

        min_f = float(freqs_bpm[0])
        max_f = float(freqs_bpm[-1])
        span = max(max_f - min_f, 1.0)

        xs = x0 + 6 + ((freqs_bpm - min_f) / span) * (width - 12)
        ys = y0 + height - 8 - spectrum * (height - 18)
        pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(panel, [pts], False, (70, 200, 255), 2, cv2.LINE_AA)

        if raw_bpm is not None and min_f <= raw_bpm <= max_f:
            px = int(x0 + 6 + ((raw_bpm - min_f) / span) * (width - 12))
            cv2.line(panel, (px, y0 + 4), (px, y0 + height - 6), (80, 80, 255), 1, cv2.LINE_AA)

    def _draw_progress_bar(
        self,
        panel: np.ndarray,
        x0: int,
        y0: int,
        width: int,
        height: int,
        ratio: float,
        color_bgr,
    ) -> None:
        ratio = float(np.clip(ratio, 0.0, 1.0))
        cv2.rectangle(panel, (x0, y0), (x0 + width, y0 + height), (30, 36, 48), -1)
        fill_w = int(width * ratio)
        if fill_w > 0:
            cv2.rectangle(panel, (x0, y0), (x0 + fill_w, y0 + height), color_bgr, -1)
        cv2.rectangle(panel, (x0, y0), (x0 + width, y0 + height), (56, 66, 84), 1)

    def render(
        self,
        bgr_frame: np.ndarray,
        rois: Optional[FaceROIs],
        estimate: PulseEstimate,
        mode_label: str = "CANLI KAMERA",
    ) -> np.ndarray:
        """Kamera görüntüsü + analiz panelini tek bir HUD karesi olarak döndürür."""
        fh, fw = bgr_frame.shape[:2]
        scale = self.frame_height / float(max(fh, 1))
        new_w = int(round(fw * scale))
        cam_view = cv2.resize(self._draw_rois(bgr_frame, rois), (new_w, self.frame_height))

        panel = np.zeros((self.frame_height, self.panel_width, 3), dtype=np.uint8)
        panel[:] = (27, 19, 15)

        # Grafikler (OpenCV ile hızlı çizim)
        pad = 18
        inner_w = self.panel_width - 2 * pad
        self._draw_progress_bar(panel, pad, 162, inner_w, 10, estimate.progress, (245, 165, 56))
        snr_color = (128, 222, 74) if estimate.confidence >= 40.0 else (21, 204, 250)
        self._draw_progress_bar(panel, pad, 200, inner_w, 10, estimate.confidence / 100.0, snr_color)

        self._draw_waveform_plot(panel, pad, 240, inner_w, 86, estimate.waveform)
        self._draw_spectrum_plot(
            panel,
            pad,
            356,
            inner_w,
            82,
            estimate.freqs_bpm,
            estimate.spectrum,
            estimate.raw_bpm,
        )

        # Türkçe metinleri Pillow ile keskin çiz
        pil_panel = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_panel)

        draw.text((pad, 14), "Temassız Nabız Ölçer (rPPG)", font=self.font_title, fill=(241, 245, 249))
        draw.text((pad, 39), f"Mod: {mode_label}", font=self.font_small, fill=(148, 163, 184))

        bpm_text = f"{estimate.bpm:.0f} BPM" if estimate.bpm is not None else "-- BPM"
        bpm_color = (74, 222, 128) if (estimate.bpm is not None and estimate.confidence >= 35.0) else (250, 204, 21)
        draw.text((pad, 62), bpm_text, font=self.font_bpm, fill=bpm_color)

        draw.text((pad, 118), estimate.status_message, font=self.font_small, fill=(226, 232, 240))
        draw.text(
            (pad, 142),
            f"Ölçüm Süresi: {estimate.elapsed_seconds:.1f} sn  (%{estimate.progress * 100:.0f})",
            font=self.font_small,
            fill=(148, 163, 184),
        )
        draw.text(
            (pad, 180),
            f"Sinyal Kalitesi (SNR): %{estimate.confidence:.0f}  |  FPS: {estimate.sample_rate:.1f}",
            font=self.font_small,
            fill=(148, 163, 184),
        )
        draw.text((pad, 220), "Canlı Nabız Dalgası (Yeşil Kanal)", font=self.font_label, fill=(134, 239, 172))
        draw.text((pad, 336), "FFT Frekans Spektrumu (42 - 180 BPM)", font=self.font_label, fill=(253, 224, 71))

        draw.text(
            (pad, self.frame_height - 34),
            "r: Sıfırla  |  q: Çıkış   •   Tıbbi amaçlı değildir",
            font=self.font_small,
            fill=(100, 116, 139),
        )

        panel_bgr = cv2.cvtColor(np.array(pil_panel), cv2.COLOR_RGB2BGR)
        return np.hstack([cam_view, panel_bgr])
