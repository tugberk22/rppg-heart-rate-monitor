from pathlib import Path
from typing import List, Optional, Tuple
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

BG = (11, 17, 32)
CARD = (22, 31, 50)
BORDER = (45, 58, 82)
TRACK = (38, 49, 70)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
FAINT = (100, 116, 139)
GREEN = (74, 222, 128)
AMBER = (250, 204, 21)
RED = (248, 80, 96)
BLUE = (56, 189, 248)


def _load_font(size: int, bold: bool = False):
    for path in (FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class RPPGHUDRenderer:
    def __init__(self, panel_width: int = 400, frame_height: int = 480) -> None:
        self.panel_width = panel_width
        self.frame_height = frame_height
        self.font_title = _load_font(18, bold=True)
        self.font_bpm = _load_font(46, bold=True)
        self.font_unit = _load_font(15, bold=True)
        self.font_label = _load_font(12, bold=True)
        self.font_small = _load_font(12, bold=False)
        self.font_tiny = _load_font(10, bold=False)
        self._session_bpms: List[float] = []

    def reset_stats(self) -> None:
        self._session_bpms.clear()

    @staticmethod
    def _cheek_heatmap(frame: np.ndarray, out: np.ndarray, rect, beat: float) -> None:
        rx, ry, rw, rh = rect
        roi = frame[ry : ry + rh, rx : rx + rw]
        if roi.size == 0:
            return
        step = max(5, min(rw, rh) // 6)
        green = cv2.blur(roi[:, :, 1].astype(np.float32), (step, step))
        mean, std = float(green.mean()), float(green.std()) + 1e-6
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, np.array([40, 130, 75], np.uint8), np.array([235, 178, 132], np.uint8))
        pulse = 0.5 + 0.5 * float(np.clip(beat, -1.0, 1.0))
        for y in range(step // 2, rh, step):
            for x in range(step // 2, rw, step):
                if skin[y, x] == 0:
                    continue
                local = float(np.clip((green[y, x] - mean) / (2.5 * std), -0.5, 0.5)) + 0.5
                heat = float(np.clip(0.35 * local + 0.65 * pulse, 0.0, 1.0))
                color = (int(40 + 100 * heat), int(150 + 105 * heat), int(40 + 100 * heat))
                radius = 1 + int(round(heat * max(2, step // 3)))
                cv2.circle(out, (rx + x, ry + y), radius, color, -1, cv2.LINE_AA)

    def _draw_rois(self, frame: np.ndarray, rois: Optional[FaceROIs], beat: float = 0.0) -> np.ndarray:
        out = frame.copy()
        if rois is None:
            return out

        fx, fy, fw, fh = rois.face_box
        cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (80, 190, 255), 2, cv2.LINE_AA)

        overlay = out.copy()
        rx, ry, rw, rh = rois.forehead
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (34, 210, 120), -1)
        cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (52, 235, 145), 2, cv2.LINE_AA)
        for rect in (rois.left_cheek, rois.right_cheek):
            self._cheek_heatmap(frame, out, rect, beat)
            rx, ry, rw, rh = rect
            cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (52, 235, 145), 1, cv2.LINE_AA)

        for _name, (rx, ry, rw, rh) in getattr(rois, "extra_regions", []):
            cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (235, 170, 60), -1)
            cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), (250, 190, 80), 2, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.22, out, 0.78, 0, out)
        return out


    @staticmethod
    def _card(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int]) -> None:
        draw.rounded_rectangle(box, radius=10, fill=CARD, outline=BORDER, width=1)

    @staticmethod
    def _bar(draw, x0: int, y0: int, w: int, ratio: float, color) -> None:
        ratio = float(np.clip(ratio, 0.0, 1.0))
        draw.rounded_rectangle((x0, y0, x0 + w, y0 + 6), radius=3, fill=TRACK)
        if ratio > 0.02:
            draw.rounded_rectangle((x0, y0, x0 + int(w * ratio), y0 + 6), radius=3, fill=color)

    @staticmethod
    def _heart(draw, cx: int, cy: int, size: float, color) -> None:
        r = size * 0.5
        draw.ellipse((cx - 2 * r, cy - r * 1.6, cx, cy + r * 0.4), fill=color)
        draw.ellipse((cx, cy - r * 1.6, cx + 2 * r, cy + r * 0.4), fill=color)
        draw.polygon([(cx - 2 * r + 1, cy - r * 0.35), (cx + 2 * r - 1, cy - r * 0.35), (cx, cy + r * 2.0)], fill=color)

    @staticmethod
    def _plot(draw, box, ys: np.ndarray, color, baseline_mid: bool) -> None:
        x0, y0, x1, y1 = box
        if baseline_mid:
            mid = (y0 + y1) // 2
            draw.line((x0 + 8, mid, x1 - 8, mid), fill=TRACK, width=1)
        if ys.size < 2:
            return
        xs = np.linspace(x0 + 8, x1 - 8, ys.size)
        pts = list(zip(xs.tolist(), ys.tolist()))
        draw.line(pts, fill=color, width=2, joint="curve")

    def _draw_banners(self, cam_bgr: np.ndarray, guidance, alert_message: Optional[str]) -> np.ndarray:
        img = Image.fromarray(cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        w, h = img.size
        if guidance is not None:
            color = {"ok": GREEN, "warn": AMBER, "bad": RED}.get(guidance.level, AMBER)
            tw = int(d.textlength(guidance.text, font=self.font_label))
            x0 = max(10, (w - tw) // 2 - 20)
            d.rounded_rectangle((x0, 12, min(w - 10, x0 + tw + 40), 42), radius=15, fill=(11, 17, 32, 210), outline=color, width=2)
            d.ellipse((x0 + 12, 23, x0 + 20, 31), fill=color)
            d.text((x0 + 28, 19), guidance.text, font=self.font_label, fill=TEXT)
        if alert_message:
            d.rounded_rectangle((12, h - 56, w - 12, h - 14), radius=12, fill=(185, 28, 28, 230))
            tw = int(d.textlength(alert_message, font=self.font_unit))
            d.text(((w - tw) // 2, h - 46), alert_message, font=self.font_unit, fill=(255, 255, 255))
        out = Image.alpha_composite(img, layer).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _zone(bpm: float):
        if bpm < 60:
            return "Düşük", AMBER
        if bpm <= 100:
            return "Normal", GREEN
        return "Yüksek", RED

    def render(
        self,
        bgr_frame: np.ndarray,
        rois: Optional[FaceROIs],
        estimate: PulseEstimate,
        mode_label: str = "CANLI KAMERA",
        guidance=None,
        alert_message: Optional[str] = None,
    ) -> np.ndarray:
        fh, fw = bgr_frame.shape[:2]
        scale = self.frame_height / float(max(fh, 1))
        new_w = int(round(fw * scale))
        beat = float(estimate.waveform[-1]) if estimate.waveform.size else 0.0
        cam_view = cv2.resize(self._draw_rois(bgr_frame, rois, beat), (new_w, self.frame_height))
        if guidance is not None or alert_message:
            cam_view = self._draw_banners(cam_view, guidance, alert_message)

        W, H, pad = self.panel_width, self.frame_height, 16
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        good = estimate.bpm is not None and estimate.confidence >= 35.0
        if good:
            self._session_bpms.append(float(estimate.bpm))

        d.text((pad, 12), "Temassız Nabız Ölçer", font=self.font_title, fill=TEXT)
        chip = f"rPPG · {getattr(estimate, 'method', 'GREEN')}"
        cw = int(d.textlength(chip, font=self.font_tiny)) + 14
        d.rounded_rectangle((W - pad - cw, 15, W - pad, 33), radius=9, fill=CARD, outline=BORDER)
        d.text((W - pad - cw + 7, 18), chip, font=self.font_tiny, fill=BLUE)
        d.text((pad, 38), mode_label, font=self.font_small, fill=MUTED)

        self._card(d, (pad, 60, W - pad, 146))
        beat = float(estimate.waveform[-1]) if estimate.waveform.size else 0.0
        heart_color = RED if estimate.bpm is not None else BORDER
        self._heart(d, pad + 40, 98, 22 * (1.0 + 0.12 * max(beat, 0.0)), heart_color)
        bpm_text = f"{estimate.bpm:.0f}" if estimate.bpm is not None else "--"
        d.text((pad + 78, 68), bpm_text, font=self.font_bpm, fill=GREEN if good else AMBER)
        tw = int(d.textlength(bpm_text, font=self.font_bpm))
        d.text((pad + 84 + tw, 100), "BPM", font=self.font_unit, fill=MUTED)
        if estimate.bpm is not None:
            zone, zcolor = self._zone(estimate.bpm)
            zw = int(d.textlength(zone, font=self.font_label)) + 18
            d.rounded_rectangle((W - pad - 12 - zw, 92, W - pad - 12, 114), radius=11, outline=zcolor, width=2)
            d.text((W - pad - 12 - zw + 9, 95), zone, font=self.font_label, fill=zcolor)
        d.text((pad + 14, 124), estimate.status_message, font=self.font_small, fill=TEXT)

        half = (W - 2 * pad - 14) // 2
        d.text((pad, 156), f"Ölçüm  {estimate.elapsed_seconds:.0f} sn", font=self.font_tiny, fill=MUTED)
        self._bar(d, pad, 172, half, estimate.progress, BLUE)
        x2 = pad + half + 14
        d.text((x2, 156), f"Sinyal kalitesi  %{estimate.confidence:.0f}", font=self.font_tiny, fill=MUTED)
        self._bar(d, x2, 172, half, estimate.confidence / 100.0, GREEN if estimate.confidence >= 40 else AMBER)

        if self._session_bpms:
            arr = np.asarray(self._session_bpms)
            stats = f"Min {arr.min():.0f}   ·   Ort {arr.mean():.0f}   ·   Maks {arr.max():.0f}"
        else:
            stats = "Min --   ·   Ort --   ·   Maks --"
        d.text((pad, 188), stats, font=self.font_small, fill=TEXT)
        fps_txt = f"{estimate.sample_rate:.0f} FPS"
        d.text((W - pad - int(d.textlength(fps_txt, font=self.font_small)), 188), fps_txt, font=self.font_small, fill=MUTED)

        d.text((pad, 214), "Canlı nabız dalgası", font=self.font_label, fill=GREEN)
        wbox = (pad, 232, W - pad, 316)
        self._card(d, wbox)
        mid = (wbox[1] + wbox[3]) / 2
        self._plot(d, wbox, mid - estimate.waveform * (wbox[3] - wbox[1]) * 0.38, GREEN, True)

        d.text((pad, 326), "Frekans spektrumu (42 - 180 BPM)", font=self.font_label, fill=AMBER)
        sbox = (pad, 344, W - pad, 428)
        self._card(d, sbox)
        if estimate.freqs_bpm.size >= 2 and estimate.spectrum.size == estimate.freqs_bpm.size:
            ys = sbox[3] - 8 - estimate.spectrum * (sbox[3] - sbox[1] - 18)
            self._plot(d, sbox, ys, BLUE, False)
            if estimate.raw_bpm is not None:
                lo, hi = float(estimate.freqs_bpm[0]), float(estimate.freqs_bpm[-1])
                if lo <= estimate.raw_bpm <= hi:
                    px = sbox[0] + 8 + (estimate.raw_bpm - lo) / max(hi - lo, 1.0) * (sbox[2] - sbox[0] - 16)
                    d.line((px, sbox[1] + 6, px, sbox[3] - 6), fill=RED, width=1)

        d.text((pad, H - 30), "r: Sıfırla   ·   q: Çıkış   ·   Tıbbi amaçlı değildir", font=self.font_small, fill=FAINT)

        panel_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        return np.hstack([cam_view, panel_bgr])
