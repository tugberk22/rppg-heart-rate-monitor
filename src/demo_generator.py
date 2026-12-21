"""Kamerasız demo ve otomatik doğrulama için sentetik rPPG sinyal/kare üreteci.

Bilinen bir nabız değeriyle (ör. 72 BPM) cilt bölgesindeki mikro yeşil ışık
titreşimini simüle eder. Böylece webcam olmadan bile tüm arayüz ve FFT
algoritması test edilebilir.
"""

from typing import Tuple
import cv2
import numpy as np

from src.face_roi import FaceROIs


def generate_pulse_sample(t: float, true_bpm: float, noise_std: float = 0.08, seed_val: int = 0) -> float:
    """Belirtilen zaman ve gerçek BPM değerine göre tek bir yeşil kanal değeri üretir."""
    freq = true_bpm / 60.0
    # Kalp atışı dalgasını temel sinüs + hafif ikinci harmonik ile modelle
    pulse = 1.0 * np.sin(2.0 * np.pi * freq * t) + 0.28 * np.sin(4.0 * np.pi * freq * t + 0.4)
    # Yavaş nefes / ortam ışığı salınımı (trend temizleme testi için)
    drift = 0.45 * np.sin(2.0 * np.pi * 0.12 * t) + 0.04 * t
    rng = np.random.default_rng(seed_val)
    noise = float(rng.normal(0.0, noise_std))
    return 145.0 + pulse + drift + noise


def render_synthetic_face_frame(
    t: float,
    true_bpm: float,
    width: int = 640,
    height: int = 480,
) -> Tuple[np.ndarray, FaceROIs]:
    """Alın ve yanaklarda mikro yeşil parlaklık değişimi olan sentetik bir kare çizer."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (28, 32, 42)

    # Hafif ızgara arka plan
    for x in range(0, width, 40):
        cv2.line(frame, (x, 0), (x, height), (36, 42, 54), 1)
    for y in range(0, height, 40):
        cv2.line(frame, (0, y), (width, y), (36, 42, 54), 1)

    freq = true_bpm / 60.0
    pulse = np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(4.0 * np.pi * freq * t + 0.4)
    green_shift = float(pulse * 3.5)

    cx, cy = width // 2, height // 2 + 6
    skin_b = 115
    skin_g = int(np.clip(148 + green_shift, 0, 255))
    skin_r = 188

    # Omuz silüeti
    cv2.ellipse(frame, (cx, height - 10), (150, 95), 0, 180, 360, (55, 65, 85), -1, cv2.LINE_AA)
    # Boyun ve kulaklar
    cv2.rectangle(frame, (cx - 46, cy + 100), (cx + 46, cy + 200), (skin_b, skin_g, skin_r), -1)
    cv2.ellipse(frame, (cx - 100, cy), (16, 32), 0, 0, 360, (skin_b, skin_g, skin_r), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (cx + 100, cy), (16, 32), 0, 0, 360, (skin_b, skin_g, skin_r), -1, cv2.LINE_AA)
    # Yüz ovali
    cv2.ellipse(frame, (cx, cy), (98, 128), 0, 0, 360, (skin_b, skin_g, skin_r), -1, cv2.LINE_AA)
    # Saç
    cv2.ellipse(frame, (cx, cy - 82), (98, 56), 0, 180, 360, (42, 34, 30), -1, cv2.LINE_AA)
    # Gözler ve ağız
    cv2.circle(frame, (cx - 34, cy - 12), 10, (42, 42, 46), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + 34, cy - 12), 10, (42, 42, 46), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (cx, cy + 56), (28, 12), 0, 10, 170, (92, 82, 130), 3, cv2.LINE_AA)

    face_box = (cx - 102, cy - 128, 204, 256)
    forehead = (cx - 48, cy - 92, 96, 38)
    left_cheek = (cx - 68, cy + 12, 46, 42)
    right_cheek = (cx + 22, cy + 12, 46, 42)

    green_val = float(skin_g) + float(0.10 * np.sin(2.0 * np.pi * 0.15 * t))
    # Gerçekçi RGB: nabız en çok yeşilde, daha az kırmızı/mavide; ortak ışık dalgalanması her kanalda
    light = 1.0 + 0.02 * np.sin(2.0 * np.pi * 0.2 * t)
    rgb_val = (
        (skin_r + 0.35 * green_shift) * light,
        (148.0 + green_shift) * light,
        (skin_b + 0.15 * green_shift) * light,
    )
    rois = FaceROIs(
        face_box=face_box,
        forehead=forehead,
        left_cheek=left_cheek,
        right_cheek=right_cheek,
        green_mean=green_val,
        skin_pixel_count=4200,
        rgb_mean=tuple(float(v) for v in rgb_val),
        extra_regions=[
            ("Sol kulak", (cx - 112, cy - 22, 22, 44)),
            ("Sağ kulak", (cx + 90, cy - 22, 22, 44)),
            ("Boğaz", (cx - 36, cy + 140, 72, 48)),
        ],
    )
    return frame, rois
