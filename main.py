"""Web Kamerasından Temassız Nabız Ölçer (rPPG) - Ana Giriş Noktası.

Kullanım:
    py main.py                      # Canlı webcam modu (varsayılan)
    py main.py --demo               # Kamerasız sentetik demo (72 BPM)
    py main.py --demo --bpm 88      # Farklı bir hedef BPM ile demo
    py main.py --video dosya.mp4    # Kayıtlı yüz videosu üzerinden ölçüm
"""

import argparse
import time
from pathlib import Path
import cv2

from src.demo_generator import render_synthetic_face_frame
from src.face_roi import FaceROIDetector
from src.signal_processor import RPPGSignalProcessor
from src.visualizer import RPPGHUDRenderer


def run_demo(true_bpm: float = 72.0, duration: float = 20.0, headless: bool = False) -> float:
    """Bilinen bir nabız değeriyle sentetik demo çalıştırır."""
    processor = RPPGSignalProcessor(window_seconds=15.0, min_seconds=5.0)
    renderer = RPPGHUDRenderer()
    fps = 30.0
    dt = 1.0 / fps
    total_frames = int(duration * fps)

    print(f"Sentetik demo başlatıldı (Gerçek Nabız: {true_bpm:.0f} BPM). Çıkmak için 'q', sıfırlamak için 'r'.")
    last_estimate = None

    for i in range(total_frames):
        t = i * dt
        frame, rois = render_synthetic_face_frame(t, true_bpm=true_bpm)
        processor.add_sample(t, rois.green_mean)
        last_estimate = processor.analyze()

        if not headless:
            hud = renderer.render(
                frame,
                rois,
                last_estimate,
                mode_label=f"DEMO (Hedef: {true_bpm:.0f} BPM)",
            )
            cv2.imshow("Temassiz Nabiz Olcer (rPPG)", hud)
            key = cv2.waitKey(max(1, int(dt * 1000))) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                processor.reset()

    if not headless:
        cv2.destroyAllWindows()

    if last_estimate is None or last_estimate.bpm is None:
        raise RuntimeError("Demo sırasında BPM hesaplanamadı.")

    print(
        f"Demo Tamamlandı | Gerçek: {true_bpm:.1f} BPM | "
        f"Tahmin: {last_estimate.bpm:.1f} BPM | "
        f"Kalite: %{last_estimate.confidence:.1f}"
    )
    return last_estimate.bpm


def run_camera_or_video(source, mode_label: str) -> None:
    """Webcam (source=0) veya video dosyası üzerinden canlı rPPG ölçümü yapar."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            "Kamera veya video açılamadı. "
            "Kamerasız test etmek için 'py main.py --demo' komutunu kullanabilirsiniz."
        )

    detector = FaceROIDetector()
    processor = RPPGSignalProcessor(window_seconds=15.0, min_seconds=5.0)
    renderer = RPPGHUDRenderer()
    start_time = time.perf_counter()

    print(f"{mode_label} başlatıldı. Kameraya sakin bakın. Çıkmak için 'q', sıfırlamak için 'r'.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if isinstance(source, int):
                frame = cv2.flip(frame, 1)

            now = time.perf_counter() - start_time
            rois = detector.detect(frame)
            if rois is not None:
                processor.add_sample(now, rois.green_mean)

            estimate = processor.analyze()
            hud = renderer.render(frame, rois, estimate, mode_label=mode_label)
            cv2.imshow("Temassiz Nabiz Olcer (rPPG)", hud)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                detector.reset()
                processor.reset()
                start_time = time.perf_counter()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Web Kamerasından Temassız Nabız Ölçer (rPPG)"
    )
    parser.add_argument("--demo", action="store_true", help="Kamerasız sentetik demo modunda çalıştır")
    parser.add_argument("--bpm", type=float, default=72.0, help="Demo modunda kullanılacak gerçek BPM değeri")
    parser.add_argument("--video", type=Path, help="Bir video dosyası üzerinden nabız analizi yap")
    parser.add_argument("--camera-index", type=int, default=0, help="Kullanılacak kamera indeksi (varsayılan: 0)")
    parser.add_argument("--headless", action="store_true", help="Demo modunda pencere açmadan sonucu yazdır")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        run_demo(true_bpm=args.bpm, headless=args.headless)
    elif args.video:
        if not args.video.exists():
            raise FileNotFoundError(f"Video dosyası bulunamadı: {args.video}")
        run_camera_or_video(str(args.video), mode_label=f"VIDEO ({args.video.name})")
    else:
        run_camera_or_video(args.camera_index, mode_label="CANLI KAMERA")


if __name__ == "__main__":
    main()
