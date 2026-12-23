"""Web Kamerasından Temassız Nabız Ölçer (rPPG) - Ana Giriş Noktası.

Kullanım:
    py main.py                      # Başlangıç ekranı (kullanıcı adı + ayarlar)
    py main.py --camera             # Doğrudan canlı webcam modu
    py main.py --demo               # Kamerasız sentetik demo (72 BPM)
    py main.py --demo --bpm 88      # Farklı bir hedef BPM ile demo
    py main.py --video dosya.mp4    # Kayıtlı yüz videosu üzerinden ölçüm
"""

import argparse
import sys
from typing import Optional
import time
from pathlib import Path
import cv2

from src.demo_generator import render_synthetic_face_frame
from src.face_roi import FaceROIDetector
from src.signal_processor import RPPGSignalProcessor
from src.visualizer import RPPGHUDRenderer
from src.alerts import HeartRateAlarm
from src.guidance import MeasurementCoach


def run_demo(
    true_bpm: float = 72.0,
    duration: float = 20.0,
    headless: bool = False,
    user_name: str = "",
    alarm: Optional[HeartRateAlarm] = None,
) -> float:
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
        processor.add_sample(t, rois.green_mean, rgb=rois.rgb_mean)
        last_estimate = processor.analyze()
        if alarm is not None:
            alarm.update(last_estimate, now=t)

        if not headless:
            hud = renderer.render(
                frame,
                rois,
                last_estimate,
                mode_label=_with_user(f"DEMO (Hedef: {true_bpm:.0f} BPM)", user_name),
                alert_message=alarm.active_message if alarm is not None else None,
            )
            cv2.imshow("Temassiz Nabiz Olcer (rPPG)", hud)
            key = cv2.waitKey(max(1, int(dt * 1000))) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                processor.reset()
                renderer.reset_stats()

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


def _with_user(label: str, user_name: str) -> str:
    return f"{user_name} | {label}" if user_name else label


def run_camera_or_video(
    source,
    mode_label: str,
    user_name: str = "",
    alarm: Optional[HeartRateAlarm] = None,
) -> None:
    """Webcam (source=0) veya video dosyası üzerinden canlı rPPG ölçümü yapar."""
    if isinstance(source, int) and sys.platform.startswith("win"):
        # DirectShow, Windows'ta daha kararlı FPS sağlar; açılmazsa varsayılana dön
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    if isinstance(source, int) and cap.isOpened():
        # Sabit çözünürlük ve 30 FPS: düzenli örnekleme nabız frekansının doğruluğunu artırır
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise RuntimeError(
            "Kamera veya video açılamadı. "
            "Kamerasız test etmek için 'py main.py --demo' komutunu kullanabilirsiniz."
        )

    mode_label = _with_user(mode_label, user_name)
    detector = FaceROIDetector()
    processor = RPPGSignalProcessor(window_seconds=15.0, min_seconds=5.0)
    renderer = RPPGHUDRenderer()
    coach = MeasurementCoach()
    alarm = alarm if alarm is not None else HeartRateAlarm()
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
                processor.add_sample(now, rois.green_mean, rgb=rois.rgb_mean)

            estimate = processor.analyze()
            guidance = coach.evaluate(frame.shape, rois, estimate)
            alarm.update(estimate)
            hud = renderer.render(
                frame,
                rois,
                estimate,
                mode_label=mode_label,
                guidance=guidance,
                alert_message=alarm.active_message,
            )
            cv2.imshow("Temassiz Nabiz Olcer (rPPG)", hud)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                detector.reset()
                processor.reset()
                renderer.reset_stats()
                coach.reset()
                alarm.reset()
                start_time = time.perf_counter()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Web Kamerasından Temassız Nabız Ölçer (rPPG)"
    )
    parser.add_argument("--camera", action="store_true", help="Başlangıç ekranı olmadan canlı kamerayı aç")
    parser.add_argument("--demo", action="store_true", help="Kamerasız sentetik demo modunda çalıştır")
    parser.add_argument("--bpm", type=float, default=72.0, help="Demo modunda kullanılacak gerçek BPM değeri")
    parser.add_argument("--video", type=Path, help="Bir video dosyası üzerinden nabız analizi yap")
    parser.add_argument("--camera-index", type=int, default=0, help="Kullanılacak kamera indeksi (varsayılan: 0)")
    parser.add_argument("--no-voice", action="store_true", help="Kritik nabızda sesli uyarıyı kapat")
    parser.add_argument("--headless", action="store_true", help="Demo modunda pencere açmadan sonucu yazdır")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        run_demo(true_bpm=args.bpm, headless=args.headless,
                 alarm=None if args.headless else HeartRateAlarm(enabled=not args.no_voice))
    elif args.video:
        if not args.video.exists():
            raise FileNotFoundError(f"Video dosyası bulunamadı: {args.video}")
        run_camera_or_video(str(args.video), mode_label=f"VIDEO ({args.video.name})")
    elif args.camera:
        run_camera_or_video(args.camera_index, mode_label="CANLI KAMERA",
                            alarm=HeartRateAlarm(enabled=not args.no_voice))
    else:
        from src.launcher import run_launcher

        settings = run_launcher()
        if settings is None:
            return
        name = settings["user_name"]
        print(f"Merhaba {name}!")
        alarm = HeartRateAlarm(
            low_bpm=float(settings.get("alert_low", 50)),
            high_bpm=float(settings.get("alert_high", 120)),
            enabled=bool(settings.get("voice_alert", True)),
        )
        if settings["mode"] == "demo":
            run_demo(true_bpm=float(settings["demo_bpm"]),
                     duration=float(settings["demo_duration"]), user_name=name, alarm=alarm)
        else:
            run_camera_or_video(int(settings["camera_index"]), mode_label="CANLI KAMERA",
                                user_name=name, alarm=alarm)


if __name__ == "__main__":
    main()
