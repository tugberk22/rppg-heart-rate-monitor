"""rPPG sinyal işleme, FFT bant geçiren filtre ve HUD çizimi doğrulama testleri."""

import unittest
import numpy as np

from src.demo_generator import generate_pulse_sample, render_synthetic_face_frame
from src.signal_processor import RPPGSignalProcessor
from src.visualizer import RPPGHUDRenderer


class TestRPPGSystem(unittest.TestCase):
    def test_fft_bpm_accuracy_across_rates(self) -> None:
        """60, 72, 95 ve 118 BPM sinyalleri ±2 BPM hata içinde yakalanmalı."""
        rng = np.random.default_rng(42)
        for true_bpm in (60.0, 72.0, 95.0, 118.0):
            processor = RPPGSignalProcessor(window_seconds=15.0, min_seconds=5.0)
            t = 0.0
            step_idx = 0
            while t < 18.0:
                val = generate_pulse_sample(t, true_bpm=true_bpm, noise_std=0.12, seed_val=step_idx)
                processor.add_sample(t, val)
                # Gerçek webcam FPS dalgalanmasını simüle et (26-34 FPS arası)
                t += float(rng.uniform(0.029, 0.038))
                step_idx += 1

            est = processor.analyze()
            self.assertIsNotNone(est.bpm, f"{true_bpm} BPM için tahmin None döndü.")
            self.assertLessEqual(
                abs(est.bpm - true_bpm),
                2.0,
                f"Gerçek: {true_bpm}, Tahmin: {est.bpm:.2f}",
            )
            self.assertGreater(est.confidence, 40.0)

    def test_synthetic_demo_and_hud_render(self) -> None:
        """Sentetik yüz kareleri ve HUD arayüzü hatasız çalışmalı."""
        processor = RPPGSignalProcessor(window_seconds=15.0, min_seconds=5.0)
        renderer = RPPGHUDRenderer()
        last_hud = None
        last_est = None

        for i in range(480):  # 16 sn @ 30 FPS
            t = i / 30.0
            frame, rois = render_synthetic_face_frame(t, true_bpm=78.0)
            processor.add_sample(t, rois.green_mean)
            last_est = processor.analyze()
            if i == 479:
                last_hud = renderer.render(frame, rois, last_est, mode_label="TEST DEMO")

        self.assertIsNotNone(last_est)
        self.assertIsNotNone(last_est.bpm)
        self.assertLessEqual(abs(last_est.bpm - 78.0), 2.5)
        self.assertIsNotNone(last_hud)
        self.assertEqual(last_hud.shape[0], 480)
        self.assertGreater(last_hud.shape[1], 800)


if __name__ == "__main__":
    unittest.main()
