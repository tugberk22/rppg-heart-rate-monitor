"""Başlangıç ekranı: kullanıcı adı girişi ve ayarlar (Tkinter)."""

import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

SETTINGS_PATH = Path.home() / ".rppg_settings.json"

DEFAULT_SETTINGS = {
    "user_name": "",
    "mode": "camera",  # camera | demo
    "camera_index": 0,
    "demo_bpm": 72,
    "demo_duration": 20,
    "voice_alert": True,   # kritik nabızda erkek sesiyle uyarı
    "alert_low": 50,       # bu değerin altı kritik düşük
    "alert_high": 120,     # bu değerin üstü kritik yüksek
}

BG = "#0f172a"
CARD = "#1e293b"
ACCENT = "#ef4444"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"


def load_settings() -> dict:
    data = dict(DEFAULT_SETTINGS)
    try:
        data.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return data


def save_settings(data: dict) -> None:
    try:
        SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


class LauncherApp:
    """Kullanıcı adını alır, ayarları gösterir ve seçimi döndürür."""

    def __init__(self) -> None:
        self.settings = load_settings()
        self.result = None

        self.root = tk.Tk()
        self.root.title("Temassız Nabız Ölçer")
        self.root.configure(bg=BG)
        self.root.minsize(400, 0)
        self.root.resizable(False, False)

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TLabel", background=CARD, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("TRadiobutton", background=CARD, foreground=TEXT, font=("Segoe UI", 10))
        style.map("TRadiobutton", background=[("active", CARD)])
        style.configure("Accent.TButton", background=ACCENT, foreground="white",
                        font=("Segoe UI", 11, "bold"), borderwidth=0, padding=10)
        style.map("Accent.TButton", background=[("active", "#dc2626")])
        style.configure("Ghost.TButton", background=CARD, foreground=TEXT,
                        font=("Segoe UI", 10), borderwidth=0, padding=8)
        style.map("Ghost.TButton", background=[("active", "#334155")])

        self.frame = tk.Frame(self.root, bg=BG)
        self.frame.pack(fill="both", expand=True, pady=(0, 24))
        self.show_login()

    # ---------- Ekranlar ----------
    def _clear(self) -> None:
        for child in self.frame.winfo_children():
            child.destroy()

    def _header(self, subtitle: str) -> None:
        tk.Label(self.frame, text="❤", fg=ACCENT, bg=BG, font=("Segoe UI", 36)).pack(pady=(24, 0))
        tk.Label(self.frame, text="Temassız Nabız Ölçer", fg=TEXT, bg=BG,
                 font=("Segoe UI", 18, "bold")).pack()
        tk.Label(self.frame, text=subtitle, fg=MUTED, bg=BG, font=("Segoe UI", 10)).pack(pady=(2, 16))

    def show_login(self) -> None:
        self._clear()
        self._header("Web kameranızla nabzınızı ölçün")

        card = tk.Frame(self.frame, bg=CARD, padx=20, pady=18)
        card.pack(padx=28, fill="x")
        ttk.Label(card, text="Kullanıcı adı").pack(anchor="w")
        self.name_var = tk.StringVar(value=self.settings.get("user_name", ""))
        entry = tk.Entry(card, textvariable=self.name_var, font=("Segoe UI", 12), bg="#0b1220",
                         fg=TEXT, insertbackground=TEXT, relief="flat")
        entry.pack(fill="x", pady=(6, 14), ipady=6)
        entry.focus_set()
        entry.bind("<Return>", lambda _e: self.start())

        mode_text = "Canlı kamera" if self.settings["mode"] == "camera" else \
            f"Demo ({self.settings['demo_bpm']} BPM)"
        self.mode_info = ttk.Label(card, text=f"Mod: {mode_text}", foreground=MUTED)
        self.mode_info.pack(anchor="w")

        ttk.Button(self.frame, text="Ölçümü Başlat", style="Accent.TButton",
                   command=self.start).pack(padx=28, pady=(18, 6), fill="x")
        ttk.Button(self.frame, text="⚙  Ayarlar", style="Ghost.TButton",
                   command=self.show_settings).pack(padx=28, fill="x")

    def show_settings(self) -> None:
        self.settings["user_name"] = self.name_var.get().strip()
        self._clear()
        self._header("Ayarlar")

        card = tk.Frame(self.frame, bg=CARD, padx=20, pady=16)
        card.pack(padx=28, fill="x")

        ttk.Label(card, text="Ölçüm modu").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value=self.settings["mode"])
        ttk.Radiobutton(card, text="Canlı kamera", value="camera",
                        variable=self.mode_var).grid(row=1, column=0, sticky="w")
        ttk.Radiobutton(card, text="Demo (kamerasız)", value="demo",
                        variable=self.mode_var).grid(row=1, column=1, sticky="w")

        self.cam_var = tk.IntVar(value=self.settings["camera_index"])
        self.bpm_var = tk.IntVar(value=self.settings["demo_bpm"])
        self.dur_var = tk.IntVar(value=self.settings["demo_duration"])
        self.low_var = tk.IntVar(value=self.settings["alert_low"])
        self.high_var = tk.IntVar(value=self.settings["alert_high"])
        rows = [("Kamera no", self.cam_var, 0, 5),
                ("Demo nabzı (BPM)", self.bpm_var, 40, 180),
                ("Demo süresi (sn)", self.dur_var, 10, 120),
                ("Kritik düşük nabız", self.low_var, 35, 70),
                ("Kritik yüksek nabız", self.high_var, 90, 200)]
        for i, (label, var, lo, hi) in enumerate(rows, start=2):
            ttk.Label(card, text=label).grid(row=i, column=0, sticky="w", pady=(10, 0))
            tk.Spinbox(card, from_=lo, to=hi, textvariable=var, width=8, font=("Segoe UI", 10),
                       bg="#0b1220", fg=TEXT, buttonbackground=CARD, relief="flat",
                       insertbackground=TEXT).grid(row=i, column=1, sticky="w", pady=(10, 0))

        self.voice_var = tk.BooleanVar(value=bool(self.settings["voice_alert"]))
        tk.Checkbutton(card, text="Kritik nabızda sesli uyarı (erkek sesi)", variable=self.voice_var,
                       bg=CARD, fg=TEXT, selectcolor="#0b1220", activebackground=CARD,
                       activeforeground=TEXT, font=("Segoe UI", 10)).grid(
            row=len(rows) + 2, column=0, columnspan=2, sticky="w", pady=(12, 0))

        ttk.Button(card, text="🔊  Sesi test et", style="Ghost.TButton",
                   command=self.test_voice).grid(row=len(rows) + 3, column=0, columnspan=2,
                                                 sticky="we", pady=(10, 0))

        ttk.Button(self.frame, text="Kaydet", style="Accent.TButton",
                   command=self.save_and_back).pack(padx=28, pady=(18, 0), fill="x")

    def test_voice(self) -> None:
        """Kritik nabız uyarısının sesini bir kez çalar (hoparlör kontrolü)."""
        from src.alerts import SOUNDS_DIR, speak

        clip = SOUNDS_DIR / "nabiz_yuksek.mp3"
        speak(
            "Dikkat! Nabzınız çok yüksek.",
            "Warning! Your heart rate is high.",
            clip if clip.exists() else None,
        )

    # ---------- Eylemler ----------
    def save_and_back(self) -> None:
        try:
            self.settings.update(
                mode=self.mode_var.get(),
                camera_index=int(self.cam_var.get()),
                demo_bpm=int(self.bpm_var.get()),
                demo_duration=int(self.dur_var.get()),
                alert_low=int(self.low_var.get()),
                alert_high=int(self.high_var.get()),
                voice_alert=bool(self.voice_var.get()),
            )
        except (tk.TclError, ValueError):
            messagebox.showerror("Hata", "Lütfen ayarlara geçerli sayılar girin.")
            return
        save_settings(self.settings)
        self.show_login()

    def start(self) -> None:
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Kullanıcı adı", "Lütfen bir kullanıcı adı girin.")
            return
        self.settings["user_name"] = name
        save_settings(self.settings)
        self.result = dict(self.settings)
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return self.result


def run_launcher():
    """Başlangıç ekranını gösterir; kullanıcı başlatırsa ayar sözlüğünü döndürür."""
    return LauncherApp().run()
