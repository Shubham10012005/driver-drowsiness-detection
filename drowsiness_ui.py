"""
Driver Drowsiness Detection System (Mediapipe Version)
------------------------------------------------------
✅ Tracks eyes using Mediapipe
✅ Plays alarm sound when drowsy
✅ Logs events
✅ Works directly from main folder (no cd src)
"""

import importlib, subprocess, sys, os

# --- AUTO-INSTALL REQUIRED MODULES ---
modules = {
    "cv2": "opencv-python",
    "mediapipe": "mediapipe",
    "numpy": "numpy",
    "PIL": "pillow",
    "pygame": "pygame",
}
for mod, pkg in modules.items():
    try:
        importlib.import_module(mod)
    except ImportError:
        print(f"[INFO] Installing missing package: {pkg}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

# --- IMPORTS AFTER INSTALL ---
import cv2
import mediapipe as mp
import numpy as np
from math import hypot
from PIL import Image, ImageTk
import pygame
import threading
import tkinter as tk
from tkinter import Label, Button, Frame
from datetime import datetime
import csv

# --- CONFIG ---
EAR_THRESHOLD = 0.22         # adjust if needed
EAR_CONSEC_FRAMES = 18
ALARM_PATH = os.path.join("assets", "alarm.wav")
LOG_PATH = os.path.join("logs", "events.csv")
os.makedirs("logs", exist_ok=True)

# --- FUNCTIONS ---
def play_alarm(path):
    """Play alarm sound asynchronously"""
    def _play():
        try:
            pygame.mixer.init()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.wait(100)
        except Exception as e:
            print("Alarm error:", e)
    threading.Thread(target=_play, daemon=True).start()

def log_event(ear, status):
    """Append event to CSV log"""
    header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(["timestamp", "ear", "status"])
        w.writerow([datetime.now().isoformat(), f"{ear:.3f}", status])

# --- MEDIAPIPE FACE MESH CONFIG ---
mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144, 159, 145]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380, 386, 374]

def dist(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])

def eye_aspect_ratio(eye_pts):
    """Compute Eye Aspect Ratio (EAR)"""
    A = dist(eye_pts[1], eye_pts[5])
    B = dist(eye_pts[2], eye_pts[4])
    C = dist(eye_pts[0], eye_pts[3])
    return (A + B) / (2.0 * C) if C != 0 else 0.0

# --- MAIN APP CLASS ---
class DrowsinessApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Driver Drowsiness Detection System")
        self.window.geometry("1000x700")
        self.window.config(bg="#0f172a")

        self.title = Label(window, text="🚗 Driver Drowsiness Detection System",
                           font=("Segoe UI", 22, "bold"), fg="white", bg="#0f172a")
        self.title.pack(pady=15)

        self.video_label = Label(window, bg="#1e293b")
        self.video_label.pack(pady=20)

        self.status_label = Label(window, text="Status: -", font=("Segoe UI", 16),
                                  fg="white", bg="#0f172a")
        self.status_label.pack(pady=5)

        self.ear_label = Label(window, text="EAR: 0.00", font=("Segoe UI", 14),
                               fg="lightgray", bg="#0f172a")
        self.ear_label.pack(pady=5)

        # Buttons
        self.btn_frame = Frame(window, bg="#0f172a")
        self.btn_frame.pack(pady=15)

        Button(self.btn_frame, text="▶ Start", bg="#10b981", fg="white",
               font=("Segoe UI", 12, "bold"), width=15, command=self.start).grid(row=0, column=0, padx=10)
        Button(self.btn_frame, text="⏹ Stop", bg="#ef4444", fg="white",
               font=("Segoe UI", 12, "bold"), width=15, command=self.stop).grid(row=0, column=1, padx=10)
        Button(self.btn_frame, text="🔊 Test Alarm", bg="#3b82f6", fg="white",
               font=("Segoe UI", 12, "bold"), width=15,
               command=lambda: play_alarm(ALARM_PATH)).grid(row=0, column=2, padx=10)

        # Initialize core variables
        self.cap = None
        self.running = False
        self.counter = 0
        self.alarm_on = False
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,  # important for accurate eyes
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    # --- Start webcam ---
    def start(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            self.cap.set(3, 640)
            self.cap.set(4, 480)
            self.running = True
            self.update_frame()

    # --- Stop webcam ---
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.video_label.config(image='')

    # --- Frame update (detection loop) ---
    def update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.rotate(frame, cv2.ROTATE_180)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        ear = 0.0
        if results.multi_face_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in results.multi_face_landmarks[0].landmark]
            left_eye = [pts[i] for i in LEFT_EYE_IDX]
            right_eye = [pts[i] for i in RIGHT_EYE_IDX]
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0

            # Draw yellow dots around eyes
            for (x, y) in left_eye + right_eye:
                cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)

            # EAR logic
            if ear < EAR_THRESHOLD:
                self.counter += 1
                if self.counter >= EAR_CONSEC_FRAMES:
                    self.status_label.config(text="Status: Drowsy 😴", fg="#f87171")
                    if not self.alarm_on:
                        self.alarm_on = True
                        play_alarm(ALARM_PATH)
                        log_event(ear, "Drowsy")
            else:
                if self.alarm_on:
                    log_event(ear, "Awake")
                self.alarm_on = False
                self.counter = 0
                self.status_label.config(text="Status: Awake 😃", fg="#34d399")

        self.ear_label.config(text=f"EAR: {ear:.2f}")

        # Convert frame to Tkinter-compatible format
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((720, 480))
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        # Refresh frame every 20 ms
        self.window.after(20, self.update_frame)

# --- MAIN LOOP ---
if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessApp(root)
    root.mainloop()



    