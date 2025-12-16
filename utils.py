# utils.py
import threading
import pygame
import os
import time
from collections import deque
import csv
from datetime import datetime

def play_alarm(path):
    # plays alarm in background (non-blocking)
    def _play():
        try:
            pygame.mixer.init()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            # let it play for a while; do not block main thread
            while pygame.mixer.music.get_busy():
                pygame.time.wait(100)
        except Exception as e:
            print("Alarm error:", e)
    t = threading.Thread(target=_play, daemon=True)
    t.start()

# simple event logger
def log_event(csv_path, ear, status):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(["timestamp", "ear", "status"])
        writer.writerow([datetime.now().isoformat(), f"{ear:.3f}", status])
