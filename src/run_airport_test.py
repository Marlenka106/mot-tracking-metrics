#!/usr/bin/env python3
"""Запуск ByteTrack и OC-SORT на airport.mp4 с оптимизированными параметрами."""
import subprocess
import os
from pathlib import Path

VIDEO = "videos/airport.mp4"
DETECTOR = "yolov9m.pt"
OUT_DIR = "outputs"

def run_tracker(tracker: str):
    proj = f"airport_{tracker}"
    cmd = [
        "boxmot", "track",
        "--source", VIDEO,
        "--detector", DETECTOR,
        "--tracker", tracker,
        "--conf", "0.15",
        "--iou", "0.6",
        "--imgsz", "1280",
        "--save", "--save-txt",
        "--project", OUT_DIR,
        "--name", proj,
        "--exist-ok"
    ]
    print(f"🚀 Запуск {tracker.upper()}...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Ошибка {tracker}:\n{result.stderr[:300]}")
    else:
        print(f"✅ {tracker} завершён")

if __name__ == "__main__":
    if not os.path.exists(VIDEO):
        print(f"❌ Видео не найдено: {VIDEO}"); exit(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    for t in ["bytetrack", "ocsort"]:
        run_tracker(t)