#!/usr/bin/env python3
"""Склеивает два видео по горизонтали с подписями трекеров."""
import cv2
import argparse
import sys
from pathlib import Path

def add_label(frame, text, color=(0, 255, 255)):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (15, 15), (w-15, 60), (0,0,0), cv2.FILLED)
    cv2.putText(frame, text, (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    return frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", required=True, help="Путь к видео 1")
    parser.add_argument("--v2", required=True, help="Путь к видео 2")
    parser.add_argument("--out", default="outputs/comparison_side_by_side.mp4")
    parser.add_argument("--label1", default="ByteTrack")
    parser.add_argument("--label2", default="OC-SORT")
    args = parser.parse_args()

    cap1, cap2 = cv2.VideoCapture(args.v1), cv2.VideoCapture(args.v2)
    if not cap1.isOpened() or not cap2.isOpened():
        print("❌ Не удалось открыть одно из видео"); sys.exit(1)

    w1, h1 = int(cap1.get(3)), int(cap1.get(4))
    w2, h2 = int(cap2.get(3)), int(cap2.get(4))
    fps = cap1.get(cv2.CAP_PROP_FPS) or 30.0

    target_h = min(h1, h2)
    out_w = int(w1 * target_h / h1) + int(w2 * target_h / h2)

    # ✅ Используем программный кодек mp4v (кроссплатформенный)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.out, fourcc, fps, (out_w, target_h))
    
    if not out.isOpened():
        print("⚠️ Fallback к MJPG (будет сохранено как .avi)...")
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        args.out = str(Path(args.out).with_suffix('.avi'))
        out = cv2.VideoWriter(args.out, fourcc, fps, (out_w, target_h))
        if not out.isOpened():
            print("❌ Ошибка инициализации VideoWriter. Проверьте права на запись в outputs/"); sys.exit(1)

    print(f"🎬 Склейка: {args.out} ({out_w}x{target_h}, {fps:.1f} FPS)")
    cnt = 0
    while True:
        ret1, f1 = cap1.read()
        ret2, f2 = cap2.read()
        if not ret1 or not ret2:
            break

        f1 = cv2.resize(f1, (int(w1 * target_h / h1), target_h))
        f2 = cv2.resize(f2, (int(w2 * target_h / h2), target_h))
        f1, f2 = add_label(f1, args.label1), add_label(f2, args.label2)
        out.write(cv2.hconcat([f1, f2]))
        cnt += 1
        if cnt % 100 == 0: print(f"  ⏳ Обработано кадров: {cnt}", end="\r")

    cap1.release(); cap2.release(); out.release()
    print(f"\n✅ Готово! Склейка сохранена: {args.out}")

if __name__ == "__main__":
    main()