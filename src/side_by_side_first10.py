#!/usr/bin/env python3
"""Склеивает два видео с первыми 10 треками для визуального сравнения."""
import cv2
import argparse
import sys
from pathlib import Path

def add_header(frame, text, color=(0, 255, 255)):
    """Добавляет заголовок в верхнюю часть кадра."""
    h, w = frame.shape[:2]
    # Полупрозрачная плашка
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 35), (0, 0, 0), cv2.FILLED)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    # Текст
    cv2.putText(frame, text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", required=True, help="Видео 1 (ByteTrack)")
    parser.add_argument("--v2", required=True, help="Видео 2 (OC-SORT)")
    parser.add_argument("--out", default="outputs/comparison_first10.mp4")
    parser.add_argument("--label1", default="ByteTrack+ReID")
    parser.add_argument("--label2", default="OC-SORT+ReID")
    args = parser.parse_args()

    # Проверка файлов
    for v in [args.v1, args.v2]:
        if not Path(v).exists():
            print(f"❌ Файл не найден: {v}")
            print("💡 Убедитесь, что сначала запустили advanced_tracking_analysis.py")
            sys.exit(1)

    cap1, cap2 = cv2.VideoCapture(args.v1), cv2.VideoCapture(args.v2)
    if not cap1.isOpened() or not cap2.isOpened():
        print("❌ Не удалось открыть видео"); sys.exit(1)

    w1, h1 = int(cap1.get(3)), int(cap1.get(4))
    w2, h2 = int(cap2.get(3)), int(cap2.get(4))
    fps = cap1.get(cv2.CAP_PROP_FPS) or 25.0

    # Приводим к одинаковой высоте
    target_h = min(h1, h2)
    out_w = int(w1 * target_h / h1) + int(w2 * target_h / h2)
    
    # Программный кодек для совместимости
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.out, fourcc, fps, (out_w, target_h))
    
    if not out.isOpened():
        print("⚠️ Пробуем MJPG..."); 
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        args.out = str(Path(args.out).with_suffix('.avi'))
        out = cv2.VideoWriter(args.out, fourcc, fps, (out_w, target_h))
        if not out.isOpened():
            print("❌ Ошибка VideoWriter"); sys.exit(1)

    print(f"🎬 Склейка: {args.out} ({out_w}x{target_h}, {fps:.1f} FPS)")
    
    cnt = 0
    while True:
        ret1, f1 = cap1.read()
        ret2, f2 = cap2.read()
        if not ret1 or not ret2:
            break
        
        # Ресайз к одинаковой высоте
        f1 = cv2.resize(f1, (int(w1 * target_h / h1), target_h))
        f2 = cv2.resize(f2, (int(w2 * target_h / h2), target_h))
        
        # Добавляем заголовки
        f1 = add_header(f1, args.label1, color=(0, 255, 255))  # Жёлтый
        f2 = add_header(f2, args.label2, color=(0, 255, 0))    # Зелёный
        
        # Горизонтальная склейка
        combined = cv2.hconcat([f1, f2])
        out.write(combined)
        
        cnt += 1
        if cnt % 100 == 0:
            print(f"  ⏳ Обработано кадров: {cnt}", end="\r")
    
    cap1.release(); cap2.release(); out.release()
    print(f"\n✅ Готово! Видео сохранено: {args.out}")

if __name__ == "__main__":
    main()