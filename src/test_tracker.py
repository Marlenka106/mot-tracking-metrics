import argparse
import os
from ultralytics import YOLO
from pathlib import Path
from ultralytics.utils import ROOT

def main():
    parser = argparse.ArgumentParser(description="Тест ByteTrack / OC-SORT на видео")
    parser.add_argument("--video", type=str, default="videos/input.mp4", help="Путь к видео")
    parser.add_argument("--tracker", type=str, choices=["bytetrack", "ocsort", "botsort"], default="bytetrack")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="yolov8n/s/m/l/x")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности детектора")
    parser.add_argument("--gpu", type=int, default=0, help="ID GPU. -1 для CPU")
    parser.add_argument("--iou", type=float, default=0.5, help="Порог IoU для трекера")
    parser.add_argument("--imgsz", type=int, default=640, help="Размер изображения для инференса")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    device = f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu"
    
    print(f"📦 Загрузка {args.model} на {device}...")
    model = YOLO(args.model).to(device)

    print(f"🎯 Запуск {args.tracker.upper()}...")

    # Определяем путь к конфигу трекера
    tracker_name = args.tracker.lower()
    tracker_config = f"{tracker_name}.yaml"
    builtin_tracker = ROOT / "cfg" / "trackers" / tracker_config

    # Проверяем, есть ли встроенный конфиг
    if builtin_tracker.exists():
        tracker_path = str(builtin_tracker)
        print(f"📄 Используем встроенный конфиг: {tracker_path}")
    else:
        # Пытаемся найти локальный конфиг в папке configs/
        local_tracker = Path("configs") / tracker_config
        if local_tracker.exists():
            tracker_path = str(local_tracker)
            print(f"📄 Локальный конфиг найден: {tracker_path}")
        else:
            tracker_path = tracker_name
            print(f"⚠️ Конфиг не найден, передаём имя: {tracker_path}")

            
    # Запуск трекинга
    # stream=True (обязательно для видео, чтобы не переполнить RAM)
    results = model.track(
        source=args.video,
        tracker=tracker_path,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        persist=True,          # Сохраняет состояние треков между кадрами
        stream=True,           # 🔥 ВАЖНО: генератор вместо загрузки всего в память
        show=False,            # True откроет окно OpenCV (нужен дисплей)
        save=True,             # Сохранит результат в outputs/
        project="outputs",
        name=f"{args.tracker}_test",
        verbose=True
    )

     # Обработка результатов (опционально, если нужно логировать в реальном времени)
    for r in results:
        # Пример: доступ к боксам и трекам
        if r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            track_ids = r.boxes.id.cpu().numpy()
            # Здесь можно добавить сохранение в CSV или логирование
            pass

    print(f"✅ Готово! Результат: outputs/{args.tracker}_test/")

if __name__ == "__main__":
    main()
    