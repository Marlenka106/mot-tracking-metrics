#!/usr/bin/env python3
"""
metrics_calculator.py: Универсальный калькулятор 5 ключевых метрик.
✅ Работает с любым трекером, любым видео, любым форматом MOT
✅ Не требует Ground Truth
✅ Возвращает JSON + CSV + человекочитаемый отчёт
✅ Легко встраивается в любой пайплайн
"""
import pandas as pd
import numpy as np
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

def load_mot_txt(txt_path: str) -> pd.DataFrame:
    """Загружает MOT-формат: frame,id,x1,y1,w,h,conf,..."""
    df = pd.read_csv(txt_path, header=None, usecols=[0,1,2,3,4,5,6])
    df.columns = ['frame', 'id', 'x1', 'y1', 'w', 'h', 'conf']
    df['x2'] = df['x1'] + df['w']
    df['y2'] = df['y1'] + df['h']
    return df

def calc_frag_ratio(df: pd.DataFrame) -> float:
    total_ids = df['id'].nunique()
    max_simul = df.groupby('frame')['id'].nunique().max()
    return round(total_ids / max(1, max_simul), 3)

def calc_track_durations(df: pd.DataFrame, fps: float) -> Dict[str, float]:
    stats = df.groupby('id').agg(first_frame=('frame','min'), last_frame=('frame','max'))
    durations = (stats['last_frame'] - stats['first_frame'] + 1) / fps
    return {
        'avg_track_duration_sec': round(durations.mean(), 2),
        'median_track_duration_sec': round(durations.median(), 2)
    }

def calc_id_switches_proxy(df: pd.DataFrame, iou_thresh: float = 0.5, gap_thresh: int = 3) -> int:
    switches = 0
    tracks = {tid: grp for tid, grp in df.groupby('id')}
    
    for tid_a, track_a in tracks.items():
        last_a = track_a.iloc[-1]
        end_frame = last_a['frame']
        bbox_a = np.array([last_a['x1'], last_a['y1'], last_a['x2'], last_a['y2']])
        
        for tid_b, track_b in tracks.items():
            if tid_a == tid_b: continue
            first_b = track_b.iloc[0]
            start_frame = first_b['frame']
            if not (0 < start_frame - end_frame <= gap_thresh): continue
            
            bbox_b = np.array([first_b['x1'], first_b['y1'], first_b['x2'], first_b['y2']])
            inter = np.maximum(0, np.minimum(bbox_a[2:], bbox_b[2:]) - np.maximum(bbox_a[:2], bbox_b[:2]))
            inter_area = inter[0] * inter[1]
            area_a = (bbox_a[2]-bbox_a[0]) * (bbox_a[3]-bbox_a[1])
            area_b = (bbox_b[2]-bbox_b[0]) * (bbox_b[3]-bbox_b[1])
            iou = inter_area / max(1, area_a + area_b - inter_area)
            if iou > iou_thresh:
                switches += 1
    return switches

def calc_detection_coverage(df: pd.DataFrame) -> float:
    total_det = len(df)
    stats = df.groupby('id').agg(first_frame=('frame','min'), last_frame=('frame','max'))
    ideal = (stats['last_frame'] - stats['first_frame'] + 1).sum()
    return round(total_det / max(1, ideal), 3)

def get_video_fps(video_path: str) -> float:
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return max(fps, 1.0)

def calculate_all_metrics(txt_path: str, video_path: Optional[str] = None, 
                         iou_thresh: float = 0.5, gap_thresh: int = 3) -> Dict:
    """Главная функция: считает все 5 метрик и возвращает словарь."""
    df = load_mot_txt(txt_path)
    fps = get_video_fps(video_path) if video_path else 25.0
    
    return {
        'frag_ratio': calc_frag_ratio(df),
        **calc_track_durations(df, fps),
        'id_switches_proxy': calc_id_switches_proxy(df, iou_thresh, gap_thresh),
        'detection_coverage': calc_detection_coverage(df),
        'total_unique_ids': int(df['id'].nunique()),
        'total_detections': int(len(df)),
        'max_simultaneous': int(df.groupby('frame')['id'].nunique().max()),
        'video_fps': round(fps, 2)
    }

def format_report(metrics: Dict, tracker_name: str = "Unknown") -> str:
    """Формирует человекочитаемый отчёт."""
    frag = metrics['frag_ratio']
    if frag <= 1.5: frag_emoji, frag_txt = "✅", "Отлично"
    elif frag <= 2.5: frag_emoji, frag_txt = "⚠️", "Норма"
    else: frag_emoji, frag_txt = "❌", "Высокая"
    
    cov = metrics['detection_coverage']
    if cov >= 0.9: cov_emoji = "✅"
    elif cov >= 0.7: cov_emoji = "⚠️"
    else: cov_emoji = "❌"
    
    return f"""
📊 ОТЧЁТ: {tracker_name}
{'='*50}
🔄 Фрагментация:      {frag:.3f} {frag_emoji} ({frag_txt})
⏱️  Ср. время трека:   {metrics['avg_track_duration_sec']:.2f} сек
📏 Медиана времени:   {metrics['median_track_duration_sec']:.2f} сек
🔀 ID switches (эвр.): {metrics['id_switches_proxy']}
📡 Покрытие детекций: {cov:.3f} {cov_emoji}
{'-'*50}
📈 Доп. статистика:
   • Уникальных ID: {metrics['total_unique_ids']}
   • Всего детектов: {metrics['total_detections']}
   • Макс. в кадре: {metrics['max_simultaneous']}
   • FPS видео: {metrics['video_fps']}
"""

def main():
    parser = argparse.ArgumentParser(description="Калькулятор метрик трекеров (без GT)")
    parser.add_argument("--input_txt", required=True, help="Путь к tracks.txt в MOT-формате")
    parser.add_argument("--video", help="Путь к видео (для определения FPS)")
    parser.add_argument("--tracker", default="Unknown", help="Название трекера для отчёта")
    parser.add_argument("--output_json", help="Сохранить метрики в JSON")
    parser.add_argument("--output_csv", help="Сохранить метрики в CSV")
    parser.add_argument("--iou_thresh", type=float, default=0.5, help="Порог IoU для ID-switch эвристики")
    parser.add_argument("--gap_thresh", type=int, default=3, help="Макс. разрыв в кадрах для ID-switch")
    args = parser.parse_args()
    
    if not Path(args.input_txt).exists():
        print(f"❌ Файл не найден: {args.input_txt}", file=sys.stderr)
        sys.exit(1)
    
    metrics = calculate_all_metrics(args.input_txt, args.video, args.iou_thresh, args.gap_thresh)
    
    # Вывод отчёта
    print(format_report(metrics, args.tracker))
    
    # Сохранение
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"💾 JSON: {args.output_json}")
    if args.output_csv:
        pd.DataFrame([metrics]).to_csv(args.output_csv, index=False)
        print(f"💾 CSV: {args.output_csv}")

if __name__ == "__main__":
    main()