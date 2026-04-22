#!/usr/bin/env python3
"""
Сравнение ByteTrack vs OC-SORT с корректным парсингом и опциональной YOLO-визуализацией.
"""
import argparse
import os
import subprocess
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from ultralytics.utils.plotting import Annotator, colors

def parse_mot_txt(txt_path: str) -> pd.DataFrame:
    """Парсит MOT-файл с 9 колонками: frame,id,x1,y1,w,h,conf,cls,-1"""
    if not txt_path or not os.path.exists(txt_path):
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(txt_path, header=None, usecols=[0,1,2,3,4,5,6])
        df.columns = ['frame_id', 'track_id', 'x1', 'y1', 'w', 'h', 'conf']
        df['x2'] = df['x1'] + df['w']
        df['y2'] = df['y1'] + df['h']
        return df
    except Exception as e:
        print(f"⚠️ Ошибка парсинга {txt_path}: {e}")
        return pd.DataFrame()

def compute_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {'unique_tracks': 0, 'avg_track_length': 0.0, 'id_switches': 0, 
                'total_detections': 0, 'avg_conf': 0.0, 'frames_covered': 0}
    
    metrics = {}
    metrics['unique_tracks'] = df['track_id'].nunique()
    metrics['avg_track_length'] = round(df.groupby('track_id')['frame_id'].nunique().mean(), 2)
    metrics['total_detections'] = len(df)
    metrics['avg_conf'] = round(df['conf'].mean(), 3)
    metrics['frames_covered'] = df['frame_id'].nunique()
    
    # Эвристика ID switches
    switches = 0
    for _, grp in df.groupby('track_id'):
        grp = grp.sort_values('frame_id')
        if len(grp) < 2: continue
        grp = grp.copy()
        grp['cx'] = (grp['x1'] + grp['x2']) / 2
        grp['cy'] = (grp['y1'] + grp['y2']) / 2
        jumps = ((grp['cx'].diff().abs() > 100) | (grp['cy'].diff().abs() > 100)).sum()
        switches += jumps
    metrics['id_switches'] = int(switches)
    return metrics

def run_tracker(tracker: str, video: str, out_dir: str, conf: float) -> str:
    proj_name = f"{tracker}_eval"
    cmd = [
        "boxmot", "track",
        "--source", video,
        "--detector", "yolov9m.pt",
        "--tracker", tracker,
        "--conf", str(conf),
        "--save", "--save-txt",
        "--project", out_dir,
        "--name", proj_name,
        "--exist-ok"
    ]
    print(f"🔄 {tracker.upper()}: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, capture_output=True)
    
    # Ищем TXT в стандартных локациях boxmot
    stems = [Path(video).stem]
    for stem in stems:
        for pattern in [
            f"track_results/{stem}.txt",
            f"labels/{stem}.txt",
            f"{stem}.txt"
        ]:
            p = Path(out_dir) / proj_name / pattern
            if p.exists():
                return str(p)
    return None

def render_yolo_style(video_path: str, txt_path: str, out_path: str):
    """Перерисовывает видео в стиле YOLO для честного сравнения."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    
    df = parse_mot_txt(txt_path)
    if df.empty:
        cap.release(); out.release(); return
        
    frame_data = df.groupby('frame_id')
    frame_num = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_num += 1
        annotator = Annotator(frame, line_width=2, pil=True)
        
        if frame_num in frame_data.groups:
            group = frame_data.get_group(frame_num)
            for _, row in group.iterrows():
                box = [row['x1'], row['y1'], row['x2'], row['y2']]
                track_id = int(row['track_id'])
                conf = float(row['conf'])
                color = colors(track_id, True)
                label = f"ID {track_id} {conf:.2f}"
                annotator.box_label(box, label, color=color)
        out.write(annotator.result())
        
    cap.release(); out.release()
    print(f"🎨 YOLO-стиль сохранён: {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="videos/input.mp4")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--render-yolo", action="store_true", help="Перерисовать видео в стиле YOLO")
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"❌ Видео не найдено: {args.video}"); return
    os.makedirs(args.output, exist_ok=True)
    
    results = []
    for tracker in ["bytetrack", "ocsort"]:
        print(f"\n--- {tracker.upper()} ---")
        txt = run_tracker(tracker, args.video, args.output, args.conf)
        if txt:
            df = parse_mot_txt(txt)
            m = compute_metrics(df)
            if args.render_yolo:
                render_yolo_style(args.video, txt, f"{args.output}/{tracker}_yolo_style.mp4")
        else:
            print(f"❌ TXT не найден для {tracker}")
            m = compute_metrics(pd.DataFrame())
        results.append({"tracker": tracker, **m})
        
    # 📊 Таблица
    df_res = pd.DataFrame(results)
    print("\n" + "="*70)
    print("📊 СРАВНЕНИЕ")
    print("="*70)
    print(df_res.to_string(index=False))
    df_res.to_csv(f"{args.output}/comparison.csv", index=False)
    print(f"💾 Отчёт: {args.output}/comparison.csv")

if __name__ == "__main__":
    main()