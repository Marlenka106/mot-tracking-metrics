#!/usr/bin/env python3
"""
Продакшен-трекинг: ReID + сглаживание gaps + фильтрация + подсчёт по линии.
"""
import subprocess
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
import os
import sys

def run_boxmot(video: str, out_dir: str, tracker: str, conf: float = 0.15):
    """Запускает boxmot с ReID и оптимизированными параметрами."""
    proj = f"prod_{tracker}"
    cmd = [
        "boxmot", "track",
        "--source", video,
        "--detector", "yolov9m.pt",
        "--reid", "osnet_x1_0.pt",      # 🔑 ReID снижает фрагментацию на 30-50%
        "--tracker", tracker,
        "--conf", str(conf),
        "--iou", "0.6",
        "--imgsz", "1280",
        "--save", "--save-txt",
        "--project", out_dir,
        "--name", proj,
        "--exist-ok"
    ]
    print(f"🚀 Запуск {tracker.upper()} с ReID...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"❌ Ошибка boxmot:\n{res.stderr[:200]}"); sys.exit(1)
    return out_dir, proj

def parse_tracks(out_dir: str, proj: str) -> pd.DataFrame:
    """Парсит .txt boxmot в DataFrame."""
    p = Path(out_dir) / proj
    txts = list(p.rglob("*.txt"))
    if not txts: print(f"❌ .txt не найден в {p}"); return pd.DataFrame()
    txt = max(txts, key=lambda f: f.stat().st_size)
    
    df = pd.read_csv(txt, header=None, usecols=[0,1,2,3,4,5,6])
    df.columns = ['frame','id','x1','y1','w','h','conf']
    df['x2'] = df['x1']+df['w']; df['y2'] = df['y1']+df['h']
    df['cx'] = (df['x1']+df['x2'])/2; df['cy'] = (df['y1']+df['y2'])/2
    return df

def smooth_gaps(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Временное сглаживание: линейная интерполяция пропущенных кадров (≤ max_gap)."""
    filled = []
    for tid, grp in df.groupby('id'):
        grp = grp.sort_values('frame').reset_index(drop=True)
        for i in range(len(grp)-1):
            f1, f2 = grp.iloc[i]['frame'], grp.iloc[i+1]['frame']
            gap = f2 - f1
            filled.append(grp.iloc[i])
            if 1 < gap <= max_gap + 1:
                for f in range(f1+1, f2):
                    t = (f - f1) / (f2 - f1)
                    filled.append({
                        'frame': f, 'id': tid,
                        'x1': grp.iloc[i]['x1'] + t*(grp.iloc[i+1]['x1']-grp.iloc[i]['x1']),
                        'y1': grp.iloc[i]['y1'] + t*(grp.iloc[i+1]['y1']-grp.iloc[i]['y1']),
                        'w':  grp.iloc[i]['w']  + t*(grp.iloc[i+1]['w']-grp.iloc[i]['w']),
                        'h':  grp.iloc[i]['h']  + t*(grp.iloc[i+1]['h']-grp.iloc[i]['h']),
                        'conf': max(grp.iloc[i]['conf'], grp.iloc[i+1]['conf']),
                        'x2': 0, 'y2': 0, 'cx': 0, 'cy': 0, 'interpolated': True
                    })
        filled.append(grp.iloc[-1])
    out_df = pd.DataFrame(filled)
    out_df['x2'] = out_df['x1']+out_df['w']; out_df['y2'] = out_df['y1']+out_df['h']
    out_df['cx'] = (out_df['x1']+out_df['x2'])/2; out_df['cy'] = (out_df['y1']+out_df['y2'])/2
    return out_df

def filter_tracks(df: pd.DataFrame, min_dur_sec: float = 2.0, min_cov: float = 0.65, fps: float = 30.0):
    """Пост-фильтрация: отсекает мелькающие шумы и фрагментированные хвосты."""
    stats = df.groupby('id').agg(
        f_min=('frame','min'), f_max=('frame','max'), det_count=('frame','count')
    )
    stats['dur'] = (stats['f_max'] - stats['f_min'] + 1) / fps
    stats['cov'] = stats['det_count'] / (stats['f_max'] - stats['f_min'] + 1)
    
    valid_ids = stats[(stats['dur'] >= min_dur_sec) & (stats['cov'] >= min_cov)].index
    print(f"🔍 Фильтр: {len(stats)} треков → {len(valid_ids)} валидных (dur≥{min_dur_sec}s, cov≥{min_cov:.0%})")
    return df[df['id'].isin(valid_ids)], valid_ids

def count_crossings(df: pd.DataFrame, p1: tuple, p2: tuple, fps: float):
    """Подсчёт пересечений линии. p1=(x1,y1), p2=(x2,y2)."""
    crossings = {'dir_A': 0, 'dir_B': 0}
    for tid, grp in df.groupby('id'):
        grp = grp.sort_values('frame')
        if len(grp) < 2: continue
        # Вектор линии
        dx, dy = p2[0]-p1[0], p2[1]-p1[1]
        prev_cx, prev_cy = grp.iloc[0]['cx'], grp.iloc[0]['cy']
        prev_val = dx*(prev_cy-p1[1]) - dy*(prev_cx-p1[0])
        
        for _, row in grp.iloc[1:].iterrows():
            cx, cy = row['cx'], row['cy']
            curr_val = dx*(cy-p1[1]) - dy*(cx-p1[0])
            if curr_val * prev_val < 0:  # Знак изменился → пересечение
                if curr_val > prev_val: crossings['dir_A'] += 1
                else: crossings['dir_B'] += 1
            prev_val = curr_val if curr_val != 0 else prev_val
    return crossings

def main():
    video = "videos/airport.mp4"
    out_dir = "outputs"
    if not os.path.exists(video): print("❌ Видео не найдено"); return
    os.makedirs(out_dir, exist_ok=True)

    # 📐 ВАЖНО: Координаты линии входа/выхода (получите через src/calibrate_line.py)
    LINE_P1 = (100, 500)   # (x1, y1)
    LINE_P2 = (1800, 500)  # (x2, y2)

    cap = cv2.VideoCapture(video)
    fps = max(cap.get(cv2.CAP_PROP_FPS), 1.0)
    cap.release()

    results = {}
    for tracker in ["bytetrack", "ocsort"]:
        print(f"\n{'='*40} {tracker.upper()} {'='*40}")
        od, proj = run_boxmot(video, out_dir, tracker)
        df = parse_tracks(od, proj)
        if df.empty: continue
        
        df_smooth = smooth_gaps(df, max_gap=3)
        df_clean, valid_ids = filter_tracks(df_smooth, min_dur_sec=2.0, min_cov=0.65, fps=fps)
        cross = count_crossings(df_clean, LINE_P1, LINE_P2, fps)
        
        results[tracker] = {
            'total_ids': df['id'].nunique(),
            'valid_ids': len(valid_ids),
            'dir_A': cross['dir_A'],
            'dir_B': cross['dir_B'],
            'total_crossings': cross['dir_A'] + cross['dir_B']
        }
        print(f"📊 Итог: Валидных ID: {len(valid_ids)} | Пересечений: {cross['dir_A']} / {cross['dir_B']}")
        df_clean.to_csv(f"{out_dir}/{tracker}_clean.csv", index=False)

    # 📈 Сводка
    print("\n" + "="*60)
    print("🏆 ПРОДАКШЕН-СРАВНЕНИЕ")
    print("="*60)
    for t, m in results.items():
        print(f"{t:>10} | Валидных ID: {m['valid_ids']:>3} | Пересечений: {m['total_crossings']:>3} "
              f"({m['dir_A']} / {m['dir_B']})")

if __name__ == "__main__":
    main()