#!/usr/bin/env python3
"""
Анализ первых 10 уникальных ID:
- Время пребывания в кадре
- Стабильность трека (пропуски, скачки)
- Проверка соответствия количества ID реальному числу людей
"""
import cv2
import pandas as pd
from pathlib import Path
import os
import itertools

def get_video_meta(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = max(cap.get(cv2.CAP_PROP_FPS), 1.0)
    cap.release()
    return fps

def find_txt(project_dir: str) -> str:
    p = Path(project_dir)
    if not p.exists(): return None
    txts = list(p.rglob("*.txt"))
    return str(max(txts, key=lambda f: f.stat().st_size)) if txts else None

def analyze_first_10(txt_path: str, video_path: str, tracker: str, fps: float):
    if not txt_path or not os.path.exists(txt_path):
        return pd.DataFrame(), {}
    
    df = pd.read_csv(txt_path, header=None, usecols=[0,1,2,3,4,5,6])
    df.columns = ['frame','id','x1','y1','w','h','conf']
    df['x2'] = df['x1']+df['w']; df['y2'] = df['y1']+df['h']
    df['cx'] = (df['x1']+df['x2'])/2; df['cy'] = (df['y1']+df['y2'])/2

    # Сортируем по первому появлению
    first_appearance = df.groupby('id')['frame'].min().sort_values()
    first_10_ids = first_appearance.index[:10]

    results = []
    for tid in first_10_ids:
        t_df = df[df['id']==tid].sort_values('frame')
        duration_f = t_df['frame'].iloc[-1] - t_df['frame'].iloc[0] + 1
        duration_s = duration_f / fps
        gaps = int(t_df['frame'].diff().gt(1).sum())
        jumps = int(((t_df['cx'].diff().abs()>150)|(t_df['cy'].diff().abs()>150)).sum())
        coverage = len(t_df)/duration_f*100

        stability = "✅ Стабильный"
        if gaps>5 or jumps>3: stability = "⚠️ Фрагментирован"
        if coverage < 60: stability = "❌ Нестабильный"

        results.append({
            'tracker': tracker, 'track_id': int(tid),
            'first_frame': int(t_df['frame'].iloc[0]),
            'last_frame': int(t_df['frame'].iloc[-1]),
            'duration_sec': round(duration_s, 2),
            'coverage_%': round(coverage, 1),
            'gaps': gaps, 'jumps': jumps,
            'stability': stability
        })

    # 📊 Сценарная метрика: ID vs Люди
    max_active = df.groupby('frame')['id'].nunique().max()
    total_ids = df['id'].nunique()
    fragmentation_ratio = total_ids / max_active if max_active else 0
    scene_meta = {
        'tracker': tracker,
        'max_simultaneous_ids': int(max_active),
        'total_unique_ids': int(total_ids),
        'fragmentation_ratio': round(fragmentation_ratio, 2),
        'id_people_match': "✅ Да" if fragmentation_ratio < 1.3 else "❌ Нет (фрагментация)"
    }

    return pd.DataFrame(results), scene_meta

def main():
    video = "videos/airport.mp4"
    out_dir = "outputs"
    fps = get_video_meta(video)
    
    all_ids = []
    all_scenes = []
    
    for tracker in ["bytetrack", "ocsort"]:
        txt = find_txt(f"{out_dir}/airport_{tracker}")
        ids_df, scene_meta = analyze_first_10(txt, video, tracker, fps)
        if ids_df.empty:
            print(f"⚠️ Данные для {tracker} не найдены"); continue
        all_ids.append(ids_df)
        all_scenes.append(scene_meta)
        print(f"\n📋 {tracker.upper()} (первые 10 ID):")
        print(ids_df.to_string(index=False))
        
    if all_scenes:
        print("\n" + "="*70)
        print("🔍 СРАВНЕНИЕ: СООТВЕТСТВИЕ ID РЕАЛЬНОМУ ЧИСЛУ ЛЮДЕЙ")
        print("="*70)
        for s in all_scenes:
            print(f"{s['tracker']:>10} | Макс. людей в кадре: {s['max_simultaneous_ids']:>3} | "
                  f"Всего ID: {s['total_unique_ids']:>4} | Фрагментация: {s['fragmentation_ratio']:.2f}x | "
                  f"Совпадение: {s['id_people_match']}")
        
        # Сохранение
        pd.concat(all_ids).to_csv(f"{out_dir}/airport_first_10_ids.csv", index=False)
        pd.DataFrame(all_scenes).to_csv(f"{out_dir}/airport_scene_summary.csv", index=False)
        print(f"\n💾 Отчёты сохранены в {out_dir}/")

if __name__ == "__main__":
    main()