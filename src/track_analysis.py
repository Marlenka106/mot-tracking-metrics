#!/usr/bin/env python3
"""
Анализ треков: время пребывания, разрывы ID, стабильность, сравнение с "реальным числом людей".
Парсит .txt файлы boxmot и экспортирует отчёт в CSV.
"""
import argparse
import pandas as pd
import cv2
from pathlib import Path
import os

def find_latest_txt(dir_path: str) -> str:
    p = Path(dir_path)
    if not p.exists(): return None
    txts = list(p.rglob("*.txt"))
    return str(max(txts, key=lambda f: f.stat().st_size)) if txts else None

def analyze_tracker(txt_path: str, video_path: str, tracker_name: str) -> pd.DataFrame:
    if not txt_path or not os.path.exists(txt_path):
        return pd.DataFrame()

    df = pd.read_csv(txt_path, header=None, usecols=[0,1,2,3,4,5,6])
    df.columns = ['frame_id', 'track_id', 'x1', 'y1', 'w', 'h', 'conf']
    df['x2'] = df['x1'] + df['w']; df['y2'] = df['y1'] + df['h']

    cap = cv2.VideoCapture(video_path)
    fps = max(cap.get(cv2.CAP_PROP_FPS), 1.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    stats = []
    for tid, grp in df.groupby('track_id'):
        grp = grp.sort_values('frame_id')
        first_f, last_f = grp['frame_id'].iloc[0], grp['frame_id'].iloc[-1]
        duration_f = last_f - first_f + 1
        duration_s = duration_f / fps
        gaps = int(grp['frame_id'].diff().gt(1).sum())  # Количество пропущенных кадров в треке
        completeness = round(duration_f / (gaps + duration_f) * 100, 1) if (gaps + duration_f) > 0 else 0

        stats.append({
            'tracker': tracker_name, 'track_id': int(tid),
            'first_frame': int(first_f), 'last_frame': int(last_f),
            'duration_sec': round(duration_s, 2), 'duration_frames': int(duration_f),
            'frame_gaps': gaps, 'completeness_%': completeness,
            'avg_conf': round(grp['conf'].mean(), 3), 'detections': len(grp)
        })
    return pd.DataFrame(stats), {"fps": fps, "total_frames": total_frames}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="videos/input.mp4")
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print("❌ Видео не найдено"); return

    results = []
    for tracker in ["bytetrack", "ocsort"]:
        proj = f"{tracker}_eval"
        txt = find_latest_txt(f"{args.output_dir}/{proj}")
        print(f"🔍 Анализ {tracker.upper()}...")
        df_stat, meta = analyze_tracker(txt, args.video, tracker)
        if df_stat.empty:
            print(f"  ⚠️ Данные не найдены в {args.output_dir}/{proj}")
            continue
        results.append(df_stat)
        print(f"  ✅ FPS: {meta['fps']}, Уникальных ID: {len(df_stat)}, Ср. время пребывания: {df_stat['duration_sec'].mean():.1f}с")

    if not results:
        print("❌ Нет данных для анализа"); return

    full_df = pd.concat(results, ignore_index=True)
    csv_path = f"{args.output_dir}/detailed_tracks.csv"
    full_df.to_csv(csv_path, index=False)
    print(f"\n💾 Детальный отчёт: {csv_path}")

    # 📊 Сводная таблица по трекерам
    summary = full_df.groupby('tracker').agg(
        unique_tracks=('track_id','nunique'),
        avg_dwell_sec=('duration_sec','mean'),
        max_dwell_sec=('duration_sec','max'),
        avg_completeness=('completeness_%','mean'),
        total_gaps=('frame_gaps','sum'),
        avg_conf=('avg_conf','mean')
    ).round(2)
    print("\n" + "="*80)
    print("📊 СВОДНАЯ МЕТРИКА ТРЕКЕРОВ")
    print("="*80)
    print(summary.to_string())

    # 🏆 Интерпретация "ID vs Реальные люди"
    print("\n💡 ОЦЕНКА СООТВЕТСТВИЯ ID РЕАЛЬНОМУ ЧИСЛУ ЛЮДЕЙ:")
    print("• Идеальный трекер: unique_tracks ≈ реальное кол-во людей, completeness > 90%, gaps ≈ 0")
    print("• Если unique_tracks >> реального кол-ва → фрагментация треков (один человек = много ID)")
    print("• Если unique_tracks << реального кол-ва → слияние треков (несколько человек = один ID)")
    print("🔹 Рекомендация: для точного подсчёта используйте треки с completeness > 80% и duration_sec > 2.0")

if __name__ == "__main__":
    main()