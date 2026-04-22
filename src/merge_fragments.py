#!/usr/bin/env python3
"""
Пост-обработка: объединяет фрагментированные треки одного человека
на основе псевдо-эмбеддингов (заглушка для ReID) и пространственно-временной близости.
"""
import pandas as pd, numpy as np, argparse, os, sys
from pathlib import Path
from scipy.spatial.distance import cdist

def extract_reid_features_mock(tracks_df: pd.DataFrame, video_w: int, video_h: int):
    """
    Генерирует псевдо-эмбеддинги на основе координат.
    В продакшене замените на реальный инференс ReID-модели.
    """
    features = {}
    for tid, grp in tracks_df.groupby('id'):
        # Нормализация координат
        cx_norm = grp['cx'].mean() / video_w
        cy_norm = grp['cy'].mean() / video_h
        w_norm = (grp['x2']-grp['x1']).mean() / video_w
        h_norm = (grp['y2']-grp['y1']).mean() / video_h
        
        # Детерминированный "шум" на основе ID
        np.random.seed(int(tid) % 10000)
        base = np.array([cx_norm, cy_norm, w_norm, h_norm])
        noise = np.random.randn(512) * 0.05
        features[tid] = np.concatenate([np.tile(base, 128), noise])[:512]
    
    return features

def merge_tracks_by_reid(tracks_df: pd.DataFrame, features: dict, 
                        reid_thresh: float = 0.75, 
                        time_gap_max: int = 30,
                        spatial_thresh: float = 200):
    if len(features) < 2:
        return tracks_df, {}
    
    tids = list(features.keys())
    feats = np.array([features[tid] for tid in tids])
    
    # Косинусная схожесть
    sims = 1 - cdist(feats, feats, metric='cosine')
    
    merged = {}
    new_id_counter = max(tids) + 1 if tids else 1000
    
    for i, tid1 in enumerate(tids):
        if tid1 in merged: continue
        for j, tid2 in enumerate(tids[i+1:], start=i+1):
            if tid2 in merged: continue
            
            # 1. ReID схожесть
            if sims[i, j] < reid_thresh: continue
            
            # 2. Временная близость
            t1 = tracks_df[tracks_df['id']==tid1]
            t2 = tracks_df[tracks_df['id']==tid2]
            time_gap = min(abs(t1['frame'].max() - t2['frame'].min()),
                          abs(t2['frame'].max() - t1['frame'].min()))
            if time_gap > time_gap_max: continue
            
            # 3. Пространственная близость
            c1 = t1[['cx','cy']].mean().values
            c2 = t2[['cx','cy']].mean().values
            dist = np.linalg.norm(c1 - c2)
            if dist > spatial_thresh: continue
            
            # ✅ Слияние
            merged[tid1] = merged[tid2] = new_id_counter
            new_id_counter += 1
            print(f"🔗 Слияние: ID {tid1} + {tid2} → ID {merged[tid1]} "
                  f"(sim={sims[i,j]:.3f}, gap={time_gap}f, dist={dist:.1f}px)")
    
    result_df = tracks_df.copy()
    for old_id, new_id in merged.items():
        result_df.loc[result_df['id'] == old_id, 'id'] = new_id
    
    return result_df, merged

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_txt", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_txt")
    parser.add_argument("--reid_thresh", type=float, default=0.75)
    parser.add_argument("--time_gap", type=int, default=30)
    parser.add_argument("--spatial_thresh", type=float, default=200)
    args = parser.parse_args()
    
    # 🔍 Проверка входных файлов
    if not os.path.exists(args.input_txt):
        print(f"❌ ОШИБКА: Файл не найден: '{args.input_txt}'")
        print(f"💡 Текущая папка: {os.getcwd()}")
        sys.exit(1)
    
    if not os.path.exists(args.video):
        print(f"❌ ОШИБКА: Видео не найдено: '{args.video}'")
        sys.exit(1)
    
    # Чтение треков
    print(f"📄 Чтение: {args.input_txt}")
    df = pd.read_csv(args.input_txt, header=None, usecols=[0,1,2,3,4,5,6])
    df.columns = ['frame','id','x1','y1','w','h','conf']
    df['x2'] = df['x1'] + df['w']
    df['y2'] = df['y1'] + df['h']
    df['cx'] = (df['x1'] + df['x2']) / 2
    df['cy'] = (df['y1'] + df['y2']) / 2
    
    # Размеры видео для нормализации
    import cv2
    cap = cv2.VideoCapture(args.video)
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    
    print(f"📊 До слияния: {df['id'].nunique()} треков, {len(df)} детектов")
    
    # Извлечение фич
    features = extract_reid_features_mock(df, video_w, video_h)
    
    # Слияние
    merged_df, merges = merge_tracks_by_reid(
        df, features,
        reid_thresh=args.reid_thresh,
        time_gap_max=args.time_gap,
        spatial_thresh=args.spatial_thresh
    )
    
    # Сохранение
    out_path = args.output_txt or args.input_txt.replace('.txt', '_merged.txt')
    # Абсолютный путь для надёжности
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    merged_df[['frame','id','x1','y1','w','h','conf']].to_csv(out_path, header=False, index=False)
    
    print(f"📊 После слияния: {merged_df['id'].nunique()} треков")
    print(f"💾 Сохранено: {out_path}")
    print(f"🔗 Объединено пар: {len(set(merges.values()))}")

if __name__ == "__main__":
    main()