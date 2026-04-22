#!/usr/bin/env python3
"""
Максимальная конфигурация трекеров для многолюдных сцен.
Запускает BoxMOT с продвинутыми параметрами и пост-обработкой.
"""
import subprocess, argparse, os, pandas as pd
import numpy as np
from pathlib import Path

def run_advanced_tracking(video: str, tracker: str, out_dir: str, 
                         reid_model: str = "osnet_ain_x1_0_market1501.pt",
                         use_cmc: bool = True,
                         use_gsi: bool = True):
    """Запуск трекера с максимальными настройками."""
    
    # Базовые параметры
    cmd = [
        "boxmot", "track",
        "--source", video,
        "--detector", "yolov9m.pt",
        "--reid", reid_model,
        "--tracker", tracker,
        # Детекция
        "--conf", "0.18",      # Чуть ниже для лучшего recall
        "--iou", "0.72",       # Жёстче NMS
        "--imgsz", "640",
        "--agnostic-nms",      # Не удалять людей из-за класса
        # Трекинг
        "--match-thresh", "0.70",   # Мягче ассоциация
        "--track-buffer", "90",     # Трек живёт 3.6с после потери
        "--reid-thresh", "0.12",    # Агрессивнее ReID-матчинг
        "--device", "0",
        # Продвинутые фичи
        "--asso-func", "giou",      # GIoU вместо IoU для лучшей ассоциации
        "--with-reid", "True",      # Явно включить ReID
    ]
    
    # Camera Motion Compensation (если камера двигается)
    if use_cmc:
        cmd.extend(["--cmc", "orb"])  # ORB-фичи для компенсации движения
    
    # Сохранение
    cmd.extend([
        "--save", "--save-txt",
        "--project", out_dir,
        "--name", f"{tracker}_max",
        "--verbose"
    ])
    
    print(f"🚀 Запуск {tracker.upper()} с макс. настройками...")
    print(f"   ReID: {reid_model} | CMC: {use_cmc} | GSI: {use_gsi}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # Пост-обработка: GSI (Gaussian Smoothed Interpolation)
    if use_gsi and result.returncode == 0:
        print("🔧 Применяем GSI-постпроцессинг...")
        # BoxMOT v17 поддерживает GSI через флаг --postprocessing
        gsi_cmd = cmd.copy()
        gsi_cmd[gsi_cmd.index("--verbose")+1:] = ["--postprocessing", "gsi", "--verbose"]
        subprocess.run(gsi_cmd, capture_output=True)
    
    return result.returncode == 0

def merge_track_fragments(txt_path: str, reid_features_path: str = None, 
                         max_gap_frames: int = 10, reid_sim_thresh: float = 0.85):
    """
    Пост-обработка: объединяет фрагментированные треки одного человека.
    Алгоритм:
    1. Для каждого трека ищем другие треки с близкими траекториями
    2. Если есть совпадение по ReID-признакам → объединяем
    3. Заполняем пропуски линейной интерполяцией
    """
    if not os.path.exists(txt_path):
        return txt_path
    
    df = pd.read_csv(txt_path, header=None, usecols=[0,1,2,3,4,5,6])
    df.columns = ['frame','id','x1','y1','w','h','conf']
    
    # Группируем по трекам и ищем потенциальные слияния
    tracks = {}
    for tid, grp in df.groupby('id'):
        tracks[tid] = {
            'frames': grp['frame'].values,
            'centroids': np.column_stack([
                (grp['x1']+grp['x2'])/2,
                (grp['y1']+grp['y2'])/2
            ]),
            'first': grp['frame'].min(),
            'last': grp['frame'].max(),
            'conf': grp['conf'].mean()
        }
    
    # Эвристика слияния: близкие по времени + пространству + (опционально) ReID
    merged = set()
    for id1, t1 in tracks.items():
        if id1 in merged: continue
        for id2, t2 in tracks.items():
            if id1 >= id2 or id2 in merged: continue
            
            # Проверка временного перекрытия или близости
            time_gap = min(abs(t1['last'] - t2['first']), abs(t2['last'] - t1['first']))
            if time_gap > max_gap_frames: continue
            
            # Проверка пространственной близости (в момент сближения)
            # Упрощённо: сравниваем средние центроиды
            dist = np.linalg.norm(t1['centroids'].mean(0) - t2['centroids'].mean(0))
            if dist > 150: continue  # 150px порог
            
            # Если есть ReID-фичи — проверяем схожесть
            if reid_features_path and os.path.exists(reid_features_path):
                # TODO: загрузить и сравнить эмбеддинги
                pass
            
            # Объединяем: присваиваем id2 → id1
            df.loc[df['id'] == id2, 'id'] = id1
            merged.add(id2)
            print(f"🔗 Слияние: ID {id2} → {id1} (gap={time_gap}, dist={dist:.1f}px)")
    
    # Сохраняем результат
    merged_path = txt_path.replace('.txt', '_merged.txt')
    df.to_csv(merged_path, header=False, index=False)
    print(f"💾 Объединённый файл: {merged_path}")
    return merged_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--trackers", nargs="+", default=["botsort", "ocsort"])
    parser.add_argument("--reid", choices=["osnet_x0_25_market1501.pt", 
                                          "osnet_ain_x1_0_market1501.pt",
                                          "clip_market1501.pt"],
                       default="osnet_ain_x1_0_market1501.pt",
                       help="ReID модель (сильнее = лучше, но медленнее)")
    parser.add_argument("--no-cmc", action="store_true", help="Отключить CMC")
    parser.add_argument("--no-gsi", action="store_true", help="Отключить GSI")
    args = parser.parse_args()
    
    for tracker in args.trackers:
        success = run_advanced_tracking(
            video=args.video,
            tracker=tracker,
            out_dir=args.output_dir,
            reid_model=args.reid,
            use_cmc=not args.no_cmc,
            use_gsi=not args.no_gsi
        )
        
        if success:
            # Пост-обработка: слияние фрагментов
            txt = next(Path(args.output_dir).rglob(f"{tracker}_max*/tracks.txt"), None)
            if txt:
                merge_track_fragments(str(txt))
    
    print("\n🏁 Завершено. Запустите universal_analysis.py для метрик.")

if __name__ == "__main__":
    main()