#!/usr/bin/env python3
"""
Улучшенный анализ: авто-поиск файлов + отладка путей + сглаживание + рендер топ-10.
"""
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import os
from tqdm import tqdm

def find_latest_txt_flexible(base_dir: str, tracker_keyword: str) -> str:
    """Умный поиск .txt файла по ключевому слову в пути."""
    base = Path(base_dir)
    if not base.exists():
        return None
    
    # Ищем все txt, сортируем по времени изменения
    candidates = []
    for txt in base.rglob("*.txt"):
        if tracker_keyword.lower() in str(txt).lower():
            candidates.append(txt)
    
    if not candidates:
        return None
    
    # Возвращаем самый большой и свежий файл
    candidates.sort(key=lambda f: (f.stat().st_mtime, f.stat().st_size), reverse=True)
    return str(candidates[0])

def parse_mot(txt_path: str) -> pd.DataFrame:
    if not txt_path or not os.path.exists(txt_path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(txt_path, header=None, usecols=[0,1,2,3,4,5,6])
        df.columns = ['frame','id','x1','y1','w','h','conf']
        df['x2'] = df['x1'] + df['w']
        df['y2'] = df['y1'] + df['h']
        df['cx'] = (df['x1'] + df['x2']) / 2
        df['cy'] = (df['y1'] + df['y2']) / 2
        return df
    except Exception as e:
        print(f"⚠️ Ошибка парсинга {txt_path}: {e}")
        return pd.DataFrame()

def interpolate_gaps(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Линейная интерполяция пропусков ≤ max_gap кадров."""
    smoothed = []
    for tid, grp in df.groupby('id'):
        grp = grp.sort_values('frame').reset_index(drop=True)
        frames = grp['frame'].values
        inserts = []
        for i in range(len(frames)-1):
            gap = frames[i+1] - frames[i]
            if 1 < gap <= max_gap:
                f_start, f_end = frames[i], frames[i+1]
                for f in range(f_start+1, f_end):
                    t = (f - f_start) / gap
                    inserts.append({
                        'frame': f, 'id': tid,
                        'x1': np.interp(t, [0,1], [grp['x1'].iloc[i], grp['x1'].iloc[i+1]]),
                        'y1': np.interp(t, [0,1], [grp['y1'].iloc[i], grp['y1'].iloc[i+1]]),
                        'x2': np.interp(t, [0,1], [grp['x2'].iloc[i], grp['x2'].iloc[i+1]]),
                        'y2': np.interp(t, [0,1], [grp['y2'].iloc[i], grp['y2'].iloc[i+1]]),
                        'conf': np.interp(t, [0,1], [grp['conf'].iloc[i], grp['conf'].iloc[i+1]])
                    })
        if inserts:
            grp = pd.concat([grp, pd.DataFrame(inserts)], ignore_index=True).sort_values('frame').reset_index(drop=True)
        smoothed.append(grp)
    return pd.concat(smoothed, ignore_index=True) if smoothed else df

def post_filter(df: pd.DataFrame, fps: float, min_sec: float = 2.0, min_cov: float = 0.5):
    """Фильтрация коротких/нестабильных треков."""
    if df.empty:
        return df, set()
    stats = df.groupby('id').agg(f=('frame','min'), l=('frame','max'), n=('frame','count'))
    stats['dur'] = (stats['l'] - stats['f'] + 1) / fps
    stats['cov'] = stats['n'] / (stats['l'] - stats['f'] + 1)
    valid = stats[(stats['dur'] >= min_sec) & (stats['cov'] >= min_cov)].index
    return df[df['id'].isin(valid)], set(valid)

def get_first_n_ids(df: pd.DataFrame, n: int = 10):
    if df.empty:
        return []
    return df.groupby('id')['frame'].min().sort_values().index[:n].tolist()

def render_first10(video_path: str, df_show: pd.DataFrame, first10: list, fps: float, out_path: str):
    """Рендер видео только с первыми 10 треками + таймер."""
    if df_show.empty or not first10:
        print(f"⚠️ Нечего рендерить для {out_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Не удалось открыть {video_path}")
        return
        
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    if not out.isOpened():
        print(f"❌ Не удалось создать {out_path}")
        cap.release()
        return
    
    frame_map = {f: g for f, g in df_show.groupby('frame')}
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    colors = {tid: tuple(np.random.randint(50,255,3).tolist()) for tid in first10}
    first_appear = {tid: int(df_show[df_show['id']==tid]['frame'].min()) for tid in first10}

    for f in tqdm(range(1, total_frames+1), desc=f"🎨 Рендер {Path(out_path).name}", leave=False):
        ret, frame = cap.read()
        if not ret:
            break
        
        if f in frame_map:
            for _, row in frame_map[f].iterrows():
                tid = int(row['id'])
                if tid not in first10:
                    continue
                x1,y1,x2,y2 = map(int, [row['x1'], row['y1'], row['x2'], row['y2']])
                t_sec = (f - first_appear[tid]) / fps
                cv2.rectangle(frame, (x1,y1), (x2,y2), colors[tid], 2)
                label = f"ID:{tid} {t_sec:.1f}s"
                cv2.putText(frame, label, (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[tid], 2)
        out.write(frame)
    
    cap.release()
    out.release()
    print(f"✅ Видео сохранено: {out_path}")

def calc_metrics(df_orig, df_filt, fps, first10):
    if df_filt.empty or not first10:
        return {'time_per_person': {}, 'max_people_in_frame': 0, 'total_tracks_original': 0, 
                'total_tracks_filtered': 0, 'fragmentation_ratio': 0}
    
    df10 = df_filt[df_filt['id'].isin(first10)]
    times = df10.groupby('id').agg(f=('frame','min'), l=('frame','max'))
    times['sec'] = (times['l'] - times['f'] + 1) / fps
    
    max_simul = df_filt.groupby('frame')['id'].nunique().max() if not df_filt.empty else 0
    total_orig = df_orig['id'].nunique() if not df_orig.empty else 0
    total_filt = df_filt['id'].nunique() if not df_filt.empty else 0
    
    return {
        'time_per_person': times['sec'].round(2).to_dict(),
        'max_people_in_frame': int(max_simul),
        'total_tracks_original': int(total_orig),
        'total_tracks_filtered': int(total_filt),
        'fragmentation_ratio': round(total_filt / max_simul, 2) if max_simul > 0 else 0
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="videos/airport.mp4")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--trackers", nargs="+", default=["bytetrack_reid_gpu", "ocsort_reid_gpu"])
    args = parser.parse_args()
    
    cap = cv2.VideoCapture(args.video)
    fps = max(cap.get(cv2.CAP_PROP_FPS), 1.0)
    cap.release()

    for t_name in args.trackers:
        print(f"\n🔍 Анализ {t_name.upper()}...")
        
        # 🔍 Ищем .txt файл гибко
        txt = find_latest_txt_flexible(args.output_dir, t_name)
        
        if not txt:
            # Пробуем альтернативные имена
            for alt in [t_name.replace("_gpu",""), t_name.replace("_reid_gpu","_reid"), "bytetrack", "ocsort"]:
                txt = find_latest_txt_flexible(args.output_dir, alt)
                if txt:
                    print(f"💡 Найдено по альтернативе '{alt}': {txt}")
                    break
        
        if not txt or not os.path.exists(txt):
            print(f"❌ Файл не найден для {t_name}")
            print(f"💡 Проверьте структуру: {args.output_dir}/")
            for item in Path(args.output_dir).rglob("*.txt"):
                print(f"   • {item}")
            continue
        
        print(f"📄 Читаем: {txt} (размер: {Path(txt).stat().st_size//1024} KB)")
        
        df_orig = parse_mot(txt)
        if df_orig.empty:
            print(f"⚠️ Пустой файл или ошибка парсинга")
            continue
        
        print(f"📊 Записей: {len(df_orig)}, Уникальных ID: {df_orig['id'].nunique()}")
        
        df_smooth = interpolate_gaps(df_orig, max_gap=3)
        df_filt, valid_ids = post_filter(df_smooth, fps, min_sec=2.0, min_cov=0.5)
        first10 = get_first_n_ids(df_filt, n=10)
        
        print(f"✅ После фильтрации: {len(df_filt)} записей, {len(valid_ids)} треков, топ-10: {first10[:5]}...")
        
        # Рендер видео
        out_vid = f"{args.output_dir}/{t_name}_first10_smoothed.mp4"
        render_first10(args.video, df_filt[df_filt['id'].isin(first10)], first10, fps, out_vid)
        
        # Метрики
        metrics = calc_metrics(df_orig, df_filt, fps, first10)
        
        print(f"\n📊 МЕТРИКИ {t_name.upper()}:")
        print(f"  • Всего треков (до фильтрации): {metrics['total_tracks_original']}")
        print(f"  • Всего треков (после фильтрации): {metrics['total_tracks_filtered']}")
        print(f"  • Макс. людей одновременно в кадре: {metrics['max_people_in_frame']}")
        print(f"  • Индекс фрагментации: {metrics['fragmentation_ratio']}x")
        if metrics['time_per_person']:
            print(f"  • ⏱️ Время в кадре (первые 10 ID):")
            for tid, sec in sorted(metrics['time_per_person'].items()):
                print(f"      ID {tid:>3}: {sec:.1f} сек")
        
        # Сохранение
        pd.DataFrame(metrics['time_per_person'], index=['sec']).to_csv(f"{args.output_dir}/{t_name}_times.csv")
        print(f"💾 Отчёт: {args.output_dir}/{t_name}_times.csv")

    print(f"\n🏁 Анализ завершён. Проверьте {args.output_dir}/")

if __name__ == "__main__":
    main()