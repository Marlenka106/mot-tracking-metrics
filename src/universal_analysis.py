#!/usr/bin/env python3
"""
Универсальный анализатор треков boxmot v17/v18.
Автоматически находит самый свежий tracks.txt, сглаживает, фильтрует,
рендерит топ-10 треков с таймерами и выводит метрики.
"""
import cv2, pandas as pd, numpy as np, argparse, os
from pathlib import Path
from tqdm import tqdm

def find_latest_tracks_txt(out_dir: str) -> str:
    """Рекурсивно ищет tracks.txt и возвращает самый свежий по времени изменения."""
    out = Path(out_dir)
    if not out.exists(): return None
    txts = list(out.rglob("tracks.txt"))
    if not txts: return None
    txts.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(txts[0])

def parse_mot(txt: str) -> pd.DataFrame:
    if not txt or not os.path.exists(txt): return pd.DataFrame()
    try:
        # BoxMOT v17/v18: frame,id,x1,y1,w,h,conf,cls,-1,-1
        df = pd.read_csv(txt, header=None, usecols=[0,1,2,3,4,5,6])
        df.columns = ['frame','id','x1','y1','w','h','conf']
        df['x2'] = df['x1'] + df['w']
        df['y2'] = df['y1'] + df['h']
        df['cx'] = (df['x1'] + df['x2']) / 2
        df['cy'] = (df['y1'] + df['y2']) / 2
        return df
    except Exception as e:
        print(f"⚠️ Ошибка парсинга {txt}: {e}")
        return pd.DataFrame()

def smooth_and_filter(df: pd.DataFrame, fps: float, min_sec=2.0, min_cov=0.5, max_gap=3) -> pd.DataFrame:
    if df.empty: return df
    smoothed = []
    for tid, grp in df.groupby('id'):
        grp = grp.sort_values('frame').reset_index(drop=True)
        frames = grp['frame'].values
        inserts = []
        for i in range(len(frames)-1):
            gap = frames[i+1] - frames[i]
            if 1 < gap <= max_gap:
                f_s, f_e = frames[i], frames[i+1]
                for f in range(f_s+1, f_e):
                    t = (f - f_s) / gap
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
    
    df_s = pd.concat(smoothed, ignore_index=True) if smoothed else df
    # Фильтрация коротких/нестабильных треков
    stats = df_s.groupby('id').agg(f=('frame','min'), l=('frame','max'), n=('frame','count'))
    stats['dur'] = (stats['l'] - stats['f'] + 1) / fps
    stats['cov'] = stats['n'] / (stats['l'] - stats['f'] + 1)
    valid = stats[(stats['dur'] >= min_sec) & (stats['cov'] >= min_cov)].index
    return df_s[df_s['id'].isin(valid)]

def render_top10(video_path: str, df: pd.DataFrame, fps: float, out_path: str):
    if df.empty: return
    cap = cv2.VideoCapture(video_path)
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    first10 = df.groupby('id')['frame'].min().sort_values().index[:10].tolist()
    if not first10: 
        cap.release(); out.release(); return
    
    colors = {tid: tuple(np.random.randint(50,255,3).tolist()) for tid in first10}
    first_appear = {tid: int(df[df['id']==tid]['frame'].min()) for tid in first10}
    frame_map = {f: g for f, g in df[df['id'].isin(first10)].groupby('frame')}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    for f in tqdm(range(1, total+1), desc=f"🎨 {Path(out_path).name}", leave=False):
        ret, frame = cap.read()
        if not ret: break
        if f in frame_map:
            for _, r in frame_map[f].iterrows():
                tid = int(r['id'])
                x1,y1,x2,y2 = map(int, [r['x1'], r['y1'], r['x2'], r['y2']])
                t_sec = (f - first_appear[tid]) / fps
                cv2.rectangle(frame, (x1,y1), (x2,y2), colors[tid], 2)
                cv2.putText(frame, f"ID:{tid} {t_sec:.1f}s", (x1, max(20, y1-8)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[tid], 2)
        out.write(frame)
    cap.release(); out.release()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--tracker", required=True)
    args = parser.parse_args()
    
    cap = cv2.VideoCapture(args.video)
    fps = max(cap.get(cv2.CAP_PROP_FPS), 1.0)
    cap.release()
    
    txt = find_latest_tracks_txt(args.output_dir)
    if not txt:
        print(f"❌ tracks.txt не найден в {args.output_dir}. BoxMOT мог не создать файл.")
        return
    print(f"📄 Найден файл: {txt} (изменён: {pd.Timestamp(os.path.getmtime(txt), unit='s')})")
    
    df_orig = parse_mot(txt)
    if df_orig.empty:
        print("⚠️ Файл пуст или неверный формат"); return

    df_filt = smooth_and_filter(df_orig, fps, min_sec=1.5, min_cov=0.4)    
    out_vid = f"{args.output_dir}/{args.tracker}_top10.mp4"
    render_top10(args.video, df_filt, fps, out_vid)
    
    metrics = {
        'tracker': args.tracker,
        'total_ids_raw': int(df_orig['id'].nunique()),
        'total_ids_clean': int(df_filt['id'].nunique()),
        'max_simultaneous': int(df_filt.groupby('frame')['id'].nunique().max()) if not df_filt.empty else 0,
        'avg_track_sec': round((df_filt.groupby('id')['frame'].nunique()/fps).mean(), 2) if not df_filt.empty else 0.0
    }
    metrics['fragmentation'] = round(metrics['total_ids_clean'] / max(1, metrics['max_simultaneous']), 2)
    
    print(f"\n📊 {args.tracker.upper()} | Сырых: {metrics['total_ids_raw']} | Чистых: {metrics['total_ids_clean']} | "
          f"Макс в кадре: {metrics['max_simultaneous']} | Фрагментация: {metrics['fragmentation']}x | "
          f"Ср. время: {metrics['avg_track_sec']}с")
          
    pd.DataFrame([metrics]).to_csv(f"{args.output_dir}/{args.tracker}_metrics.csv", index=False)
    print(f"💾 Метрики: {args.output_dir}/{args.tracker}_metrics.csv | 🎬 Видео: {out_vid}")

if __name__ == "__main__":
    main()