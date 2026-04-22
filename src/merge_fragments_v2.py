#!/usr/bin/env python3
"""
merge_fragments_v2.py: Пост-обработка с реальным ReID.
✅ Загружает OSNet через torch.hub (официальный репозиторий)
✅ Не зависит от внутренних модулей boxmot
✅ Авто-калибровка порога + адаптивные пространственные пороги
"""
import pandas as pd
import numpy as np
import cv2
import torch
import argparse
import os
import json
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.distance import cdist

# ---------------------------------------------------------
# 1. Загрузка модели (через torch.hub, без boxmot internals)
# ---------------------------------------------------------
def load_reid_model(device: str = "cuda"):
    """Загружает OSNet-x1.0, предобученный на Market-1501."""
    print("🌐 Загрузка OSNet через torch.hub (первый запуск скачает ~11 MB)...")
    try:
        model = torch.hub.load('KaiyangZhou/deep-person-reid', 'osnet_x1_0', 
                               pretrained=True, source='github', verbose=False)
        model = model.to(device).eval()
        print(f"✅ Модель загружена: OSNet-x1.0 ({device})")
        return model
    except Exception as e:
        print(f"❌ Ошибка загрузки ReID: {e}")
        return None

# ---------------------------------------------------------
# 2. Извлечение эмбеддингов
# ---------------------------------------------------------
def extract_embeddings(video_path: str, tracks_df: pd.DataFrame, model, device: str):
    """Извлекает 512-d вектор для каждого трека по лучшему кадру."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {video_path}")
        
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    # Нормализация под OSNet (ImageNet stats)
    norm_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    norm_std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    
    embeddings = {}
    print("🧠 Извлечение ReID-эмбеддингов...")
    
    for tid, grp in tqdm(tracks_df.groupby("id"), total=tracks_df["id"].nunique(), leave=False):
        best_row = grp.loc[grp["conf"].idxmax()]
        frame_idx = int(best_row["frame"]) - 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: continue
        
        x1, y1, x2, y2 = map(int, [best_row["x1"], best_row["y1"], best_row["x2"], best_row["y2"]])
        crop = frame[max(0,y1):min(video_h,y2), max(0,x1):min(video_w,x2)]
        if crop.size < 100: continue
        
        crop = cv2.resize(crop, (128, 256))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(crop).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
        tensor = (tensor - norm_mean) / norm_std
        
        with torch.no_grad():
            emb = model(tensor)
            embeddings[tid] = emb.cpu().numpy()[0]
            
    cap.release()
    print(f"✅ Извлечено эмбеддингов: {len(embeddings)}")
    return embeddings

# ---------------------------------------------------------
# 3. Авто-калибровка порога
# ---------------------------------------------------------
def auto_calibrate_threshold(embeddings: dict):
    tids = list(embeddings.keys())
    feats = np.array([embeddings[tid] for tid in tids])
    sims = 1 - cdist(feats, feats, metric="cosine")
    np.fill_diagonal(sims, np.nan)
    sims_flat = sims[~np.isnan(sims)]
    
    threshold = np.percentile(sims_flat[sims_flat < 0.95], 85)
    return threshold, {
        "mean_sim": float(np.nanmean(sims)),
        "p90_sim": float(np.nanpercentile(sims, 90)),
        "recommended_threshold": round(threshold, 3),
        "pairs_above_threshold": int(np.sum(sims > threshold))
    }

# ---------------------------------------------------------
# 4. Слияние треков
# ---------------------------------------------------------
def merge_tracks(tracks_df: pd.DataFrame, embeddings: dict, threshold: float, max_gap_frames: int):
    if len(embeddings) < 2: return tracks_df, 0
    
    tids = list(embeddings.keys())
    feats = np.array([embeddings[tid] for tid in tids])
    sims = 1 - cdist(feats, feats, metric="cosine")
    
    merged = {}
    new_id = max(tids) + 1
    spatial_thresh = 0.15 * max(tracks_df["x2"].max(), tracks_df["y2"].max())
    
    print(f"🔍 Поиск кандидатов на слияние (ReID > {threshold:.3f})...")
    for i, tid1 in enumerate(tids):
        if tid1 in merged: continue
        for j, tid2 in enumerate(tids[i+1:], start=i+1):
            if tid2 in merged: continue
            if sims[i, j] < threshold: continue
            
            t1 = tracks_df[tracks_df["id"] == tid1]
            t2 = tracks_df[tracks_df["id"] == tid2]
            gap = min(abs(t1["frame"].max() - t2["frame"].min()), abs(t2["frame"].max() - t1["frame"].min()))
            if gap > max_gap_frames: continue
            
            c1, c2 = t1[["cx","cy"]].mean().values, t2[["cx","cy"]].mean().values
            if np.linalg.norm(c1 - c2) > spatial_thresh: continue
            
            merged[tid1] = merged[tid2] = new_id
            new_id += 1
            
    if merged:
        df_out = tracks_df.copy()
        for old, new in merged.items():
            df_out.loc[df_out["id"] == old, "id"] = new
        return df_out, len(merged)//2
    return tracks_df, 0

# ---------------------------------------------------------
# 5. Main
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_txt", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--auto-threshold", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--max_gap", type=int, default=30)
    args = parser.parse_args()
    
    if not os.path.exists(args.input_txt): print("❌ TXT не найден"); return
    if not os.path.exists(args.video): print("❌ Видео не найдено"); return
        
    df = pd.read_csv(args.input_txt, header=None, usecols=[0,1,2,3,4,5,6])
    df.columns = ["frame","id","x1","y1","w","h","conf"]
    df["x2"] = df["x1"] + df["w"]; df["y2"] = df["y1"] + df["h"]
    df["cx"] = (df["x1"]+df["x2"])/2; df["cy"] = (df["y1"]+df["y2"])/2
    
    model = load_reid_model(args.device)
    if not model: return
        
    embeddings = extract_embeddings(args.video, df, model, args.device)
    if not embeddings: print("⚠️ Нет эмбеддингов"); return
        
    if args.auto_threshold:
        threshold, stats = auto_calibrate_threshold(embeddings)
        print(f"\n📊 Калибровка: mean={stats['mean_sim']:.3f}, p90={stats['p90_sim']:.3f}")
        print(f"🎯 Авто-порог: {stats['recommended_threshold']}")
        threshold = stats["recommended_threshold"]
        Path(args.input_txt).parent.joinpath("reid_calibration.json").write_text(
            json.dumps(stats, indent=2))
    else:
        threshold = args.threshold
        print(f"🎯 Ручной порог: {threshold}")
        
    merged_df, count = merge_tracks(df, embeddings, threshold, args.max_gap)
    out_path = args.input_txt.replace(".txt", "_merged_v2.txt")
    merged_df[["frame","id","x1","y1","w","h","conf"]].to_csv(out_path, header=False, index=False)
    
    print(f"\n📈 Итог: {df['id'].nunique()} → {merged_df['id'].nunique()} треков | Слияний: {count}")
    print(f"💾 Сохранено: {out_path}")

if __name__ == "__main__":
    main()