#!/usr/bin/env python3
"""Сравнивает метрики BotSort и OC-SORT из CSV-отчётов."""
import pandas as pd, argparse, os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()
    
    # Ищем файлы метрик
    botsort_csv = list(Path(args.output_dir).rglob("*botsort*metrics.csv"))
    ocsort_csv = list(Path(args.output_dir).rglob("*ocsort*metrics.csv"))
    
    if not botsort_csv or not ocsort_csv:
        print("❌ Не найдены CSV-файлы с метриками")
        print(f"💡 Ищу в: {args.output_dir}")
        for f in Path(args.output_dir).rglob("*metrics.csv"):
            print(f"   • {f}")
        return
    
    # Берём самые свежие
    botsort_df = pd.read_csv(max(botsort_csv, key=lambda p: p.stat().st_mtime))
    ocsort_df = pd.read_csv(max(ocsort_csv, key=lambda p: p.stat().st_mtime))
    
    # Сводная таблица
    print("\n" + "="*70)
    print("📊 СРАВНЕНИЕ ОТЧЁТОВ")
    print("="*70)
    
    summary = pd.concat([
        botsort_df[['tracker','total_ids_clean','max_simultaneous','fragmentation','avg_track_sec']].assign(source='BotSort'),
        ocsort_df[['tracker','total_ids_clean','max_simultaneous','fragmentation','avg_track_sec']].assign(source='OC-SORT')
    ], ignore_index=True)
    
    # Красивый вывод
    display = summary.rename(columns={
        'total_ids_clean': '🆔 Чистых треков',
        'max_simultaneous': '👥 Макс. в кадре',
        'fragmentation': '🔄 Фрагментация',
        'avg_track_sec': '⏱️ Ср. время (с)'
    })
    
    print(display.to_string(index=False))
    
    # 🏆 Рекомендация
    print("\n" + "-"*70)
    best_frag = summary.loc[summary['fragmentation'].idxmin()]
    best_time = summary.loc[summary['avg_track_sec'].idxmax()]
    
    print(f"🏆 Меньше фрагментация: {best_frag['source']} ({best_frag['fragmentation']}x)")
    print(f"🏆 Длиннее треки: {best_time['source']} ({best_time['avg_track_sec']}с)")
    
    # Сохранение
    out_path = f"{args.output_dir}/comparison_summary.csv"
    summary.to_csv(out_path, index=False)
    print(f"\n💾 Сводка сохранена: {out_path}")

if __name__ == "__main__":
    main()