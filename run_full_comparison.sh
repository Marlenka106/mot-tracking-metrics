#!/bin/bash
# 🌍 Универсальный пайплайн для любого видео
# Использование: ./run_universal.sh videos/airport.mp4
set -e

VIDEO="${1:?❌ Укажите путь к видео. Пример: ./run_universal.sh videos/airport.mp4}"
OUT_DIR="outputs"
source venv/bin/activate

run_tracker_and_analyze() {
    local TRACKER=$1
    echo -e "\n🔄 Запуск $TRACKER с оптимизированными параметрами..."
    boxmot track \
        --source "$VIDEO" \
        --detector yolov9m.pt \
        --reid osnet_x0_25_market1501.pt \
        --tracker "$TRACKER" \
        --conf 0.20 --iou 0.70 --imgsz 640 \
        --device 0 \
        --save --save-txt \
        --project "$OUT_DIR" \
        --name "${TRACKER}_optimized" \
        --verbose 2>&1 | tail -10
        
    echo -e "\n📊 Анализ $TRACKER..."
    python src/universal_analysis.py --video "$VIDEO" --output_dir "$OUT_DIR" --tracker "$TRACKER"
}

run_tracker_and_analyze "botsort"
#run_tracker_and_analyze "bytetrack"
run_tracker_and_analyze "ocsort"

# 🎬 Склейка
V1="$OUT_DIR/bytetrack_top10.mp4"
V2="$OUT_DIR/ocsort_top10.mp4"
if [[ -f "$V1" && -f "$V2" ]]; then
    echo -e "\n🔗 Склейка видео..."
    ffmpeg -y -i "$V1" -i "$V2" \
        -filter_complex "[0:v]pad=iw+10:ih:10:0:black[l];[1:v]pad=iw+10:ih:0:0:black[r];[l][r]hstack=inputs=2" \
        -c:v libx264 -crf 23 -preset fast "$OUT_DIR/comparison_side_by_side.mp4"
    echo "✅ Готово: $OUT_DIR/comparison_side_by_side.mp4"
else
    echo -e "\n⚠️ Пропускаем склейку (видео не найдены)"
fi

echo -e "\n🏁 Пайплайн завершён. Результаты в $OUT_DIR/"