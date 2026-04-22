#!/bin/bash
# 🚀 Максимальный пайплайн: BoxMOT + ReID + Пост-обработка + Лейблы
set -e  # Останавливаемся при ошибке

VIDEO="${1:?❌ Укажите видео: ./run_max.sh videos/test_crowd.mp4}"
OUT_DIR="outputs"

# 🛡️ Создаём папку до использования
mkdir -p "$OUT_DIR"
source venv/bin/activate

run_tracker() {
    local TRACKER=$1
    local REID="osnet_x1_0_market1501.pt"
    local PROJ="${TRACKER}_max"
    
    echo -e "\n🔄 Запуск $TRACKER (ReID: $REID)..."
    
    # Запуск трекинга
    boxmot track \
        --source "$VIDEO" \
        --detector yolov9m.pt \
        --reid "$REID" \
        --tracker "$TRACKER" \
        --conf 0.18 --iou 0.72 --imgsz 640 \
        --device 0 \
        --save --save-txt --verbose \
        --project "$OUT_DIR" --name "$PROJ" 2>&1 | tee "$OUT_DIR/${PROJ}.log"
    
    # 🔍 Находим tracks.txt (ищем самый свежий)
    TXT=$(find "$OUT_DIR/track" -name "tracks.txt" -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2)
    
    if [[ -z "$TXT" || ! -f "$TXT" ]]; then
        echo "❌ ОШИБКА: tracks.txt не найден в $OUT_DIR/track"
        echo "💡 Проверьте, создал ли boxmot файлы:"
        find "$OUT_DIR/track" -name "*.txt" -ls
        return 1
    fi
    
    # 🛡️ Копируем в защищённую папку
    SAFE_DIR="$OUT_DIR/${TRACKER}_safe"
    mkdir -p "$SAFE_DIR"
    cp "$TXT" "$SAFE_DIR/tracks.txt"
    echo "✅ Сохранено: $TXT → $SAFE_DIR/tracks.txt"
    
    # 📊 Анализ (базовый)
    echo -e "\n📊 Анализ $TRACKER (до слияния)..."
    python src/universal_analysis_v3.py --video "$VIDEO" --output_dir "$SAFE_DIR" --tracker "$TRACKER"
    
    # 🧩 Пост-обработка: реальное ReID-слияние
    echo -e "\n🧩 Пост-обработка: слияние треков по реальному ReID..."
    python src/merge_fragments_v2.py \
        --input_txt "$SAFE_DIR/tracks.txt" \
        --video "$VIDEO" \
        --reid_model osnet_x1_0_market1501.pt \
        --device cuda \
        --auto-threshold \
        --max_gap 30
        
    # Запуск анализа на новой версии
    if [[ -f "$SAFE_DIR/tracks_merged_v2.txt" ]]; then
        cp "$SAFE_DIR/tracks_merged_v2.txt" "$SAFE_DIR/tracks.txt"
        echo -e "\n📊 Повторный анализ (после ReID-слияния)..."
        python src/universal_analysis_v3.py --video "$VIDEO" --output_dir "$SAFE_DIR" --tracker "${TRACKER}_reid_merged"
    fi
    
    # 🔍 Отладка: проверяем пути перед запуском
    echo "🔎 Отладка путей:"
    echo "   SAFE_DIR: '$SAFE_DIR'"
    echo "   VIDEO: '$VIDEO'"
    echo "   INPUT: '$SAFE_DIR/tracks.txt'"
    
    if [[ ! -f "$SAFE_DIR/tracks.txt" ]]; then
        echo "❌ Файл $SAFE_DIR/tracks.txt не найден! Пропускаем слияние."
    else
        python src/merge_fragments.py \
            --input_txt "$SAFE_DIR/tracks.txt" \
            --video "$VIDEO" \
            --output_txt "$SAFE_DIR/tracks_merged.txt" \
            --reid_thresh 0.75 \
            --time_gap 30 \
            --spatial_thresh 200
        
        # 🔄 Повторный анализ на объединённых треках
        if [[ -f "$SAFE_DIR/tracks_merged.txt" ]]; then
            echo -e "\n📊 Анализ $TRACKER (ПОСЛЕ слияния)..."
            # Создаём временную ссылку для анализатора, чтобы он нашёл файл
            cp "$SAFE_DIR/tracks_merged.txt" "$SAFE_DIR/tracks.txt"
            python src/universal_analysis_v3.py --video "$VIDEO" --output_dir "$SAFE_DIR" --tracker "${TRACKER}_merged"
        fi
    fi
}

# Запускаем оба трекера
run_tracker "botsort"
run_tracker "ocsort"

# 🎬 Склейка с лейблами
V1="$OUT_DIR/botsort_safe/botsort_top10.mp4"
V2="$OUT_DIR/ocsort_safe/ocsort_top10.mp4"

if [[ -f "$V1" && -f "$V2" ]]; then
    echo -e "\n🔗 Склейка видео с лейблами..."
    
    # Поиск шрифта
    FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    [[ ! -f "$FONT" ]] && FONT="/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
    
    # Получаем метрики для лейблов (если есть)
    F1=$(grep -oP "Фрагментация: \K[0-9.]+" "$OUT_DIR/botsort_safe/botsort_metrics.csv" 2>/dev/null || echo "?")
    F2=$(grep -oP "Фрагментация: \K[0-9.]+" "$OUT_DIR/ocsort_safe/ocsort_metrics.csv" 2>/dev/null || echo "?")
    
    ffmpeg -y \
        -i "$V1" -i "$V2" \
        -filter_complex "
            [0:v]pad=iw+20:ih+40:10:20:black,
            drawtext=fontfile=$FONT:text='BotSort+ReID':x=20:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=8,
            drawtext=fontfile=$FONT:text='Frag: ${F1}x':x=20:y=45:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.5:boxborderw=4,
            format=yuv420p[left];
            [1:v]pad=iw+20:ih+40:10:20:black,
            drawtext=fontfile=$FONT:text='OC-SORT+ReID':x=20:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=8,
            drawtext=fontfile=$FONT:text='Frag: ${F2}x':x=20:y=45:fontsize=18:fontcolor=cyan:box=1:boxcolor=black@0.5:boxborderw=4,
            format=yuv420p[right];
            [left][right]hstack=inputs=2
        " \
        -c:v libx264 -crf 23 -preset fast -pix_fmt yuv420p \
        "$OUT_DIR/comparison_labeled.mp4"
    
    echo "✅ Готово: $OUT_DIR/comparison_labeled.mp4"
else
    echo -e "\n⚠️ Пропускаем склейку (видео не найдены)"
    echo "   $V1"
    echo "   $V2"
fi

echo -e "\n🏁 Пайплайн завершён. Результаты в $OUT_DIR/"