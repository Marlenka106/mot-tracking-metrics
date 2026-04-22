#  Единый стандарт метрик для оценки трекеров (без Ground Truth)

> Версия: 1.0 | Назначение: Быстрая, воспроизводимая оценка качества MOT-трекеров без ручной разметки

## 🔍 Обзор

Данный документ описывает набор из **5 ключевых метрик**, которые:  

✅ Считаются автоматически только по выходным файлам трекера (`tracks.txt`)  
✅ Не требуют Ground Truth или профессиональной разметки  
✅ Выполняются за < 1 секунды на видео длиной 1 мин  
✅ Универсальны для любых трекеров (ByteTrack, OC-SORT, BotSort, DeepSORT и др.)

## 📋 Таблица метрик

| № | Метрика | Направление | Формула | Что означает |
|---|---------|-------------|---------|-------------|
| 1 | `frag_ratio` | ↓ меньше = лучше | `total_unique_ids / max_simultaneous_ids` | Сколько "лишних" ID создаётся на одного реального человека. Норма: `1.0–2.5` |
| 2 | `avg_track_duration_sec` | ↑ больше = лучше | `mean(last_frame - first_frame + 1) / fps` | Средняя длительность жизни трека. Показывает стабильность ассоциации |
| 3 | `median_track_duration_sec` | ↑ больше = лучше | `median(last_frame - first_frame + 1) / fps` | Робастная версия средней: не искажается редкими очень длинными треками |
| 4 | `id_switches_proxy` | ↓ меньше = лучше | Эвристика IoU + временной разрыв | Оценка числа "свапов" ID при перекрытиях. Ключевая метрика качества ассоциации |
| 5 | `detection_coverage` | ↑ ближе к 1.0 = лучше | `total_detections / sum(track_durations_in_frames)` | Насколько трекер "видит" человека непрерывно. `1.0` = идеальное покрытие |

---

## 🧮 Детальное описание и формулы

### 1 `frag_ratio` (Индекс фрагментации)
```python
def calc_frag_ratio(df: pd.DataFrame) -> float:
    total_ids = df['id'].nunique()
    max_simul = df.groupby('frame')['id'].nunique().max()
    return round(total_ids / max(1, max_simul), 3)
```
## Интерпретация:  

| Значение | Что происходит |  
|----------|----------------|
| 1.0–1.5 | ✅ Отлично: 1 человек ≈ 1 ID |  
| 1.6–2.5 | ⚠️ Норма для многолюдных сцен |  
| 2.6–4.0 | ❌ Высокая фрагментация: нужна пост-обработка | 
| > 4.0 | 🔴 Критично: трекер не справляется | 

### 2 `avg_track_duration_sec` и 3 `median_track_duration_sec`
```python
def calc_track_durations(df: pd.DataFrame, fps: float) -> dict:
    """
    Возвращает среднюю и медианную длительность треков в секундах
    """
    stats = df.groupby('id').agg(
        first_frame=('frame', 'min'),
        last_frame=('frame', 'max')
    )
    durations_sec = (stats['last_frame'] - stats['first_frame'] + 1) / fps
    return {
        'avg_track_duration_sec': round(durations_sec.mean(), 2),
        'median_track_duration_sec': round(durations_sec.median(), 2)
    }
```

## Интерпретация:  
Среднее полезно для сравнения трекеров на одном видео.  
Медиана устойчива к выбросам: если 99 треков по 5с и 1 трек на 60с, медиана покажет 5с (реальность), а среднее — 5.55с (искажено).

### 4 `id_switches_proxy` (Эвристика для оценки смены ID)  
Без Ground Truth мы не можем точно посчитать ID switches, но можем оценить их эвристически:
```python
def calc_id_switches_proxy(df: pd.DataFrame, iou_thresh: float = 0.5, gap_thresh: int = 3) -> int:
    """
    Эвристика: считаем "подозрительными" события, когда:
    1. Трек A заканчивается в кадре F
    2. Трек B начинается в кадре F+1..F+gap_thresh
    3. IoU между последним боксом A и первым боксом B > iou_thresh
    4. ID у треков разные
    → Вероятный ID switch
    """
    switches = 0
    tracks = {tid: grp for tid, grp in df.groupby('id')}
    
    for tid_a, track_a in tracks.items():
        last_a = track_a.iloc[-1]
        end_frame = last_a['frame']
        bbox_a = np.array([last_a['x1'], last_a['y1'], last_a['x2'], last_a['y2']])
        
        for tid_b, track_b in tracks.items():
            if tid_a == tid_b: continue
            first_b = track_b.iloc[0]
            start_frame = first_b['frame']
            
            # Проверка временной близости
            if not (0 < start_frame - end_frame <= gap_thresh): continue
            
            bbox_b = np.array([first_b['x1'], first_b['y1'], first_b['x2'], first_b['y2']])
            
            # Расчёт IoU
            inter = np.maximum(0, np.minimum(bbox_a[2:], bbox_b[2:]) - np.maximum(bbox_a[:2], bbox_b[:2]))
            inter_area = inter[0] * inter[1]
            area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
            area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
            iou = inter_area / max(1, area_a + area_b - inter_area)
            
            if iou > iou_thresh:
                switches += 1
                
    return switches
```

## Интерпретация:
Абсолютное число зависит от длины видео и количества людей.  
Сравнивайте относительно: если BotSort даёт 12 свитчей, а OC-SORT — 28 на том же видео → BotSort стабильнее.

### `detection_coverage` (Покрытие детекций)
```python
def calc_detection_coverage(df: pd.DataFrame) -> float:
    """
    Отношение фактических детектов к максимально возможным
    (если бы трекер детектил человека в каждом кадре его жизни)
    """
    total_detections = len(df)
    
    # Суммарная "идеальная" длительность всех треков
    stats = df.groupby('id').agg(
        first_frame=('frame', 'min'),
        last_frame=('frame', 'max')
    )
    ideal_detections = (stats['last_frame'] - stats['first_frame'] + 1).sum()
    
    return round(total_detections / max(1, ideal_detections), 3)
```
## Интерпретация:  

| Значение | Что происходит |  
|----------|----------------|
| 0.9–1.0 | ✅ Трекер видит человека почти непрерывно |  
| 0.7–0.9 | ⚠️ Периодические пропуски (окклюзии, тени) |  
| 0.7 | ❌ Трекер часто теряет объект: нужна настройка conf или пост-обработка |  


### Универсальный скрипт: src/metrics_calculator.py

[📄 metrics_calculator.py](src/metrics_calculator.py)

## 🚀 Как использовать в любом проекте
# Базовый запуск

```python
python src/metrics_calculator.py \
  --input_txt outputs/tracks.txt \
  --video videos/test.mp4 \
  --tracker "BotSort+ReID" \
  --output_json outputs/metrics.json \
  --output_csv outputs/metrics.csv
```
# Интеграция в bash-пайплайн

```python
# После запуска трекера:
python src/metrics_calculator.py \
  --input_txt "$TRACKS_TXT" \
  --video "$VIDEO" \
  --tracker "$TRACKER_NAME" \
  --output_json "${OUT_DIR}/${TRACKER_NAME}_metrics.json" \
  --output_csv "${OUT_DIR}/all_metrics.csv"  # Режим дозаписи реализуется отдельно
```
# Интеграция в Python-пайплайн

```python
from metrics_calculator import calculate_all_metrics, format_report

# После получения DataFrame с треками:
metrics = calculate_all_metrics(
    txt_path="outputs/tracks.txt",
    video_path="videos/test.mp4",
    tracker_name="MyCustomTracker"
)

# Использование:
print(format_report(metrics))
if metrics['frag_ratio'] > 3.0:
    print("⚠️ Требуется пост-обработка для снижения фрагментации")
```


Документ создан для внутреннего использования. Версия 1.0. При наличии Ground Truth рекомендуется дополнить метриками MOTChallenge (MOTA, HOTA, IDF1).

