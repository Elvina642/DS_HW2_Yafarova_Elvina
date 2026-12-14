# Детекция дорожных знаков (A2)

Обучен YOLO-детектор дорожных знаков на кадрах с регистратора или дорожной фото- и видеосъёмки. Модель локализует и классифицирует 4 категории: `prohibitory`, `warning`, `mandatory`, `informational`. На test: mAP50-95 = 0.669, mAP50 = 0.874.

Модель должна работать в реалистичных условиях движения: разное освещение и погода, знак крупно и мелко в кадре. Для проверки качества — своя разметка на val/test и финальная оценка на test один раз; для демонстрации — короткое видео с рамками.

Классы взяты по типу знака:
| id | Класс | Категория | Описание |
|----|--------|-----------|----------|
| 0 | `prohibitory` | запрещающие | Красный круг / запрет движения, остановка, обгон, ограничение скорости и др. |
| 1 | `warning` | предупреждающие | Треугольник (или ромб в других стандартах): опасность, пешеходы, поворот, неровности |
| 2 | `mandatory` | предписывающие | Синий круг: обязательное направление, круговое движение и т.п. |
| 3 | `informational` | информационные | Указатели, сервисы, направления, информационные щиты |

При работе с небольшим датасетом дорожных знаков, собранным из разных стран, выбор четырёх базовых функциональных классов сделан, чтобы не дробить выборку. В разных регионах стандарты оформления отличаются: знаки одной категории могут иметь разную форму и цвет (например, предупреждающие — белый треугольник с красной каймой, жёлтый треугольник или жёлтый ромб). На таком малом объём данных большее количество категорий дали бы сильный дисбаланс, меньше количества примеров для редких локальных знаков и риск переобучения. Поэтому пока остановилась на 4 базовых классах. 

---

## Данные

**Источники**. Открытые датасеты Roboflow Universe:

1. [Traffic Signs](https://universe.roboflow.com/traffic-7yixa/traffic-signs-gagqf). Крупный набор для детекции знаков: порядка 10 тысяч кадров, 48 узких классов, лицензия CC BY 4.0. Готовые рамки после сведения к четырём типам шли в train.

2. [Traffic Signs and Traffic Lights](https://universe.roboflow.com/traffic-signs-detection-aojvk/traffic-signs-and-traffic-lights). Датасет под YOLO со знаками и светофорами в духе алжирской разметки, ориентир на ADAS. Около 6.9 тысяч кадров, 47 классов: предупреждающие, запрещающие, предписывающие, информационные плюс светофоры. Данные правили и дополняли съёмкой с дорог, роликов и Street View. Лицензия CC BY 4.0. У нас использовались кадры со знаками, готовые метки в основном в train.

3. [Day and Night Traffic Sign](https://universe.roboflow.com/bhumika-jain-p/day-and-night-traffic-sign). Набор детекции знаков при разном освещении, день и ночь. Около 2.1 тысячи кадров, лицензия CC BY 4.0. Кадры после ручной проверки и разметки шли в том числе в val и test.

**Объём и деление**. Всего 500 снимков, разделение 70% train, 15% val, 15% test по источникам. дедупликация по dHash: удалено 2 дубля. 

| Часть | Снимков | Пустых (без знаков) |
|-------|--------:|--------------------:|
| train | 403 | 30 |
| val | 49 | 9 |
| test | 48 | 9 |

Доля пустых кадров около 10%.

Объекты по классам:

| Класс | train | val | test |
|-------|------:|----:|-----:|
| prohibitory | 314 | 11 | 24 |
| warning | 150 | 35 | 19 |
| mandatory | 312 | 14 | 10 |
| informational | 257 | 15 | 19 |

![Превью разметки train](reports/figures/preview_train.jpg)

*Превью разметки train*

![Превью разметки val](reports/figures/preview_val.jpg)

*Превью разметки val*

![Превью разметки test](reports/figures/preview_test.jpg)

*Превью разметки test*

![Рисунок 1. Распределение размеров рамок](reports/figures/07_box_size_hist.png)

*Рисунок 1. Распределение размеров рамок*

Эквивалентный размер рамки при масштабе к 640; медиана около 42 px. Много относительно мелких знаков — поэтому в обучении использовался `imgsz=1024`.

**Процесс разметки.** Вручную размечено 323 снимка; val и test собраны только из кадров с ручной разметкой. Затрачено около 6 часов. Доля черновых рамок, которые пришлось исправить или удалить, около 34%.

### Цитирование источников

```bibtex
@misc{traffic-signs-gagqf_dataset,
  title = { Traffic Signs Dataset },
  type = { Open Source Dataset },
  author = { Traffic },
  howpublished = { \url{ https://universe.roboflow.com/traffic-7yixa/traffic-signs-gagqf } },
  url = { https://universe.roboflow.com/traffic-7yixa/traffic-signs-gagqf },
  journal = { Roboflow Universe },
  publisher = { Roboflow },
  year = { 2026 },
  month = { mar },
  note = { visited on 2026-12-14 },
}

@misc{traffic-signs-and-traffic-lights_dataset,
  title = { Traffic Signs and Traffic Lights Dataset },
  type = { Open Source Dataset },
  author = { Traffic Signs Detection },
  howpublished = { \url{ https://universe.roboflow.com/traffic-signs-detection-aojvk/traffic-signs-and-traffic-lights } },
  url = { https://universe.roboflow.com/traffic-signs-detection-aojvk/traffic-signs-and-traffic-lights },
  journal = { Roboflow Universe },
  publisher = { Roboflow },
  year = { 2024 },
  month = { jul },
  note = { visited on 2026-12-14 },
}

@misc{day-and-night-traffic-sign_dataset,
  title = { Day and Night Traffic Sign Dataset },
  type = { Open Source Dataset },
  author = { bhumika-jain-p },
  howpublished = { \url{ https://universe.roboflow.com/bhumika-jain-p/day-and-night-traffic-sign } },
  url = { https://universe.roboflow.com/bhumika-jain-p/day-and-night-traffic-sign },
  journal = { Roboflow Universe },
  publisher = { Roboflow },
  year = { 2024 },
  month = { mar },
  note = { visited on 2026-12-14 },
}
```
---

## Установка

```bash
git clone https://github.com/Elvina642/DS_HW2_Yafarova_Elvina.git
cd DS_HW2_Yafarova_Elvina
pip install -r requirements.txt
```

## Датасет

Готовый набор лежит архивом `data/signs_yolo.zip`. Распакуйте в `data/signs_yolo/`:

```bash
mkdir -p data/signs_yolo
unzip data/signs_yolo.zip -d data/signs_yolo
```

Сборка из пула разметки:

```bash
cd src/labeling/labeling
python prepare_dataset.py --pool ../../../pool --out ../../../data/signs_yolo --group smart --zip --force
```

Ручная разметка:

```bash
cd src/labeling/labeling
python label_tool.py --src <папка_с_кадрами> --out ../../../pool --names prohibitory,warning,mandatory,informational --resume
```

## Обучение

Открыть `notebooks/yolo_traffic_sign_detection.ipynb`, загрузить `data/signs_yolo.zip`, выполнить ячейки по порядку.

Через CLI (финальная конфигурация):

```bash
yolo detect train model=yolo11n.pt data=data/signs_yolo/data.yaml imgsz=1024 epochs=30 batch=32 seed=0 fliplr=0 project=runs name=y11n_seed0
```

## Оценка на test

```bash
yolo detect val model=weights/best.pt data=data/signs_yolo/data.yaml split=test imgsz=1024 plots=True
```

## Экспорт

```bash
yolo export model=weights/best.pt format=onnx imgsz=1024
```

## Демо

```bash
yolo detect predict model=weights/best.pt source=<video.mp4> imgsz=1024 conf=0.25 save=True
```

Веса: `weights/best.pt`. Лог обучения: `runs/y11n_seed0/`. Графики: `reports/figures/`.

---

## Модель

**Архитектура:** YOLO11n (Ultralytics), детекция, предобучение на COCO. Число параметров финального чекпоинта: ≈ 2.61 млн (`weights/best.pt`).

**Конфигурация обучения**
Run: `y11n_seed0`. Полный список параметров: `runs/y11n_seed0/args.yaml`:

| Параметр | Значение |
|----------|----------|
| weights | `yolo11n.pt` (COCO) |
| imgsz | 1024 |
| epochs | 30 |
| batch | 32 |
| optimizer | auto |
| seed | 0 |
| patience | 100 |
| cos_lr | false |
| warmup_epochs | 3 |
| device | GPU |
| workers | 4 |
| cache | true |

**Аугментации:**

| Параметр | Значение |
|----------|----------|
| mosaic | 1.0 |
| mixup | 0.0 |
| hsv_h / hsv_s / hsv_v | 0.015 / 0.7 / 0.4 |
| degrees | 0.0 |
| translate | 0.1 |
| scale | 0.5 |
| fliplr | **0.0** |
| flipud | 0.0 |
| close_mosaic | 10 |

Лестница дополнительно проверяла 60/100 эпох, YOLO11s, YOLO26n, `cos_lr=True`; по правилу шума шаги не приняты, в финале осталась база выше.

---

## Метрики и сравнения

Обучение с нуля на архитектуре YOLO11n без весов COCO дало val mAP50-95 = 0.306. Та же сеть с предобучением COCO при сиде 0 достигла 0.538. Разрыв подтверждает, что для финальной модели нужны веса COCO; прогон с нуля оставлен только как сравнение.

Базовую конфигурацию обучили с двумя сидами. На val получили mAP50-95 = 0.5382 и 0.5531; модуль разницы 0.0149 принят за порог шума. Все последующие шаги лестницы оценивались относительно базы: прирост считался значимым только если он больше этого порога. Ни один шаг порог не превысил, поэтому чемпионом осталась базовая модель:

| Шаг | Что изменили | val mAP50-95 | Решение |
|-----|----------------|-------------:|---------|
| y11n_scratch | без весов COCO | 0.3062 | сравнение |
| y11n_seed0 / seed1 | YOLO11n, COCO, 30 эпох, imgsz=1024, fliplr=0 | 0.5457 ± 0.0075 | база |
| y11n_60ep | 60 эпох вместо 30 | 0.5503 | не берём (+0.0121 ≤ 0.0149) |
| y11s | YOLO11s | 0.5453 | не берём (+0.0071 ≤ 0.0149) |
| y26n | YOLO26n | 0.5318 | не берём (−0.0064 ≤ 0.0149) |
| y11n_cos | cos_lr=True | 0.5349 | не берём (−0.0033 ≤ 0.0149) |
| y11n_100ep | 100 эпох | 0.5494 | не берём (+0.0112 ≤ 0.0149) |

![Рисунок 2. Лестница улучшений, val mAP50-95](reports/figures/02b_ladder_map.png)

*Рисунок 2. Лестница улучшений, val mAP50-95*

Лучше так — текст сразу над своим рисунком, без забегания вперёд:

---

Зависимость качества от объёма обучающей выборки показана на рисунке 3. На той же конфигурации, что и база, модель обучили на 25%, 50% и 100% train. Val mAP50-95 вырос с 0.436 до 0.498 и 0.537: данные ещё дают прирост, плато не достигнуто.

![Рисунок 3. val mAP50-95 от доли train](reports/figures/03_data_fraction.png)

*Рисунок 3. val mAP50-95 от доли train*

Аугментации брались из настроек Ultralytics по умолчанию, кроме горизонтального отражения: для знаков выставлено `fliplr=0`. Отдельно проверили косинусное расписание learning rate; шаг не приняли — прирост на val не превысил шум сидов.

Кривые обучения финального прогона — на рисунке 4. Смотрели box, cls и dfl loss на train и val, а также mAP50 и mAP50-95 по эпохам. Loss падает, метрики на val к концу обучения выходят на плато.

![Рисунок 4. Кривые loss и mAP по эпохам](reports/figures/01b_train_curves_box_cls_dfl_map.png)

*Рисунок 4. Кривые loss и mAP по эпохам*

Для test отдельно построили кривую precision–recall и зависимость F1 от порога уверенности — рисунки 5 и 6.

![Рисунок 5. Precision–Recall на test](reports/figures/05_BoxPR_curve.png)

*Рисунок 5. Precision–Recall на test*

![Рисунок 6. F1–Confidence на test](reports/figures/05_BoxF1_curve.png)

*Рисунок 6. F1–Confidence на test*

Матрица ошибок по классам — на рисунке 7, нормированный вариант — на рисунке 8. Сильнее всего проседает informational: часть знаков модель не находит или путает с соседними типами.

![Рисунок 7. Confusion matrix на test](reports/figures/05_confusion_matrix.png)

*Рисунок 7. Confusion matrix на test*

![Рисунок 8. Confusion matrix на test, нормированная](reports/figures/05_confusion_matrix_normalized.png)

*Рисунок 8. Confusion matrix на test, нормированная*

---

## Анализ ошибок

На test при пороге уверенности 0.25 и IoU 0.5 получены такие счётчики:

| Класс | TP | FP | FN |
|-------|---:|---:|---:|
| prohibitory | 18 | 2 | 6 |
| warning | 19 | 3 | 0 |
| mandatory | 10 | 4 | 0 |
| informational | 10 | 1 | 9 |

Сильнее всего страдает **informational**: 9 пропусков при 10 верных срабатываниях — низкий recall. Гипотеза: информационные щиты разнообразнее по форме и цвету между странами источника, часто мельче в кадре и ближе к фону дороги, чем круги и треугольники. Модель либо не ставит рамку, либо относит объект к prohibitory или mandatory.

У **mandatory** все объекты найдены, но есть лишние рамки. Гипотеза: синие круги путаются с похожими элементами и соседними знаками в плотных группах на столбе.

У **prohibitory** заметны пропуски. Гипотеза: мелкий красный круг на дальнем плане при сильном размытии или засвете; часть ошибок — неточная рамка на границе IoU.

**Warning** почти без пропусков: форма треугольника устойчива даже ночью.

Типичные кадры с наибольшим числом ошибок — на рисунке 9: днём скопление знаков на одном столбе даёт пересекающиеся предсказания и путаницу классов; ночью остаются уверенные warning и prohibitory, но мелкие информационные пропадают. Дополнительные примеры предсказаний на test — рисунки 10 и 11.

Разбор около двадцати ошибок по категориям:

| Категория | Оценка числа | Комментарий |
|-----------|-------------:|-------------|
| пропуск мелкого объекта | ~8–10 | в основном informational и дальний prohibitory |
| путаница классов | ~4–5 | informational ↔ mandatory / prohibitory в группах знаков |
| ложная рамка на фоне | ~3–4 | FP у mandatory и warning |
| неточная рамка | ~2–3 | IoU на границе порога |
| пропуск перекрытого | ~1–2 | знак за веткой или другим щитом |
| ошибка разметки | редко | на worst-кадрах явных кейсов мало |


![Рисунок 9. Кадры test с наибольшим числом ошибок](reports/figures/04_worst_errors.png)

*Рисунок 9. Кадры test с наибольшим числом ошибок*

![Рисунок 10. Примеры предсказаний на test](reports/figures/06_val_batch0_pred.jpg)

*Рисунок 10. Примеры предсказаний на test*

![Рисунок 11. Примеры предсказаний на test](reports/figures/06_val_batch1_pred.jpg)

*Рисунок 11. Примеры предсказаний на test*

---

## Финальная демонстрация

Видео около 45 секунд с рамками и уверенностью модели: склейка двух роликов с Pexels, инференс `yolo11n`, `imgsz=1024`, `conf=0.25`.

Ссылка: [demo_dashcam_45s.avi](https://github.com/Elvina642/DS_HW2_Yafarova_Elvina/releases/download/v1.0-demo/demo_dashcam_45s.avi) ([страница релиза](https://github.com/Elvina642/DS_HW2_Yafarova_Elvina/releases/tag/v1.0-demo)).

Источники исходного видео:
- https://www.pexels.com/video/dash-cam-view-of-the-road-5921059/
- https://www.pexels.com/video/cars-traveling-on-expressway-5382495/

---

## Выводы

1. **Сработало.** Предобучение COCO, `imgsz=1024` и отключение `fliplr` дали рабочий детектор: на test mAP50-95 = 0.669, mAP50 = 0.874. Два сида задали честный порог шума; без него легко было бы принять слабые шаги лестницы.

2. **Не сработало.** Увеличение эпох, переход на YOLO11s / YOLO26n и `cos_lr` не превысили шум на val — чемпионом осталась база. Слабое место — informational: низкий recall из‑за разнообразия щитов и мелких объектов в кадре.

3. **Дальше.** Пересмотрела бы датасет и добрала ручную разметку по редким и слабым классам, в первую очередь informational, а также увеличила бы число кадров с мелкими знаками на дальнем плане. После этого снова сравнила бы 25%, 50% и 100% train: кривая объёма ещё растёт, значит дополнительная разметка может поднять mAP.
