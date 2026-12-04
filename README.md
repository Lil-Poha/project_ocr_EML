# OCR русской рукописи

В репозитории два OCR-подпроекта с отдельными командами и весами.

| Подпроект | Архитектура | Команда | Веса по умолчанию |
|---|---|---|---|
| [Backbone OCR](ml/backbone_ocr/) | ResNet из torchvision + BiLSTM + CTC | `python -m ml.backbone_ocr` | `artifacts/backbone_ocr/` |
| [Custom OCR](ml/custom_ocr/) | Самописная CNN + BiLSTM + CTC | `python -m ml.custom_ocr` | `artifacts/custom_ocr/` |

У обеих моделей общие подготовка данных, алфавит и метрики CER/WER.
Для локального запуска используй окружение с PyTorch, torchvision, OpenCV, pandas
и Pillow. В Windows PowerShell его можно активировать командой `.\venv\Scripts\Activate.ps1`.

## Размеченные данные

[Cyrillic Handwriting Dataset](https://www.kaggle.com/datasets/constantinwerner/cyrillic-handwriting-dataset)
содержит 73 830 изображений русских рукописных слов и коротких фраз с транскрипциями.
Скачай архив через кнопку Download на Kaggle или через настроенный Kaggle CLI.

```powershell
kaggle datasets download -d constantinwerner/cyrillic-handwriting-dataset -p data/raw/kaggle --unzip
python -m ml.data.prepare_kaggle --root data/raw/kaggle
```

В корне распакованного набора должны быть `train.tsv`, `test.tsv` и папки с изображениями.
Подготовка выделяет 10% исходного train для валидации с фиксированным seed,
сохраняет отдельный test и строит общий алфавит из опубликованных транскрипций.
Разбиение на train и val выполняется по изображениям, так как TSV содержит имена файлов и текст.
Для локальной разметки из Excel можно передать свои `--labels` и `--charset`.

## Обучение и распознавание

Стартовый запуск для GTX 1660 Ti с 6 ГБ VRAM использует ResNet18, высоту 32 и батч из четырёх изображений. Первый запуск скачивает веса ImageNet.

```powershell
python -m ml.backbone_ocr --device cuda train --height 32 --batch-size 4 --epochs 1 --limit 256 --out artifacts/backbone_smoke
python -m ml.backbone_ocr --device cuda train --height 32 --batch-size 4 --epochs 10
python -m ml.backbone_ocr --device cuda evaluate --batch-size 4 --checkpoint artifacts/backbone_ocr/best.pt
python -m ml.backbone_ocr predict --checkpoint artifacts/backbone_ocr/best.pt path/to/line.jpg
python -m ml.backbone_ocr predict --checkpoint artifacts/backbone_ocr/best.pt --page path/to/page.jpg
```

По умолчанию устройство выбирается автоматически. При нехватке видеопамяти
снизь `--batch-size` до 2. `best.pt` выбирается по CER на валидации,
а `last.pt` содержит веса последней эпохи. CER и WER выводятся как доли.
Режим `--page` выделяет строки на ровной одноколоночной фотографии и печатает
их сверху вниз. Наклон, сильная перспектива и сложная вёрстка могут приводить
к ошибкам нарезки. Данные Kaggle используются для обучения распознаванию отдельных фрагментов.

Для самописной CRNN доступны те же команды `train`, `evaluate` и `predict`
через `python -m ml.custom_ocr`. Для сравнения используй одинаковые файлы
разметки и одинаковый тестовый split обеих моделей. Веб-сервис пока работает через заглушку.

### Итоговая оценка на данных заказчика

Обучай модель на Kaggle по команде выше. Для отдельной оценки передай
существующую разметку заказчика и её алфавит. `--split all` берёт все строки из
этого CSV независимо от старых меток train, val и test. Предсказания декодируются
по алфавиту весов, а эталонные транскрипции — по алфавиту данных заказчика.

```powershell
python -m ml.backbone_ocr --device cuda evaluate --checkpoint artifacts/backbone_ocr/best.pt --labels data/processed/labels.csv --charset data/processed/charset.json --split all --batch-size 4
```

## Исходный план команды


## Задачи
### [Никита](https://github.com/nickvlasov1) - Данные и Dataset 
- [x] Скрипт сборки `labels.csv` (путь к картинке, текст) из Excel (`data/raw/teacher/`) и папок (`data/raw/dataset/32_1`, `32_2`, ...)
- [x] Проверить глазами 20-30 случайных пар «картинка, текст»
- [x] Почистить текст: двойные пробелы, пробелы по краям, странные символы
- [x] Алфавит `charset`: **blank = 0**, символы с 1, пробел входит
- [x] Статистика: длины текстов, ширины картинок после ресайза
- [x] Разбиение train / val / test (по авторам, если известны), общее для всех моделей
- [x] Класс `Dataset`: серый, ресайз по высоте с сохранением пропорций, нормализация, текст в номера
- [x] `collate_fn`: паддинг по ширине, возврат длин текстов и реальных ширин картинок
- [ ] Аугментации (позже)

**Отдаёт другим:** `labels.csv`, `charset`, готовые `train/val/test`, `Dataset`.

### [Даня](https://github.com/Lil-Poha) - Своя модель и обучение
- [x] `cnn.py` (готово, выход `(B, 1024, 1, W/4)`)
- [x] `rnn.py`: BiLSTM, `input_size=1024`
- [x] `crnn.py`: `squeeze(2)`, `permute`, BiLSTM, линейный слой на размер алфавита, `log_softmax`
- [ ] Обёртка над CTC loss
- [ ] Greedy-декодирование (схлопнуть повторы, убрать blank)
- [ ] Метрики CER и WER
- [ ] Цикл обучения `train.py`, сохранение `best.pt` и `last.pt` (веса, алфавит, параметры)
- [ ] yaml-конфиги в `ml/configs/`

**Отдаёт другим:** общий формат выхода модели, `train.py`, метрики, формат checkpoint.

### [Паша](https://github.com/Vesh322) - Готовый backbone
- [ ] Взять предобученный ResNet из `torchvision`
- [ ] Адаптировать вход: серая картинка в 3 канала или замена первого слоя
- [ ] Адаптировать сжатие по ширине: в последних стадиях шаг `(2, 1)`, чтобы ширина сжималась примерно в 4 раза
- [ ] Посчитать число каналов на выходе и подставить в BiLSTM
- [ ] Заморозка и разморозка backbone
- [ ] Проверка форм на `torch.randn`

**Отдаёт другим:** модель с тем же выходом, что у своей CRNN, чтобы `train.py` работал без изменений.

### [Алекс](https://github.com/AlexPlay0) - TrOCR
- [ ] Подключить TrOCR из `transformers`
- [ ] Проверить, как он работает с кириллицей (готовые веса в основном английские)
- [ ] При необходимости дообучить на вашем датасете
- [ ] Прогнать на общем `test`, посчитать CER и WER тем же кодом метрик
- [ ] Свой препроцессинг (его процессор сам готовит картинки)

**Отдаёт другим:** CER и WER для сравнения.

### [Максим](https://github.com/Kyosumi) - Сервис и инфраструктура
- [x] Заглушки `recognizer`, `gateway`, `frontend` (возвращают фиксированный текст)
- [x] `docker-compose.yml`
- [x] `README.md`, зависимости сервисов (`services/*/requirements*.txt`)
- [ ] Позже: нарезка листа на строки, подключение реальной модели

**Отдаёт другим:** организацию работы, готовый каркас сервиса.

### ⏳ Кто кого ждёт

| Кто | Может начать сразу | Ждёт | Что именно |
|-----|--------------------|------|------------|
| 🗂 **Никита** Данные | `labels.csv`, алфавит, статистика | никого | |
| 🗂 **Никита** Dataset | структура класса, ресайз на одной картинке | **Никита** (сам себя) | `labels.csv` и `charset` для реального запуска |
| 🧠 **Даня** Модель | `rnn.py`, `crnn.py` на `torch.randn` | никого | |
| 🧠 **Даня** Обучение | CTC, метрики, цикл на случайных тензорах | **Никита** | `Dataset` и `collate_fn` для настоящего обучения |
| 🧱 **Паша** Backbone | подбор слоёв, проверка форм на `torch.randn` | **Даня** | `rnn.py` и `crnn.py` (голова модели), затем `train.py` для обучения |
| 🤖 **Алекс** TrOCR | загрузка модели, проба на нескольких картинках | **Никита** | общий `test` и `charset` для честного сравнения |
| 🤖 **Алекс** TrOCR | | **Даня** | код метрик CER и WER |
| 🌐 **Максим** Сервис | заглушки, docker, README, Issues | никого | |
| 🌐 **Максим** Сервис | | **Даня** | формат `best.pt` и класс модели, когда нужно подключить реальную модель |

### 🔌 Интерфейсы (договориться до старта)

1. **Dataset отдаёт** тензор `(1, H, W)` и текст как список номеров символов. После `collate_fn`: `(B, 1, H, W)`, тексты, длины текстов, длины картинок.
2. **Алфавит:** blank = 0, символы с 1, пробел входит, один общий файл.
3. **Все CRNN-модели** (своя и с backbone) отдают `(W', B, число_символов)` в виде log-вероятностей. Это формат CTC loss в PyTorch.
4. **TrOCR** имеет свой интерфейс (генерация текста), но метрика общая: CER считается по строкам.
5. **Checkpoint:** словарь из `state_dict`, алфавита и параметров архитектуры.
6. **Один split train / val / test** для всех моделей, иначе результаты нельзя сравнивать.

## Структура репозитория

- `ml/backbone_ocr/` — адаптированный ResNet и CRNN.
- `ml/custom_ocr/` — самописная CNN и CRNN.
- `ml/models/` — общий BiLSTM и совместимые импорты архитектур.
- `ml/data/` — подготовка Excel и Kaggle, алфавит, Dataset и нарезка страниц.
- `ml/ocr_cli.py` — обучение CTC, метрики, загрузка весов и распознавание.
- `data/` — исходные данные и обработанная разметка.
- `artifacts/` — веса локальных запусков.
- `services/` — frontend, gateway и recognizer.
- `tests/` — проверки OCR.

## Запуск сервиса
Нужен запущенный Docker Desktop. Из корня репозитория:
```bash
docker compose up --build
```
Страница откроется на http://localhost:8080. Подробнее о сервисах, API и подключении модели: [services/README.md](services/README.md).

##### все файлики берем с ссылки на гугл диск: https://drive.google.com/drive/folders/1m7H9DdBshbU5kfc2z2RCEeGbs3mZVwzD

## Литература 
**Обязательно к прочтению**

https://habr.com/ru/articles/720614/ - Архитектура проекта

https://www.youtube.com/watch?v=4hUT7B_knSA - Круто, про обработку изображений в различных слоях, там все ролики полезные

