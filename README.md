# Генерация текстового описания изображения

Выполнила: Митяева Дарья, 3823Б1ФИ2.

Дисциплина: Разработка и внедрение моделей машинного обучения.

## Данные и модели

Источник: [Flickr8k](https://huggingface.co/datasets/intro/flickr8k).
Версии DVC: `dataset-v1` — 2000 изображений, `dataset-v2` — 4000 изображений.
В финальной версии 2800/600/600 изображений в train/dev/test.
Сравниваются ResNet18 + LSTM и ResNet18 + GRU, кодировщик заморожен.
Идентификатор DVC: `783387f27643f94b292581d3f9e8732a.dir`. Серия MLflow: `1ddd19ddb34a`.

## Результаты

Выбранная модель: ResNet18 + GRU, формат INT8.

| Модель | BLEU-1 dev | BLEU-4 dev | METEOR-stem dev |
| --- | ---: | ---: | ---: |
| GRU | 0.5327 | 0.1429 | 0.3327 |
| LSTM | 0.5287 | 0.1388 | 0.3336 |

| Формат | BLEU-4 dev | Размер, МиБ | Медиана, мс |
| --- | ---: | ---: | ---: |
| FP32 | 0.1429 | 51.38 | 17.27 |
| INT8 | 0.1375 | 19.53 | 14.52 |

Тест: BLEU-1 = 0.5281, BLEU-4 = 0.1372, METEOR-stem = 0.3394.

METEOR вычислен без словаря синонимов. В варианте INT8 квантизирован кодировщик, декодировщик FP32. Время — полный цикл ONNX-генерации без чтения изображения.

## Воспроизведение

Открыть ноутбук `.ipynb` в Jupyter / VS Code с Python 3.12. Требуются Git и доступ к источникам данных, библиотек и весов ResNet18. Выполнить ячейки последовательно. При повторном запуске обучение создаёт новую серию MLflow. Зависимости установите в `.venv` до запуска ядра: `python -m pip install -r requirements.txt`. Для BLIP требуется отдельное окружение (см. ниже). Сохранённые исправления разметки лежат в `docs/annotation_changes.json`.

MLflow (из корня проекта):

```sh
mlflow ui --backend-store-uri ./data/mlflow_tracking
```

## Запуск приложения

```sh
python -m pip install -r requirements.txt
python -m uvicorn deployment.app.main:app --host 127.0.0.1 --port 8000
```

Или Docker:

```sh
docker build -t image-captioning-mityaeva ./deployment
docker run --rm -p 127.0.0.1:8000:8000 -v caption-hf-cache:/hf_cache image-captioning-mityaeva
```

Открыть http://127.0.0.1:8000. Для API также доступна страница `/docs`.

## Структура

- Ноутбук — подготовка данных, DVC, разметка, обучение, MLflow, ONNX, проверка API.
- `deployment/app/bundle/` — выбранные ONNX-модели и метаданные.
- `deployment/` — приложение и Dockerfile.
- `docs/` — результаты, история указателей DVC и исправления.

Изображения Flickr8k, локальная база MLflow и кеши не включены в Git. `docs/dataset-history.bundle` содержит историю указателей, для DVC pull требуется соответствующее отдельное хранилище объектов. Генерация может содержать неточные детали и общие фразы; модель обучалась на ограниченном англоязычном наборе фотографий.

## Дополнительные эксперименты

Сравнение на 600 валидационных изображениях.

| Способ | BLEU-1 | BLEU-4 | METEOR-stem | Повторы, % |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 0.5251 | 0.1375 | 0.3311 | 16.67 |
| Beam-3 | 0.5615 | 0.1542 | 0.3325 | 0.00 |
| BLIP | 0.7192 | 0.2785 | 0.4650 | 0.00 |

На сайте можно выбрать Greedy Search, Beam Search или BLIP. BLIP используется по умолчанию и является внешней предобученной моделью Salesforce/blip-image-captioning-base. Пересечение её данных предобучения с Flickr8k не проверено. Все три варианта могут ошибаться. INT8 относится только к кодировщику ResNet18, а не к BLIP.

Для запуска BLIP локально на Windows в корне проекта (Python 3.12):

```powershell
python -m venv .venv-blip
.\.venv-blip\Scripts\python.exe -m pip install -r requirements-blip.txt
.\.venv\Scripts\python.exe -m uvicorn deployment.app.main:app --host 127.0.0.1 --port 8000
```

Веса BLIP не включены в репозиторий. Первый запрос требует доступа к Hugging Face, если веса ещё не кешированы. В Docker используется CPU и том `caption-hf-cache`. Метрики трёх вариантов относятся к валидации, тестовые метрики в основном разделе — к первоначальной модели с Greedy Search.

## Демонстрация работы приложения

Сравнение трёх способов генерации текстового описания
на одном изображении.

| Greedy Search | Beam Search | BLIP |
|---|---|---|
| ![Greedy Search](docs/screenshots/greedy.png) | ![Beam Search](docs/screenshots/beam.png) | ![BLIP](docs/screenshots/blip.png) |

На данном изображении наиболее точное описание
сгенерировала модель BLIP.
