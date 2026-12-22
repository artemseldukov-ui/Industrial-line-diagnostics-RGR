# Сравнительная диагностика производственных линий

Расчётно-графическая работа по дисциплине «Основы программирования систем искусственного интеллекта на языке Python».

Цель проекта — классификация состояния оборудования (норма или отказ) по технологическим параметрам и сравнение качества диагностики для различных групп продукции L, M и H на основе набора данных AI4I 2020 (https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip)

## Запуск

Требуется Python 3.11. 

Из корневой папки проекта выполните команды (Windows, PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
python -m src.stage1
python -m src.stage2
python -m src.stage3

# Сборка и запуск контейнеров
docker compose up -d --build postgres mlflow airflow-init airflow-scheduler airflow-webserver api
# Проверка контейнеров
docker compose ps -a
# Адреса:
- Airflow: http://localhost:8082 — логин и пароль airflow.
- MLflow: http://localhost:5001
- FastAPI: http://localhost:8000/docs
# PySpark активация
docker compose build spark
# DVC сборка и инициализация
docker compose build dvc
docker compose run --rm dvc init
# DVC - локальное хранилище
docker compose run --rm dvc remote add -d localstore dvc_storage
# DVC - сохранение версии модели и данных
docker compose run --rm --entrypoint python dvc -m src.stage4.versioning
# Проверка результата
docker compose run --rm dvc status
```

Результаты подготовки и разведочного анализа сохраняются в папках `data/` и `reports/`.

## Возможности

- Разведочный анализ и подготовка данных.
- Сравнение классических алгоритмов машинного обучения.
- Разработка и исследование нейронных сетей.
- Прогнозирование отказов через FastAPI.
- Обработка больших данных с использованием PySpark.
- Автоматизация обучения через Apache Airflow.
- Учёт экспериментов в MLflow.
- Версионирование данных и моделей через DVC.

## Запуск

Необходимо установить Docker с поддержкой Docker Compose.

Из корневого каталога проекта выполнить:

```bash
docker compose up -d --build
```

Подробная инструкция по развёртыванию и воспроизведению результатов находится в DEPLOY.md.

## Остановка

```bash
docker compose down
```

# Запуск на другом ПК

docker image load -i ..\rgr-images.tar
docker compose up -d --no-build --pull never