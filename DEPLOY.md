# Этап 4 — развёртывание РГР

## Предварительные условия

Папки этапов называются src/stage1, src/stage2, src/stage3.
Общие config.py и features.py находятся непосредственно в src.
Должны быть выполнены этапы 1–3; нужны data/train.csv, data/test.csv,
data/stage02_predictions.csv, reports/stage02_manifest.json,
reports/stage02_cv.csv и reports/stage03_architectures.csv.
Исходный datasets/ai4i2020.csv не удаляем. SECOM не используется.

Docker Desktop запущен, режим Linux containers. На новом устройстве
восстанавливать Windows-venv не потребуется. Для одновременных сервисов
и Spark рекомендуется выделить Docker не менее 8 ГБ ОЗУ. Для полного
теста Spark нужно примерно 3 ГБ свободного места дополнительно к образам.
Все веб-интерфейсы доступны только через localhost; пароли учебные.

В корневом .gitignore добавьте строку dvc_storage/ и убедитесь, что
artifacts/, data/, models/, .venv/ и *.tar не попадают в Git.
DVC автоматически добавит /versioned; не игнорируйте versioned.dvc и .dvc/config.

## 1. Сборка и запуск локальных сервисов

PowerShell в корне РГР:

```powershell
New-Item -ItemType Directory -Force data, models, reports, artifacts, artifacts/mlflow, dvc_storage | Out-Null
docker version
docker compose config --services
docker compose up -d --build postgres mlflow airflow-init airflow-scheduler airflow-webserver api
docker compose ps -a
```

Первый запуск требует скачивания образов и библиотек. airflow-init
должен завершиться с кодом 0, PostgreSQL и MLflow — healthy,
scheduler/webserver/API — Up. API до первой публикации модели
возвращает 503: это намеренное поведение.

Интерфейсы:
- Airflow: http://127.0.0.1:8082, локальный логин/пароль airflow/airflow.
- MLflow: http://127.0.0.1:5001
- FastAPI Swagger: http://127.0.0.1:8000/docs

При ошибках:

```powershell
docker compose logs --tail 100 airflow-init airflow-scheduler airflow-webserver mlflow api
```

## 2. Airflow: успешный запуск и проверка отказа

В интерфейсе Airflow откройте DAG rgr_diagnostics, если нужно включите DAG,
запустите его вручную (Trigger DAG) с пустой конфигурацией {}.
Дождитесь success всех пяти задач. При отсутствии DAG подождите регистрации
и проверьте ошибки импорта:

```powershell
docker compose exec airflow-scheduler airflow dags list-import-errors
docker compose exec airflow-scheduler airflow dags list
```

Сервис проверяется в PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

В Swagger POST /predict можно проверить следующий пример:

```json
{
  "product_type": "L",
  "air_temperature_k": 300.0,
  "process_temperature_k": 310.0,
  "rotational_speed_rpm": 1500,
  "torque_nm": 40.0,
  "tool_wear_min": 100
}
```

Ответ содержит вероятность, класс и версию модели. Категория X или
отрицательный износ возвращают HTTP 422.

Затем выполните отдельный ручной запуск того же DAG с конфигурацией:

```json
{"force_validation_failure": true}
```

Задача validate_candidate должна завершиться failed, publish_model —
не выполниться. Снова запросите /health и убедитесь, что версия осталась
прежней. Это контролируемый тест защиты от публикации, а не случайный сбой.
Не запускайте ещё один успешный DAG до формирования отчёта, иначе изменится
активная версия и проверка доказательств отказа попросит повторить тест.

MLflow показывает четыре классических и три нейросетевых запуска,
импортированных из фактических таблиц, плюс проверки кандидатов.
Результаты задним числом не выдаются за заново выполненное обучение.

## 3. Spark: измерение обработки объёма больше лимита памяти

```powershell
docker compose build spark
docker compose run --rm spark python -m src.stage4.spark_benchmark --size-mib 64 --smoke
docker compose run --rm spark
```

Первая команда запуска — короткая проверка; последняя — полный тест.
Ограничение памяти контейнера 2 GiB, размер CSV не менее 2304 MiB.
Вход формируется повторением записей AI4I только для нагрузочного теста;
на этих копиях модели НЕ обучаются. Обработка выполняется без toPandas()
и без сборки всех строк в память Python. Временные CSV автоматически
удаляются, остаётся reports/stage04_spark.json с фактическими замерами.
Не заменяйте полный замер коротким smoke-тестом. Если Spark завершился
ошибкой, смотрите лог и доступную Docker память/диск.

## 4. DVC: снимок данных и версии модели

```powershell
docker compose build dvc
docker compose run --rm dvc init
docker compose run --rm dvc remote add -d localstore dvc_storage
docker compose run --rm --entrypoint python dvc -m src.stage4.versioning
```

Если DVC уже инициализирован, пропустите init, если remote уже добавлен —
remote add. Скрипт проверяет хеши, копирует исходный CSV, опубликованную
модель и манифест в versioned/, выполняет dvc add и dvc push.
В Git сохраняется versioned.dvc, а данные и модель — в dvc_storage/.
Это локальный remote, его необходимо перенести или заменить общим сервером.
Снимок хранит проверенную версию, но не публикует модель в API автоматически.

## 5. Финальная интеграционная проверка и отчёт

Убедитесь, что выполнены успешный и намеренно неуспешный DAG, полный Spark-тест
и DVC-снимок действующей модели, а сервисы работающие.

```powershell
docker compose run --rm --no-deps api python -m src.stage4
```

Будут выполнены 30 HTTP-запросов, проверка HTTP 422, проверка сохранённых
доказательств отказа публикации и наличия экспериментов MLflow. В reports/
появятся stage04.md, stage04_api.json и три рисунка stage04.
Отчёт не создаётся с вымышленными результатами при отсутствии обязательных проверок.

## 6. Перенос проекта

### Если на другом компьютере есть интернет

Перенесите код, datasets/, data/, models/, reports/, artifacts/,
versioned.dvc и dvc_storage/ (также .dvc/config). На новом ПК:
docker compose up -d --build. Airflow создаёт отдельную БД локально;
MLflow и активный релиз сохраняются в artifacts/. При необходимости
перенесите историю Airflow отдельно через резервную копию PostgreSQL.

### Без интернета

После того, как все нужные образы построены:

```powershell
docker image save -o ..\rgr-images.tar rgr-api:1.0 rgr-airflow:1.0 rgr-mlflow:1.0 rgr-spark:1.0 rgr-dvc:1.0 postgres:16
docker compose down
```

Перенесите TAR и проект с данными, reports, artifacts и DVC-хранилищем.
На новом компьютере из корня проекта:

```powershell
docker image load -i ..\rgr-images.tar
docker compose up -d --no-build --pull never
```

Архитектура образов должна поддерживаться новым Docker.
Обычный docker compose down НЕ удаляет PostgreSQL volume; команда
down -v удаляет именованные тома, не используйте её без необходимости.

### Повторение этапов 1–3 на чистом устройстве

Если промежуточные data/ и models/ не перенесены, можно выполнить их
в отдельном контейнере с CPU PyTorch. Обязательно сохранить исходный датасет.

```powershell
docker compose build research
docker compose run --rm research python -m src.stage1
docker compose run --rm research python -m src.stage2
docker compose run --rm research python -m src.stage3
```

При переносе без интернета для этих команд также сохраните rgr-research:1.0
в архив образов. На этапе 4 не нужно запускать research для уже готовых
выборок и результатов.

## 7. Git

```powershell
git add src/stage4/ service/ airflow/ docker/ compose.yaml .dockerignore requirements-stage4.txt DEPLOY.md reports/ .gitignore
git add .dvc/ .dvcignore versioned.dvc
git status
git commit -m "Stage 04: production pipeline, API, Spark, MLflow and DVC"
git pull --rebase origin main
git push origin main
```
