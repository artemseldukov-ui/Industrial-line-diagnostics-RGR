"""Последовательный конвейер публикации модели."""
from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator

ENV = {
    "RGR_RUN_ID": "{{ run_id }}",
    "RGR_FORCE_FAILURE": "{{ dag_run.conf.get('force_validation_failure', false) }}",
}
PYTHON = "/opt/rgr-venv/bin/python"

with DAG(
    dag_id="rgr_diagnostics",
    description="Проверка данных, учёт экспериментов, обучение и публикация AI4I",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    default_args={"owner": "student", "retries": 0},
) as dag:
    check = BashOperator(
        task_id="check_data",
        bash_command=f"{PYTHON} -m src.stage4.pipeline check",
        cwd="/app", env=ENV, append_env=True,
    )
    track = BashOperator(
        task_id="log_experiments",
        bash_command=f"{PYTHON} -m src.stage4.pipeline track",
        cwd="/app", env=ENV, append_env=True,
    )
    train = BashOperator(
        task_id="train_candidate",
        bash_command=f"{PYTHON} -m src.stage4.pipeline train",
        cwd="/app", env=ENV, append_env=True,
    )
    validate = BashOperator(
        task_id="validate_candidate",
        bash_command=f"{PYTHON} -m src.stage4.pipeline validate",
        cwd="/app", env=ENV, append_env=True,
    )
    publish = BashOperator(
        task_id="publish_model",
        bash_command=f"{PYTHON} -m src.stage4.pipeline publish",
        cwd="/app", env=ENV, append_env=True,
    )

    check >> track >> train >> validate >> publish
