"""Единая точка запуска КТ-1: подготовка, EDA, замер, краткая записка."""
from time import perf_counter
import json
import statistics

from ..config import REPORTS, TARGET
from .prepare_data import prepare
from .eda import analyze

def main():
    # 5 одинаковых запусков конвейера; измеряем медиану времени.
    measurements = []
    for _ in range(5):
        train, m, times = prepare()
        measurements.append(times)
    timings = {key: statistics.median(x[key] for x in measurements) for key in times}
    start = perf_counter()
    stats, corr, groups = analyze(train)
    eda_time = perf_counter() - start
    slow = max(timings, key=timings.get)
    timing_rows = "\n".join(f"- {k}: {v*1000:.2f} мс" for k, v in timings.items())
    finite_corr = corr[TARGET].drop(TARGET).dropna()
    strongest = finite_corr.abs().idxmax() if len(finite_corr) else "нет"
    strongest_value = finite_corr.get(strongest, float("nan"))
    group_rows = "\n".join(
        f"- {idx}: {int(row.records)} записей, {int(row.failures)} отказов "
        f"({row.failure_rate:.2%})." for idx, row in groups.iterrows()
    )
    median_rows = "\n".join(
        f"- {col}: медиана нормы {train.loc[train[TARGET] == 0, col].median():.2f}; "
        f"медиана отказа {train.loc[train[TARGET] == 1, col].median():.2f}."
        for col in m["features"] if col != "Type"
    )
    # Критерий и хеш источника попадут в историю Git до обучения.
    (REPORTS / "stage01_manifest.json").write_text(
        json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = f"""# Этап 1. Подготовка данных

## Исходные данные и задача

Тема: сравнительная диагностика производственных линий, бинарная классификация.
Источник: AI4I 2020 Predictive Maintenance Dataset, UCI, DOI 10.24432/C5HS5C.

Исходный объём: {m['raw_rows']} записей × {m['raw_columns']} столбцов.
Цель: Machine failure (0 — норма, 1 — отказ).
Признаки: Type (категория), температуры воздуха и процесса (K), частота вращения
(об/мин), крутящий момент (Н·м), износ инструмента (мин).
UDI и Product ID не используются как признаки. TWF, HDF, PWF, OSF, RNF
исключены, поскольку описывают виды отказов и раскрывают целевую переменную.

## Метрика и критерий успеха (до обучения)

Основная метрика — Average Precision (AP, сводная характеристика precision-recall).
На отложенной выборке базовый AP постоянного scores равен доле отказов:
{m['test_prevalence']:.4f} ({m['test_prevalence']:.2%}).
Минимальный заранее заданный критерий: AP > {m['test_prevalence']:.6f}
(превосходство над базовой моделью без информации).

## Разведочный анализ обучающей выборки

Пропусков в признаках: {int(stats['missing'].sum())}; точных дубликатов во всём исходном файле:
{m['raw_exact_duplicates']}. Суммарное число отметок IQR по числовым столбцам:
{int(stats['outliers_iqr'].sum())} (это не число уникальных строк).
Не удаляем такие наблюдения, так как крайние значения могут сигнализировать об отказе.
Детальная статистика — stage01_quality.csv, stage01_descriptive.csv.

![Распределение цели](figures/stage01/01_target.png)

Рисунок 1 — Распределение целевой переменной. На обучении {m['train_failures']}
отказов из {m['train_rows']} ({m['train_prevalence']:.2%}).
При редком классе отказа высокая accuracy может получаться даже без обнаружения отказов.

![Распределения признаков](figures/stage01/02_distributions.png)

Рисунок 2 — Распределения пяти показателей по классам. Нормировка плотности
позволяет сопоставлять формы распределений при разной численности классов.
Сопоставление медиан:
{median_rows}
Различия медиан указывают на возможную связь показателя с отказом; совпадение
медиан не исключает различий в форме распределения и взаимодействиях признаков.

![Корреляции](figures/stage01/03_correlations.png)

Рисунок 3 — Корреляции числовых признаков. Наибольшая абсолютная линейная
корреляция с целью среди исходных числовых признаков: {strongest}
(r = {strongest_value:.3f}). Корреляция не доказывает причинность и не отражает
все нелинейные зависимости.

![Группы продукции](figures/stage01/04_groups.png)

Рисунок 4 — Доля отказов в группах Type:
{group_rows}
Различия долей служат основанием для дальнейшего сравнения качества диагностики
по группам, но не доказывают различие реальных производственных линий.

## Воспроизводимая подготовка

![Конвейер](figures/stage01/05_pipeline.png)

Рисунок 5 — Конвейер подготовки. Проверка обязательных столбцов, типов, уникальности
UDI и меток предшествует формированию рабочих выборок.
Первые 80% записей по UDI — train ({m['train_rows']} строк), последние 20% — test
({m['test_rows']} строк). UDI задаёт порядок записей, а не точное время.
Такое разбиение снижает вероятность смешивания соседних записей между выборками.
Обучающая выборка использована для EDA; об отложенной выборке известен только
объём и частота класса для определения базового критерия.
Импутация, кодирование и масштабирование будут выполняться внутри конвейеров
обучения отдельно на обучающих блоках CV (этап 2).

## Производительность

Медианы пяти замеров конвейера на текущем компьютере:
{timing_rows}

Самая медленная операция среди измеренных: {slow}.
Сумма медиан: {sum(timings.values())*1000:.2f} мс.
EDA с сохранением графиков: {eda_time:.3f} с (один запуск, отдельно).
Для небольшого набора данных ускорение требуется оценивать по фактическим замерам.
"""
    (REPORTS / "stage01.md").write_text(report, encoding="utf-8")
    print(f"Train: {m['train_rows']}; test: {m['test_rows']}")
    print(f"Критерий AP > {m['fixed_minimum_exclusive']:.6f}")
    print(timing_rows)
    print(f"Узкое место: {slow}")
    print(f"Отчёт и графики: {REPORTS}")

if __name__ == "__main__":
    main()
