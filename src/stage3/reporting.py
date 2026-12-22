"""Краткое описание эксперимента на фактических результатах."""
from ..config import REPORTS


def create_report(m, experiments, history, comparison, groups):
    rows = "\n".join(
        f"| {r.architecture} | {r.parameters} | {r.best_val_ap:.4f} | {r.best_epoch} | {r.epochs_run} |"
        for r in experiments.itertuples()
    )
    metrics_rows = "\n".join(
        f"| {r.model} | {r.average_precision:.4f} | {r.roc_auc:.4f} | "
        f"{r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.accuracy:.4f} | {r.balanced_accuracy:.4f} |"
        for r in comparison.itertuples()
    )
    group_rows = "\n".join(
        f"| {r.group} | {r.records} | {r.failures} | {r.prevalence:.4f} | "
        f"{r.classical_ap:.4f} | {r.neural_ap:.4f} | {r.classical_recall:.4f} | {r.neural_recall:.4f} |"
        for r in groups.itertuples()
    )
    best_point = history[
        (history["architecture"] == m["architecture"]) & (history["epoch"] == m["epochs"])
    ].iloc[0]
    delta = m["best_test_ap_difference"]
    if delta > 0:
        result = "Нейросеть показала более высокий AP."
    elif delta < 0:
        result = "Классическая модель показала более высокий AP; усложнение модели не принесло выигрыша."
    else:
        result = "Модели показали одинаковый AP."
    criterion = "достигнут" if m["criterion_met"] else "не достигнут"
    valid_groups = groups.dropna(subset=["classical_ap", "neural_ap"])
    group_interpretation = "Не хватает групп с обоими классами для сравнения AP."
    if len(valid_groups):
        differences = valid_groups["neural_ap"] - valid_groups["classical_ap"]
        largest = differences.abs().idxmax()
        group = valid_groups.loc[largest, "group"]
        group_interpretation = (
            f"Наибольшее абсолютное различие AP наблюдается для группы {group}: "
            f"разница MLP минус классическая модель {differences.loc[largest]:+.4f}."
        )
    report = f"""# Этап 3. Нейросетевое решение

## Выбор архитектуры

Данные AI4I представляют собой таблицу числовых и категориальных характеристик.
Для неё выбрана MLP (многослойный перцептрон), поскольку признаки представляют
одну запись оборудования, а не изображение или последовательность токенов.
После кодирования и формирования признаков размер входа равен {m['input_dim']}.
Проверены три архитектуры: один скрытый слой из 32 нейронов, два слоя из 64 и 32
нейронов, а также два слоя с Dropout 0,2. ReLU используется после скрытых слоёв.
Выходной слой содержит один нейрон без Sigmoid: BCEWithLogitsLoss включает
Sigmoid внутри вычисления функции потерь. При прогнозе Sigmoid преобразует
логит в оценку вероятности отказа.

## Обучение и контроль переобучения

Из исходной обучающей выборки выделены {m['experiment_train_rows']} записей для
обучения и {m['validation_rows']} для валидации; последние записи по исходному
порядку использованы для валидации. Предобработка (формирование физических
признаков, заполнение пропусков, стандартизация, One-Hot Encoding) обучается
только на внутренней обучающей части.

Использован Adam (lr = {m['learning_rate']}), размер пакета {m['batch_size']},
максимум {m['max_epochs']} эпох. Взвешенная BCEWithLogitsLoss учитывает
дисбаланс классов: вес положительного класса равен отношению числа нормальных
записей к числу отказов в обучающей части. Seed = {m['random_seed']},
PyTorch {m['torch_version']}, CPU. Early stopping останавливает эксперимент,
если AP валидации не улучшается {m['patience']} эпох. Это ограничивает
переобучение; итоговую архитектуру выбираем по максимальному validation AP.

| Архитектура | Параметров | Лучший val AP | Лучшая эпоха | Всего эпох |
|---|---:|---:|---:|---:|
{rows}

![Сравнение архитектур](figures/stage03/01_architectures.png)

Рисунок 10 — Сравнение архитектур. Лучшая: {m['architecture']};
validation AP = {m['best_val_ap']:.4f}. Результаты на одной валидационной
выборке могут зависеть от её состава, поэтому окончательное качество
определяется на ранее отложенном тесте.

![Кривые обучения](figures/stage03/02_learning_curves.png)

Рисунок 11 — Кривые loss и AP. На выбранной эпохе {m['epochs']} train AP =
{best_point['train_ap']:.4f}, validation AP = {best_point['val_ap']:.4f}.
Разрыв train/validation AP показывает различие между качеством на обучающих
и новых данных. Уменьшение train loss при ухудшении validation AP может
свидетельствовать о переобучении, поэтому выбор эпохи выполнялся по validation AP.

После выбора архитектуры предобработка и нейросеть обучены заново на всех
{m['final_train_rows']} обучающих записях, ровно {m['epochs']} эпох.
Исходный тест не применялся при выборе архитектуры и параметров.

## Сравнение с классическим решением

На тех же {m['test_rows']} тестовых записях, что и на этапе 2 (проверены SHA-256
обоих CSV), получены следующие показатели. Порог классификации — 0,5,
основная метрика — AP. Взвешенная BCE может менять калибровку оценок, поэтому
фиксированный порог не считается промышленно оптимальным.

| Модель | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
{metrics_rows}

![Сравнение моделей](figures/stage03/03_model_comparison.png)

Рисунок 12 — Сравнение метрик на одной тестовой выборке. {result}
Разница AP (MLP минус классическая модель) составляет {delta:+.4f}.
Это сравнение важно: нейросеть не обязана превосходить деревья на табличных данных.

![Precision-Recall](figures/stage03/04_precision_recall.png)

Рисунок 13 — Кривые Precision-Recall. AP нейросети
{m['neural_metrics']['average_precision']:.4f}, AP классической модели
{m['classical_metrics']['average_precision']:.4f}. Критерий этапа 1
AP > {m['criterion_minimum_exclusive']:.6f} для MLP {criterion}.
При пороге 0,5 нейросеть пропустила {m['neural_metrics']['fn']} отказов и
сформировала {m['neural_metrics']['fp']} ложных тревог; достижение AP-критерия
само по себе не доказывает промышленную пригодность.

## Сравнительная диагностика групп

| Type | Записей | Отказов | Доля отказов | AP классич. | AP MLP | Recall классич. | Recall MLP |
|---|---:|---:|---:|---:|---:|---:|---:|
{group_rows}

![Группы продукции](figures/stage03/05_groups.png)

Рисунок 14 — AP и Recall для условных групп продукции L/M/H.
{group_interpretation}
Различия оцениваются с учётом количества отказов и их доли, поскольку
при небольшом количестве отказов метрики менее устойчивы. NaN означает,
что необходимый класс отсутствует. Type не является идентификатором
настоящей производственной линии.

## Подготовка к развёртыванию

Время экспериментов и финального обучения: {m['training_seconds']:.2f} с.
В models/neural.pt сохранены веса и описание архитектуры, в
models/neural_preprocessor.joblib — обученная предобработка. Выполнена
проверка повторной загрузки и совпадения прогнозов. Для четвёртого этапа
выбор производственной модели будет обоснован качеством и ограничениями,
а не только принадлежностью к определённому семейству алгоритмов.

Фрагменты кода третьего этапа подготовлены с помощью ChatGPT; автор должен
проверить результаты и уметь объяснить каждый фрагмент.
"""
    (REPORTS / "stage03.md").write_text(report, encoding="utf-8")
