
import numpy as np
import pandas as pd
from scipy.stats import rankdata, shapiro

# Общие константы проекта
# Если файл с константами называется иначе, измени имя модуля в импорте.
from constants import (
    COL_ALGO,
    COL_RUN,
    COL_METRIC,
    COL_RANK,
    COL_TASK
)

ALPHA = 0.05


# Проверяет и подготавливает DataFrame к статистическому анализу
def prepare_data(df):

    required_columns = [
        COL_ALGO,
        COL_RUN,
        COL_TASK,
        COL_METRIC
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Отсутствуют обязательные столбцы: {missing_columns}"
        )

    data = df[required_columns].copy()

    data[COL_METRIC] = pd.to_numeric(
        data[COL_METRIC],
        errors="coerce"
    )

    data[COL_RUN] = pd.to_numeric(
        data[COL_RUN],
        errors="coerce"
    )

    data = data.dropna(subset=required_columns)

    data = data[
        np.isfinite(data[COL_METRIC])
        & np.isfinite(data[COL_RUN])
    ]

    data[COL_RUN] = data[COL_RUN].astype(int)

    if data.empty:
        raise ValueError("После предобработки DataFrame пуст.")

    return data


# Рассчитывает описательную статистику для каждого алгоритма на каждой задаче
def calculate_statistics(data):

    grouped = data.groupby(
        [COL_ALGO, COL_TASK]
    )[COL_METRIC]

    statistics = grouped.agg(
        count="count",
        mean="mean",
        median="median",
        variance="var",
        std="std",
        minimum="min",
        maximum="max",
        Q1=lambda x: x.quantile(0.25),
        Q3=lambda x: x.quantile(0.75)
    ).reset_index()

    statistics["IQR"] = statistics["Q3"] - statistics["Q1"]

    return statistics


# Ранжирует алгоритмы по среднему значению целевой функции на каждой задаче
# Меньшее значение целевой функции соответствует лучшему рангу
def calculate_ranks(data):

    mean_values = data.groupby(
        [COL_TASK, COL_ALGO]
    )[COL_METRIC].mean().reset_index()

    mean_values[COL_RANK] = (
        mean_values.groupby(COL_TASK)[COL_METRIC]
        .transform(
            lambda x: rankdata(x, method="average")
        )
    )

    mean_values = mean_values.sort_values(
        [COL_TASK, COL_RANK]
    ).reset_index(drop=True)

    return mean_values


# Проверяет нормальность распределения по критерию Шапиро — Уилка
def check_normality(data):

    results = []

    groups = data.groupby([COL_ALGO, COL_TASK])

    for (algorithm, task), group in groups:

        values = group[COL_METRIC].to_numpy()
        n = len(values)

        if n < 3 or n > 5000 or np.all(values == values[0]):

            if n < 3:
                status = "Недостаточно данных"
            elif n > 5000:
                status = "Размер выборки больше 5000"
            else:
                status = "Постоянная выборка"

            results.append({
                COL_ALGO: algorithm,
                COL_TASK: task,
                "count": n,
                "W": np.nan,
                "p_value": np.nan,
                "normal": None,
                "status": status
            })

            continue

        statistic, p_value = shapiro(values)

        results.append({
            COL_ALGO: algorithm,
            COL_TASK: task,
            "count": n,
            "W": statistic,
            "p_value": p_value,
            "normal": p_value >= ALPHA,
            "status": "Проверка выполнена"
        })

    return pd.DataFrame(results)


# Выполняет все этапы предобработки данных
def run_preprocessing(df):

    data = prepare_data(df)

    statistics = calculate_statistics(data)
    ranks = calculate_ranks(data)
    normality = check_normality(data)

    return {
        "data": data,
        "statistics": statistics,
        "ranks": ranks,
        "normality": normality
    }
