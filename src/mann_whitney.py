import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from constants import COL_ALGO, COL_TASK, COL_RUN, COL_METRIC

ALPHA = 0.05
N_BOOTSTRAP = 10000
SEED = 42


def bootstrap_interval(a, b, rng, alpha):
    n_a, n_b = len(a), len(b)
    estimates = np.empty(N_BOOTSTRAP)

    for i in range(N_BOOTSTRAP):
        a_boot = rng.choice(a, size=n_a, replace=True)
        b_boot = rng.choice(b, size=n_b, replace=True)

        w = np.count_nonzero(a_boot[:, None] < b_boot)
        t = np.count_nonzero(a_boot[:, None] == b_boot)
        estimates[i] = (w + 0.5 * t) / (n_a * n_b)

    estimates.sort()
    lower = max(1, int(np.floor(alpha / 2 * N_BOOTSTRAP)))
    upper = min(N_BOOTSTRAP, int(np.ceil((1 - alpha / 2) * N_BOOTSTRAP)))
    return float(estimates[lower - 1]), float(estimates[upper - 1])


def interpret_effect(a12):
    effect = max(a12, 1 - a12)

    if effect < 0.56:
        return "Пренебрежимо малый"
    if effect < 0.64:
        return "Малый"
    if effect < 0.71:
        return "Средний"
    return "Большой"


def run_mann_whitney(data, alpha=ALPHA, seed=SEED):
    required_columns = [COL_ALGO, COL_TASK, COL_RUN, COL_METRIC]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Отсутствуют обязательные столбцы: {missing_columns}")
    if data.empty:
        raise ValueError("DataFrame пуст.")
    if not 0 < alpha < 1:
        raise ValueError("Уровень значимости должен быть между 0 и 1.")

    if data[required_columns].isna().any().any():
        raise ValueError("В подготовленных данных имеются пропуски.")
    if not np.isfinite(data[COL_METRIC].to_numpy(dtype=float)).all():
        raise ValueError("Значения целевой функции должны быть конечными.")
    if data.duplicated([COL_ALGO, COL_TASK, COL_RUN]).any():
        raise ValueError("Обнаружены повторяющиеся номера запусков на одной задаче.")

    algorithms = sorted(data[COL_ALGO].unique())
    if len(algorithms) != 2:
        raise ValueError("Для критерия Манна — Уитни требуется ровно два алгоритма.")

    algorithm_a, algorithm_b = algorithms
    groups = data.groupby(COL_TASK, sort=True)

    for task, group in groups:
        if group[COL_ALGO].nunique() != 2:
            raise ValueError(f"На задаче {task} отсутствуют результаты одного алгоритма.")

    rng = np.random.default_rng(seed)
    results = []

    for task, group in groups:
        group = group.sort_values(COL_RUN)
        a = group.loc[group[COL_ALGO] == algorithm_a, COL_METRIC].to_numpy(dtype=float)
        b = group.loc[group[COL_ALGO] == algorithm_b, COL_METRIC].to_numpy(dtype=float)
        n_a, n_b = len(a), len(b)

        u_scipy, p_value = mannwhitneyu(a, b, alternative="two-sided", method="auto")

        # U в направлении минимизации.
        u = n_a * n_b - u_scipy
        a12 = u / (n_a * n_b)
        delta = 2 * a12 - 1

        a12_lower, a12_upper = bootstrap_interval(a, b, rng, alpha)
        delta_lower = 2 * a12_lower - 1
        delta_upper = 2 * a12_upper - 1

        significant = bool(p_value < alpha)
        effect_size = interpret_effect(a12)

        if a12 > 0.5:
            favored_algorithm = algorithm_a
            direction = f"По величине эффекта преобладает {algorithm_a}"
        elif a12 < 0.5:
            favored_algorithm = algorithm_b
            direction = f"По величине эффекта преобладает {algorithm_b}"
        else:
            favored_algorithm = None
            direction = "Преобладание по величине эффекта отсутствует"

        if significant:
            conclusion = "H0 отвергается: различия статистически значимы."
        else:
            conclusion = "H0 не отвергается: значимые различия не обнаружены."

        conclusion += f" {direction}. Величина эффекта: {effect_size.lower()}."

        results.append({
            COL_TASK: task,
            "algorithm_a": algorithm_a,
            "algorithm_b": algorithm_b,
            "n_a": n_a,
            "n_b": n_b,
            "U": float(u),
            "p_value": float(p_value),
            "significant": significant,
            "A12": float(a12),
            "delta": float(delta),
            "A12_lower": a12_lower,
            "A12_upper": a12_upper,
            "delta_lower": delta_lower,
            "delta_upper": delta_upper,
            "effect_size": effect_size,
            "favored_algorithm": favored_algorithm,
            "conclusion": conclusion,
            "alpha": alpha,
            "n_bootstrap": N_BOOTSTRAP,
            "seed": seed
        })

    return pd.DataFrame(results)
