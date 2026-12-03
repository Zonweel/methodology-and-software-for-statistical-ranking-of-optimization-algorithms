import io
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen

import pandas as pd

from constants import COL_ALGO, COL_METRIC, COL_RUN, COL_TASK

DEFAULT_PATTERN = "algo_{i}.csv"  # {i} — номер алгоритма
MAX_ALGORITHMS = 100              # предохранитель от бесконечного перебора
GITHUB_HOSTS = {"github.com", "www.github.com"}


class _NotFound(Exception):
    ""


def load_from_url(base_url, names=None, pattern=DEFAULT_PATTERN, timeout=30.0):
    """Скачать файлы алгоритмов и вернуть длинную таблицу для анализа."""
    base_url = _to_raw(base_url)
    if not base_url.endswith("/"):
        base_url += "/"

    # Явный список имён: качаем ровно их.
    if names is not None:
        parts = [_to_long(name, _read_frame(base_url, name, timeout)) for name in names]
        return pd.concat(parts, ignore_index=True)

    # Автоопределение: algo_1, algo_2, ... пока файл не 404.
    parts = []
    for i in range(1, MAX_ALGORITHMS + 1):
        filename = pattern.format(i=i)
        try:
            frame = _read_frame(base_url, filename, timeout)
        except _NotFound:
            break
        parts.append(_to_long(filename.removesuffix(".csv"), frame))

    if not parts:
        raise RuntimeError(
            f"по ссылке {base_url} не найдено ни одного файла по шаблону {pattern!r}"
        )
    return pd.concat(parts, ignore_index=True)


def _to_long(algorithm, frame):
    """Матрица «запуски × задачи» -> строки algorithm, task, run_id, metric_value."""
    table = frame.reset_index(drop=True).rename_axis(COL_RUN).reset_index()
    table[COL_RUN] = table[COL_RUN] + 1
    long = table.melt(id_vars=COL_RUN, var_name=COL_TASK, value_name=COL_METRIC)
    long.insert(0, COL_ALGO, algorithm)
    return long[[COL_ALGO, COL_TASK, COL_RUN, COL_METRIC]]


def _to_raw(url):
    """Ссылку на папку GitHub вида /tree/main/data перевести в raw-ссылку."""
    parsed = urlparse(url)
    if parsed.netloc.lower() not in GITHUB_HOSTS:
        return url

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 4 or parts[2] != "tree":
        return url

    owner, repo, _, branch, *path = parts
    raw_path = "/".join([owner, repo, branch, *path]).rstrip("/")
    return f"https://raw.githubusercontent.com/{raw_path}/"


def _read_frame(base_url, name, timeout):
    """Скачать один CSV. Отсутствие файла — _NotFound."""
    filename = name if name.endswith(".csv") else f"{name}.csv"
    url = urljoin(base_url, filename)
    try:
        with urlopen(url, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            raw = response.read()
    except HTTPError as exc:
        if exc.code == 404:
            raise _NotFound(url) from exc
        raise RuntimeError(f"не удалось скачать {url}: {exc}") from exc
    except URLError as exc:
        # file:// на несуществующем файле приходит сюда, а не в HTTPError
        if isinstance(exc.reason, FileNotFoundError):
            raise _NotFound(url) from exc
        raise RuntimeError(f"не удалось скачать {url}: {exc}") from exc

    if "text/html" in content_type.lower() or raw.lstrip()[:1] == b"<":
        raise RuntimeError(
            f"по ссылке {url} вернулась HTML-страница, а не CSV. "
            "Нужна прямая (raw) ссылка на папку с файлами"
        )
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
