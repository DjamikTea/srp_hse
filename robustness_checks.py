"""Проверки для слайдов: случайный сдвиг меток и перемешивание отсчётов.

Положите файл в корень проекта, выполните 02_warning_signals.ipynb, затем:
    uv run python robustness_checks.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.retweet_data import dataset_name, output_path, read_observations, retweet_sources
from src.retweet_evaluation import label_series, read_scores, scored_rows
from src.warning_signals import METRICS

SHIFTS = 2000
SHUFFLES = 40
BLOCK = 180  # 30 минут по 10 секунд


def shifted_auc(series, scores):
    """Сдвигает метки циклически внутри каждого тестового ряда."""
    rng = np.random.default_rng(0)
    for metric, title in METRICS.items():
        rows = list(scored_rows(series, scores, metric, 'test'))
        target = np.array([row.target for row in rows])
        value = np.array([row.score for row in rows])
        group = np.array([row.dataset for row in rows])
        _, index, count = np.unique(value, return_inverse=True, return_counts=True)
        rank = (np.cumsum(count) - (count - 1) / 2)[index]
        positive = target.sum()
        negative = len(target) - positive

        def auc(labels):
            return (rank[labels == 1].sum() - positive * (positive + 1) / 2) / (positive * negative)

        null = []
        for _ in range(SHIFTS):
            moved = target.copy()
            for name in sorted(set(group)):
                where = np.flatnonzero(group == name)
                moved[where] = np.roll(moved[where], rng.integers(len(where)))
            null.append(auc(moved))
        low, high = np.quantile(null, [0.025, 0.975])
        share = np.mean(np.array(null) >= auc(target))
        print(f'{title}: AUC {auc(target):.3f}, случайный диапазон {low:.3f}-{high:.3f}, доля не ниже {share:.3f}')


def shuffled_events(seed):
    """Переставляет отсчёты внутри 30 минут и заново ищет лавины."""
    rng = np.random.default_rng(seed)
    total = {'legacy': 0, 'adaptive': 0}
    for path in retweet_sources():
        observations = read_observations(path)
        values = np.array(list(observations.values()))
        for start in range(0, len(values), BLOCK):
            rng.shuffle(values[start:start + BLOCK])
        mixed = dict(zip(observations, values))
        for detector in total:
            total[detector] += len(label_series(mixed, detector).events)
    return total


if __name__ == '__main__':
    series, scores = {}, {}
    for path in retweet_sources():
        name = dataset_name(path)
        series[name] = label_series(read_observations(path), 'adaptive')
        scores[name] = read_scores(output_path(path, 'scores.csv'))
    shifted_auc(series, scores)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(shuffled_events, range(100, 100 + SHUFFLES)))
    for detector in ('legacy', 'adaptive'):
        counts = [result[detector] for result in results]
        print(f'{detector}: среднее {np.mean(counts):.1f}, от {min(counts)} до {max(counts)}')
