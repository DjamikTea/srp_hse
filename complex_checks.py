"""Проверки комплексного балла.

1. Расчёт балла и порога по описанным формулам, независимо от src/complex_alarm.py.
2. Сравнение с отдельными признаками и другими наборами признаков.
3. Режимы, где порог проходят два индикатора в одну минуту.
4. 5 000 случайных циклических сдвигов тревог.

Запуск из корня репозитория после ноутбука 02: uv run python complex_checks.py
"""
import numpy as np

from src.retweet_data import MINUTE, STEP, dataset_name, output_path, read_observations, retweet_sources
from src.retweet_evaluation import label_series, read_scores
from src.warning_signals import METRICS, observation_grid

INDICATORS = list(METRICS)  # AC(1), дисперсия, асимметрия
FEATURES = ['AC(1)', 'Дисперсия', 'Асимметрия', 'Рост', 'Ускорение']
WEIGHTS = np.array([0.15, 0.20, 0.25, 0.25, 0.15])
MEMORY_MINUTES = 5
BLOCKS, BLOCK_BINS, MIN_KNOWN = 6, 30, 27
FALSE_LIMIT = 0.05
SHIFTS = 5000


def components(timestamp, grid, scores):
    """Пять признаков на момент прогноза. Используются только данные до него."""
    first, values = grid
    index = (timestamp - first) // STEP
    if index < BLOCKS * BLOCK_BINS:
        return None
    recent = []
    for lag in range(MEMORY_MINUTES):
        row = scores.get(timestamp - lag * MINUTE, {})
        if not all(np.isfinite(row.get(name, np.nan)) for name in INDICATORS):
            break
        recent.append([row[name] for name in INDICATORS])
    blocks = np.log1p(values[index - BLOCKS * BLOCK_BINS:index]).reshape(BLOCKS, BLOCK_BINS)
    if not recent or (np.isfinite(blocks).sum(axis=1) < MIN_KNOWN).any():
        return None
    level = np.nanmean(blocks, axis=1)
    growth = np.mean([
        level[5] - level[4],
        level[4:].mean() - level[2:4].mean(),
        level[3:].mean() - level[:3].mean(),
    ])
    acceleration = level[5] - 2 * level[4] + level[3]
    dynamic = np.clip(np.array([growth, acceleration]) / np.log(2), 0, 1)
    return np.r_[np.max(recent, axis=0), dynamic]


def weighted(features, weights):
    weights = np.asarray(weights, dtype=float) / np.sum(weights)
    return {name: {t: float(weights @ row) for t, row in rows.items()} for name, rows in features.items()}


def labelled(series, balls, split):
    for name, data in series.items():
        for timestamp, label in data.labels.items():
            if label.split == split and timestamp in balls[name]:
                yield name, timestamp, label, balls[name][timestamp]


def metrics(series, balls, split, cutoff):
    events, leads = set(), {}
    false_minutes = episodes = negatives = 0
    previous = None
    for name, timestamp, label, ball in labelled(series, balls, split):
        alarm = ball >= cutoff
        if label.target:
            events.add((name, label.event))
            if alarm:
                leads.setdefault((name, label.event), (label.event - timestamp) / MINUTE)
            continue
        negatives += 1
        if alarm:
            false_minutes += 1
            episodes += previous != (name, timestamp - MINUTE)
            previous = (name, timestamp)
    return {
        'found': len(leads), 'events': len(events),
        'lead': float(np.median(list(leads.values()))) if leads else float('nan'),
        'per_hour': 60 * episodes / negatives, 'false': false_minutes / negatives,
    }


def calibrate(series, balls):
    """Больше лавин при доле ложных минут до 5%, затем меньше эпизодов и ложных минут."""
    rows = list(labelled(series, balls, 'calibration'))
    negatives = np.sort([ball for *_, label, ball in rows if not label.target])
    maxima = {}
    for name, _, label, ball in rows:
        if label.target:
            key = (name, label.event)
            maxima[key] = max(maxima.get(key, 0), ball)
    cutoffs = np.unique([ball for *_, ball in rows])
    share = 1 - np.searchsorted(negatives, cutoffs) / len(negatives)
    cutoffs = cutoffs[share <= FALSE_LIMIT]
    if not len(cutoffs):
        return np.inf
    found = np.array([sum(value >= cutoff for value in maxima.values()) for cutoff in cutoffs])
    if not found.max():
        return cutoffs.min()

    def cost(cutoff):
        result = metrics(series, balls, 'calibration', cutoff)
        return round(result['per_hour'], 9), result['false']
    return min(cutoffs[found == found.max()], key=cost)


def report(title, series, balls, cutoff):
    m = metrics(series, balls, 'test', cutoff)
    print(f"{title:36} порог {cutoff:5.3f}  {m['found']:2}/{m['events']}  упреждение {m['lead']:5.2f}  "
          f"ложных в час {m['per_hour']:.2f}  ложных минут {m['false']:.2%}")


def shifted_alarms(series, balls, cutoff):
    """Сдвигаем тревоги внутри каждого тестового ряда и считаем найденные лавины."""
    generator = np.random.default_rng(0)
    parts = []
    for name in series:
        rows = [row for row in labelled(series, balls, 'test') if row[0] == name]
        numbers = {}
        event = [numbers.setdefault(row[2].event, len(numbers) + 1) if row[2].target else 0 for row in rows]
        parts.append((np.array([row[3] >= cutoff for row in rows]), np.array(event)))
    counts = []
    for _ in range(SHIFTS):
        counts.append(sum(
            len(set(event[np.roll(alarm, generator.integers(len(alarm)))]) - {0}) for alarm, event in parts
        ))
    return np.array(counts)


def main():
    observations = {dataset_name(path): read_observations(path) for path in retweet_sources()}
    scores = {dataset_name(path): read_scores(output_path(path, 'scores.csv')) for path in retweet_sources()}
    grids = {name: observation_grid(data) for name, data in observations.items()}
    features = {
        name: {t: row for t in rows if (row := components(t, grids[name], rows)) is not None}
        for name, rows in scores.items()
    }
    series = {name: label_series(data, 'adaptive') for name, data in observations.items()}

    balls = weighted(features, WEIGHTS)
    cutoff = calibrate(series, balls)
    print('Состав признаков, лимит 5% ложных минут на калибровке')
    report('Комплексный балл', series, balls, cutoff)
    variants = {f'Без признака: {title}': np.where(np.arange(5) == i, 0, WEIGHTS) for i, title in enumerate(FEATURES)}
    variants |= {'Только три индикатора': WEIGHTS * [1, 1, 1, 0, 0], 'Только рост': [0, 0, 0, 1, 0],
                 'Равные веса': np.ones(5)}
    for title, weights in variants.items():
        variant = weighted(features, weights)
        report(title, series, variant, calibrate(series, variant))
    for title, metric in zip(FEATURES, INDICATORS):
        single = {name: {t: scores[name][t][metric] for t in rows} for name, rows in features.items()}
        report(f'{title} без памяти', series, single, calibrate(series, single))

    print('\nДва индикатора в одну минуту')
    second = {name: {t: sorted(scores[name][t][k] for k in INDICATORS)[1] for t in rows}
              for name, rows in features.items()}
    for level in (0.885, 0.95):
        report('Второй по величине балл', series, second, level - 1e-9)

    found = metrics(series, balls, 'test', cutoff)['found']
    counts = shifted_alarms(series, balls, cutoff)
    low, high = np.quantile(counts, [0.025, 0.975])
    print(f'\n{SHIFTS} сдвигов тревог: в среднем {counts.mean():.2f} лавины, 95% значений {low:.0f}–{high:.0f}, '
          f'не меньше {found} в {np.mean(counts >= found):.1%} сдвигов')


if __name__ == '__main__':
    main()
