"""Causal multi-window score and event-level calibration for stream replay."""

import numpy as np

from .retweet_data import (
    BINS_PER_MINUTE, MINUTE, STEP, dataset_name, output_path, read_observations, retweet_sources,
)
from .retweet_evaluation import ScoredMinute, label_series, operating_metrics, read_scores
from .warning_signals import METRICS, MIN_COVERAGE, observation_grid


HISTORY = 5
MAX_FALSE_FRACTION = 0.05
WEIGHTS = {
    'AC(1)': 0.15, 'Дисперсия': 0.20, 'Асимметрия': 0.25,
    'Рост': 0.25, 'Ускорение': 0.15,
}


def components(values, index, recent_scores):
    """Use only bins before index and up to five consecutive forecast minutes."""
    if not recent_scores or index < 30 * BINS_PER_MINUTE:
        return None
    peaks = np.max(recent_scores, axis=0)
    if not np.isfinite(peaks).all():
        return None
    # Six equal blocks, oldest first. Log means limit the impact of isolated peaks.
    blocks = values[index - 30 * BINS_PER_MINUTE:index].reshape(6, -1)
    if np.any(np.isfinite(blocks).mean(axis=1) < MIN_COVERAGE):
        return None
    levels = np.nanmean(np.log1p(blocks), axis=1)
    # Compare adjacent, equally long periods at each scale.
    rates = [levels[-n:].mean() - levels[-2*n:-n].mean() for n in (1, 2, 3)]
    acceleration = rates[0] - (levels[-2] - levels[-3])
    growth, speedup = np.clip([np.mean(rates), acceleration] / np.log(2), 0, 1)
    return dict(zip(WEIGHTS, (*peaks, growth, speedup), strict=True))


def weighted_score(parts):
    if parts is None:
        return np.nan
    return sum(weight * parts[name] for name, weight in WEIGHTS.items())


def scored_minutes(name, observations, labelled, scores, split):
    first, values = observation_grid(observations)
    for timestamp, label in labelled.labels.items():
        if label.split != split:
            continue
        history = []
        for age in range(HISTORY):
            row = scores.get(timestamp - age * MINUTE, {})
            if not all(np.isfinite(row.get(key, np.nan)) for key in METRICS):
                break
            history.append([row[key] for key in METRICS])
        index = (timestamp - first) // STEP
        score = weighted_score(components(values, index, history))
        if np.isfinite(score):
            yield ScoredMinute(name, timestamp, label.target, label.event, score)


def calibrate(rows):
    """Maximise events warned within the false-minute budget, then minimise alarm burden."""
    rows = list(rows)
    negative = sorted(r.score for r in rows if not r.target)
    maxima = {}
    for row in rows:
        if row.target:
            key = row.dataset, row.event
            maxima[key] = max(row.score, maxima.get(key, -np.inf))
    if not negative or not maxima:
        return None
    # The lowest admissible threshold handles ties at the budget boundary.
    budget = int(len(negative) * MAX_FALSE_FRACTION)
    floor = np.nextafter(negative[-budget - 1], np.inf)
    # Above the weakest reachable event maximum, recall necessarily falls.
    reachable = [score for score in maxima.values() if score >= floor]
    if not reachable:
        return floor
    ceiling = min(reachable)
    candidates = {ceiling, *(row.score for row in rows if floor <= row.score <= ceiling)}

    def quality(threshold):
        result = operating_metrics(rows, threshold)
        return (result.detected, -result.false_alarms_per_hour, -result.false_minute_fraction, threshold)

    return max(candidates, key=quality)

def dataset_rows(sources, detector, splits):
    rows = {split: [] for split in splits}
    for name, path in sources.items():
        scores = read_scores(output_path(path, 'scores.csv'))
        observations = read_observations(path)
        labelled = label_series(observations, detector)
        for split in splits:
            rows[split].extend(scored_minutes(name, observations, labelled, scores, split))
    return rows


if __name__ == '__main__':
    sources = {dataset_name(path): path for path in retweet_sources()}
    for detector in ('adaptive', 'legacy'):
        rows = dataset_rows(sources, detector, ('calibration', 'test'))
        threshold = calibrate(rows['calibration'])
        print(detector, 'порог', threshold)
        if threshold is not None:
            for split, samples in rows.items():
                print(split, operating_metrics(samples, threshold))
