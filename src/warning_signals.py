import numpy as np

from .retweet_data import BINS_PER_MINUTE, STEP, write_csv


METRICS = {'ac1': 'AC(1)', 'variance': 'Дисперсия', 'skewness': 'Асимметрия'}
CONFIDENCE_CUTOFF = 0.95
STRICT_CUTOFF = 0.90
STRICT_INDICATORS = 2
WINDOW_BINS = 30 * BINS_PER_MINUTE
GAP_BINS = 5 * BINS_PER_MINUTE
MIN_COVERAGE = 0.90
BLOCK_BINS = 6
REPLICATES = 399
SEED = 42


def indicators(samples, adjacent=None):
    left = samples[..., :-1]
    right = samples[..., 1:]
    valid_pairs = np.isfinite(left) & np.isfinite(right)
    if adjacent is not None:
        valid_pairs &= adjacent
    left = np.where(valid_pairs, left, np.nan)
    right = np.where(valid_pairs, right, np.nan)
    left = left - np.nanmean(left, axis=-1, keepdims=True)
    right = right - np.nanmean(right, axis=-1, keepdims=True)
    denominator = np.sqrt(np.nansum(left**2, axis=-1) * np.nansum(right**2, axis=-1))
    variance = np.nanvar(samples, axis=-1, ddof=1)
    centered = samples - np.nanmean(samples, axis=-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        ac1 = np.nansum(left * right, axis=-1) / denominator
        skewness = np.nanmean(centered**3, axis=-1) / np.nanmean(centered**2, axis=-1)**1.5
    return np.stack((ac1, variance, skewness), axis=-1)


def bootstrap_draws():
    rng = np.random.default_rng(SEED)
    blocks = (WINDOW_BINS + BLOCK_BINS - 1) // BLOCK_BINS
    starts = rng.integers(0, WINDOW_BINS - BLOCK_BINS + 1, size=(2, REPLICATES, blocks, 1))
    return (starts + np.arange(BLOCK_BINS)).reshape(2, REPLICATES, -1)[..., :WINDOW_BINS]


def compare_windows(recent, background, draws):
    adjacent = (np.arange(1, WINDOW_BINS) % BLOCK_BINS) != 0
    delta = indicators(recent) - indicators(background)
    bootstrap_delta = (
        indicators(recent[draws[0]], adjacent) - indicators(background[draws[1]], adjacent)
    )
    result = np.full((len(METRICS), 4), np.nan)
    for index, observed in enumerate(delta):
        errors = bootstrap_delta[:, index] - observed
        errors = errors[np.isfinite(errors)]
        if not np.isfinite(observed) or len(errors) < REPLICATES * 0.9:
            continue
        low, high = np.quantile(errors, [0.025, 0.975])
        upper_tail = (1 + np.count_nonzero(errors >= observed)) / (len(errors) + 1)
        lower_tail = (1 + np.count_nonzero(errors <= observed)) / (len(errors) + 1)
        tail = min(upper_tail, lower_tail) if index == 2 else upper_tail
        score = 1 - min(1, 2 * tail)
        result[index] = observed, observed - high, observed - low, score
    return result


def observation_grid(observations):
    first, last = next(iter(observations)), next(reversed(observations))
    values = np.full((last - first) // STEP + 1, np.nan)
    for timestamp, value in observations.items():
        values[(timestamp - first) // STEP] = value
    return first, values


def comparison_windows(values, index):
    background_end = index - WINDOW_BINS - GAP_BINS
    if background_end < WINDOW_BINS:
        return None
    recent = values[index - WINDOW_BINS : index]
    background = values[background_end - WINDOW_BINS : background_end]
    if min(np.isfinite(recent).mean(), np.isfinite(background).mean()) < MIN_COVERAGE:
        return None
    return recent, background


def score_series(observations):
    first, values = observation_grid(observations)
    draws = bootstrap_draws()
    results = {}
    first_minute = (-first.second) % 60 // STEP.seconds
    for index in range(first_minute, len(values), BINS_PER_MINUTE):
        windows = comparison_windows(values, index)
        if windows is not None:
            results[first + index * STEP] = compare_windows(*windows, draws)
    return results


def write_scores(path, results):
    fields = ('delta', 'low95', 'high95')
    columns = [f'{metric}_{field}' for metric in METRICS for field in fields]

    def rows():
        for timestamp, comparison in results.items():
            values = (*comparison[:, 3], *comparison[:, :3].flat)
            serialized = [value if np.isfinite(value) else '' for value in values]
            yield [timestamp.isoformat(), *serialized]

    write_csv(path, ['timestamp', *METRICS, *columns], rows())
