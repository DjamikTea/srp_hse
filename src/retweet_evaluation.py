import csv
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .adaptive_detector import DEFAULT, CONFIRM_MINUTES, adaptive_events
from .retweet_data import BINS_PER_MINUTE, MINUTE, write_csv
from .warning_signals import METRICS


MIN_LEAD = 5
MAX_LEAD = 30
PERSISTENCE_WINDOW = CONFIRM_MINUTES
MIN_EXCEEDANCES = 4
MERGE_MINUTES = 10
LOOKAHEAD = MAX_LEAD + PERSISTENCE_WINDOW - 1


@dataclass(frozen=True)
class Label:
    target: int
    split: str
    event: datetime | None


@dataclass(frozen=True)
class LabelledSeries:
    minutes: list[datetime]
    totals: dict[datetime, int]
    threshold: float | None
    thresholds: dict[datetime, float] | None
    background: dict[datetime, float] | None
    reference_end: datetime
    test_start: datetime
    events: list[tuple[datetime, datetime]]
    short_peaks: list[datetime]
    labels: dict[datetime, Label]
    short_controls: set[datetime]

    @property
    def test_events(self):
        return sum(start >= self.test_start for start, _ in self.events)


def minute_totals(observations):
    buckets = defaultdict(list)
    for timestamp, value in observations.items():
        buckets[timestamp.replace(second=0)].append(value)
    return {
        timestamp: sum(values)
        for timestamp, values in buckets.items()
        if len(values) == BINS_PER_MINUTE
    }


def confirmation_values(totals, timestamp):
    return [totals.get(timestamp + index * MINUTE) for index in range(PERSISTENCE_WINDOW)]


def detect_events(minutes, totals, threshold):
    events = []
    uncertain_starts = set()
    previous = None
    for timestamp in minutes:
        future = confirmation_values(totals, timestamp)
        first = future[0]
        if first is not None and first <= threshold:
            continue
        exceedances = sum(value is not None and value > threshold for value in future)
        if first is not None and exceedances >= MIN_EXCEEDANCES:
            end = timestamp + (PERSISTENCE_WINDOW - 1) * MINUTE
            if previous is None or timestamp - previous > MERGE_MINUTES * MINUTE:
                events.append((timestamp, end))
            else:
                events[-1] = (events[-1][0], end)
            previous = timestamp
        elif exceedances + future.count(None) >= MIN_EXCEEDANCES:
            uncertain_starts.add(timestamp)
    return events, uncertain_starts


def forecast_labels(minutes, events, uncertain_starts, reference_end, test_start):
    labels = {}
    uncertain = sorted(uncertain_starts)
    for timestamp in minutes:
        horizon_end = timestamp + LOOKAHEAD * MINUTE
        if timestamp < reference_end or timestamp < test_start <= horizon_end:
            continue
        if horizon_end > minutes[-1]:
            continue
        if any(start - MIN_LEAD * MINUTE < timestamp <= end for start, end in events):
            continue
        event = next(
            (start for start, _ in events
             if MIN_LEAD * MINUTE <= start - timestamp <= MAX_LEAD * MINUTE),
            None,
        )
        index = bisect_left(uncertain, timestamp)
        if (event is None and index < len(uncertain)
                and uncertain[index] <= timestamp + MAX_LEAD * MINUTE):
            continue
        split = 'test' if timestamp >= test_start else 'calibration'
        labels[timestamp] = Label(int(event is not None), split, event)
    return labels


def detect_short_peaks(minutes, totals, threshold, events):
    confirmation_time = (PERSISTENCE_WINDOW - 1) * MINUTE
    for peak in minutes:
        previous = totals.get(peak - MINUTE)
        future = confirmation_values(totals, peak)
        if previous is None or previous > threshold or None in future:
            continue
        if future[0] <= threshold or sum(value > threshold for value in future) >= MIN_EXCEEDANCES:
            continue
        if any(peak <= end and start <= peak + confirmation_time for start, end in events):
            continue
        yield peak


def short_control_minutes(peaks, labels):
    controls = set()
    for peak in peaks:
        for lead in range(MIN_LEAD, MAX_LEAD + 1):
            timestamp = peak.replace(second=0) - lead * MINUTE
            if peak - timestamp > MAX_LEAD * MINUTE:
                continue
            if timestamp in labels and labels[timestamp].target == 0:
                controls.add(timestamp)
    return controls


def label_series(observations, detector='legacy', config=DEFAULT):
    totals = minute_totals(observations)
    if len(totals) < 4:
        raise ValueError(
            'Для разметки нужны как минимум четыре полные минуты.',
        )
    first, last = next(iter(totals)), next(reversed(totals))
    minutes = [first + i * MINUTE for i in range((last - first) // MINUTE + 1)]
    reference_end = minutes[len(minutes) // 4]
    test_start = minutes[3 * len(minutes) // 4]
    threshold = thresholds = background = None
    if detector == 'legacy':
        reference = [total for timestamp, total in totals.items() if timestamp < reference_end]
        threshold = np.quantile(reference, 0.99, method='inverted_cdf')
        events, uncertain_starts = detect_events(minutes, totals, threshold)
        short_peaks = list(detect_short_peaks(minutes, totals, threshold, events))
    elif detector == 'adaptive':
        events, uncertain_starts, short_peaks, thresholds, background = adaptive_events(observations, config)
    else:
        raise ValueError(f'Неизвестный детектор: {detector}')
    labels = forecast_labels(minutes, events, uncertain_starts, reference_end, test_start)
    short_controls = short_control_minutes(short_peaks, labels)
    return LabelledSeries(
        minutes, totals, threshold, thresholds, background, reference_end, test_start,
        events, short_peaks, labels,
        short_controls,
    )


def write_labels(path, series):
    rows = (
        [t.isoformat(), label.target, label.split, label.event.isoformat() if label.event else '',
         int(t in series.short_controls)]
        for t, label in series.labels.items()
    )
    write_csv(path, ['timestamp', 'target', 'split', 'event_start', 'short_control'], rows)


def read_scores(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return {
            datetime.fromisoformat(row['timestamp']): {
                metric: float(row[metric]) for metric in METRICS if row[metric]
            }
            for row in csv.DictReader(stream)
        }


@dataclass(frozen=True)
class ScoredMinute:
    dataset: str
    timestamp: datetime
    target: int
    event: datetime | None
    score: float


def scored_rows(series_by_name, scores_by_name, metric, split, short_only=False):
    for name, series in series_by_name.items():
        scores = scores_by_name[name]
        for timestamp, label in series.labels.items():
            if label.split != split:
                continue
            if short_only and label.target == 0 and timestamp not in series.short_controls:
                continue
            score = scores.get(timestamp, {}).get(metric)
            if score is not None and np.isfinite(score):
                yield ScoredMinute(name, timestamp, label.target, label.event, score)


@dataclass(frozen=True)
class Roc:
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray

    @property
    def auc(self):
        return np.trapezoid(self.tpr, self.fpr)

    @property
    def selected(self):
        difference = self.tpr - self.fpr
        best = np.isclose(difference, difference.max(), rtol=0, atol=1e-12)
        return self.thresholds[np.flatnonzero(best)[0]]


def roc_curve(rows):
    scores = np.array([row.score for row in rows])
    positives = np.array([row.target == 1 for row in rows], dtype=bool)
    negatives = ~positives
    if not positives.any() or not negatives.any():
        return None
    thresholds = np.r_[np.inf, np.unique(scores)[::-1]]
    alerts = scores[None, :] >= thresholds[:, None]
    return Roc(alerts[:, negatives].mean(axis=1), alerts[:, positives].mean(axis=1), thresholds)


def calibration_cutoffs(series_by_name, scores_by_name):
    cutoffs = {}
    for metric in METRICS:
        rows = list(scored_rows(series_by_name, scores_by_name, metric, 'calibration', True))
        curve = roc_curve(rows)
        cutoffs[metric] = curve.selected if curve is not None else None
    return cutoffs


@dataclass(frozen=True)
class OperatingMetrics:
    detected: int
    covered: int
    median_lead: float | None
    false_alarms_per_hour: float | None
    false_minute_fraction: float | None


def operating_metrics(rows, threshold):
    covered, first_alert = set(), {}
    false_episodes = false_minutes = negative_minutes = 0
    previous_false = None
    for row in rows:
        if row.target == 1:
            event = (row.dataset, row.event)
            covered.add(event)
            if row.score >= threshold:
                first_alert.setdefault(event, row.timestamp)
        else:
            negative_minutes += 1
            if row.score >= threshold:
                false_minutes += 1
                if previous_false != (row.dataset, row.timestamp - MINUTE):
                    false_episodes += 1
                previous_false = (row.dataset, row.timestamp)
    leads = [(event - timestamp) / MINUTE for (_, event), timestamp in first_alert.items()]
    return OperatingMetrics(
        len(first_alert), len(covered), np.median(leads) if leads else None,
        60 * false_episodes / negative_minutes if negative_minutes else None,
        false_minutes / negative_minutes if negative_minutes else None,
    )
