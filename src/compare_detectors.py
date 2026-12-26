"""Reproduce the two label sets on the same saved forecasts."""
from dataclasses import asdict, replace

import numpy as np

from .adaptive_detector import DEFAULT, adaptive_events
from .retweet_data import MINUTE, ROOT, STEP, dataset_name, output_path, read_observations, retweet_sources, write_csv
from .retweet_evaluation import (
    calibration_cutoffs, label_series, operating_metrics, read_scores, roc_curve,
    scored_rows, write_labels,
)
from .warning_signals import CONFIDENCE_CUTOFF, METRICS, STRICT_CUTOFF, STRICT_INDICATORS

OUTPUT = ROOT / 'outputs' / 'comparison'
DETECTORS = ('legacy', 'adaptive')


def save_table(name, rows):
    write_csv(OUTPUT / name, list(rows[0]), (row.values() for row in rows))


def event_rows(name, series, observations):
    adaptive = series.thresholds is not None
    for start, last in series.events:
        until = last + (STEP if adaptive else MINUTE)
        times = [start + i * STEP for i in range((until - start) // STEP)]
        valid = [t for t in times if t in observations]
        peak = max(valid, key=observations.get)
        base = series.background[start] if adaptive else series.threshold / 6
        split = 'test' if start >= series.test_start else (
            'calibration' if start >= series.reference_end else 'reference'
        )
        yield dict(dataset=name, detector='adaptive' if adaptive else 'legacy', split=split,
                   start=start, end_exclusive=until, duration_s=(until - start).total_seconds(),
                   observed_bins=len(valid), peak_y=observations[peak], peak_time=peak,
                   rise_per_min=(observations[peak] - observations[start]) / ((peak - start) / MINUTE)
                   if peak > start else None,
                   volume=sum(observations[t] for t in valid), baseline=base,
                   excess=sum(max(0, observations[t] - base) for t in valid))


def evaluate(series, scores, detector):
    cutoffs = calibration_cutoffs(series, scores)
    for name in [*series, 'all']:
        group = series if name == 'all' else {name: series[name]}
        for metric in [*METRICS, 'strict']:
            rows = list(scored_rows(group, scores, metric, 'test'))
            short_rows = list(scored_rows(group, scores, metric, 'test', True))
            all_curve = roc_curve(rows) if metric != 'strict' else None
            short_curve = roc_curve(short_rows) if metric != 'strict' else None
            rules = {'strict': 1} if metric == 'strict' else {
                'confidence': CONFIDENCE_CUTOFF, 'roc': cutoffs[metric],
            }
            for rule, threshold in rules.items():
                stats = operating_metrics(rows, threshold if threshold is not None else np.inf)
                yield dict(dataset=name, detector=detector, metric=metric, rule=rule,
                           threshold=threshold, test_events=sum(s.test_events for s in group.values()),
                           positives=sum(r.target for r in rows), negatives=sum(1-r.target for r in rows),
                           short_negatives=sum(1-r.target for r in short_rows),
                           auc_short=short_curve.auc if short_curve else None,
                           auc_all=all_curve.auc if all_curve else None, **asdict(stats))


def compare():
    series = {key: {} for key in DETECTORS}
    scores, counts, events = {}, [], []
    for path in retweet_sources():
        name = dataset_name(path)
        observations = read_observations(path)
        scores[name] = read_scores(output_path(path, 'scores.csv'))
        for values in scores[name].values():
            votes = sum(values.get(key, np.nan) >= STRICT_CUTOFF for key in METRICS)
            values['strict'] = int(votes >= STRICT_INDICATORS)
        for key in DETECTORS:
            s = series[key][name] = label_series(observations, key)
            write_labels(OUTPUT / name / f'{key}_labels.csv', s)
            events.extend(event_rows(name, s, observations))
            counts.append(dict(dataset=name, detector=key, total=len(s.events),
                               reference=sum(t < s.reference_end for t, _ in s.events),
                               calibration=sum(s.reference_end <= t < s.test_start for t, _ in s.events),
                               test=s.test_events, short_peaks=len(s.short_peaks)))
    metrics = [row for key in DETECTORS for row in evaluate(series[key], scores, key)]
    save_table('counts.csv', counts)
    save_table('metrics.csv', metrics)
    save_table('events.csv', events)
    return series, counts, metrics


def sensitivity(series):
    rows = []
    for path in retweet_sources():
        name = dataset_name(path)
        baseline = series['legacy'][name]
        observations = read_observations(path)
        for config in (replace(DEFAULT, min_active=10), DEFAULT, replace(DEFAULT, min_active=14),
                       replace(DEFAULT, background_minutes=120)):
            events = (series['adaptive'][name].events if config == DEFAULT
                      else adaptive_events(observations, config)[0])
            rows.append(dict(dataset=name, **asdict(config), total=len(events),
                             test=sum(t >= baseline.test_start for t, _ in events)))
    save_table('sensitivity.csv', rows)
    return rows


if __name__ == '__main__':
    series, counts, metrics = compare()
    sensitivity(series)
    for row in counts:
        print(row)
    for row in metrics:
        if row['dataset'] == 'all':
            print(row)
