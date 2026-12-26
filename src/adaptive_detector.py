"""Causal thresholds and retrospective 10-second event labels."""
from dataclasses import dataclass

import numpy as np

from .retweet_data import BINS_PER_MINUTE, STEP
from .warning_signals import observation_grid


@dataclass(frozen=True)
class DetectorConfig:
    background_minutes: int = 60
    start_z: float = 2.5
    support_z: float = 1.0
    min_active: int = 12

    def __post_init__(self):
        if not (self.background_minutes > 0 and self.start_z > self.support_z > 0
                and 1 <= self.min_active <= WINDOW):
            raise ValueError('Некорректные параметры детектора')


CONFIRM_MINUTES = 5
WINDOW = CONFIRM_MINUTES * BINS_PER_MINUTE
DEFAULT = DetectorConfig()


def rolling_levels(values, config):
    """Exclude the current bin. Limit temporary arrays to a batch of windows."""
    width = config.background_minutes * BINS_PER_MINUTE
    levels = np.full((len(values), 3), np.nan)
    if len(values) <= width:
        return levels
    windows = np.lib.stride_tricks.sliding_window_view(np.log1p(values[:-1]), width)
    for start in range(0, len(windows), 1024):
        batch = windows[start:start + 1024]
        valid = np.isfinite(batch).sum(axis=1) >= 0.9 * width
        if not valid.any():
            continue
        past = batch[valid]
        center = np.nanmedian(past, axis=1)
        mad = np.nanmedian(np.abs(past - center[:, None]), axis=1)
        scale = np.maximum(1.4826 * mad, np.log(2))
        levels[width + start + np.flatnonzero(valid)] = np.column_stack((
            center, center + config.support_z * scale, center + config.start_z * scale,
        ))
    return np.expm1(levels)


def sustained(active, minimum):
    blocks = active.reshape(CONFIRM_MINUTES, BINS_PER_MINUTE)
    return active.sum() >= minimum and (blocks.sum(axis=1) >= 2).sum() >= 4


def adaptive_events(observations, config=DEFAULT):
    first, values = observation_grid(observations)
    background, lower, upper = rolling_levels(values, config).T
    times = [first + i * STEP for i in range(len(values))]
    known = np.isfinite(values) & np.isfinite(upper)
    strong = values > upper
    active = values > lower
    possible = np.pad(active | ~known, (0, WINDOW - 1), constant_values=True)
    events, uncertain, failed = [], set(), []
    i = config.background_minutes * BINS_PER_MINUTE
    while i < len(times):
        if not known[i] or strong[i]:
            window = slice(i, i + WINDOW)
            if (strong[i] and i + WINDOW <= len(times) and known[window].sum() >= 0.9 * WINDOW
                    and sustained(active[window], config.min_active)):
                # Confirm after five minutes. Close after six consecutive bins
                # without support, never bridging a long gap in observations.
                end = i + WINDOW
                quiet = WINDOW - 1 - np.flatnonzero(active[window])[-1]
                while end < len(times) and quiet < BINS_PER_MINUTE:
                    quiet = 0 if active[end] else quiet + 1
                    end += 1
                events.append((times[i], times[end - 1]))
                i = end
                continue
            if sustained(possible[window], config.min_active):
                uncertain.add(times[i])
            elif (strong[i] and i + WINDOW <= len(times) and known[window].all()
                  and not strong[i + 1:i + WINDOW].any()
                  and not active[i + WINDOW - BINS_PER_MINUTE:i + WINDOW].any()):
                failed.append(i)
        i += 1

    # No second trigger is possible inside an isolated peak's five-minute window.
    peaks = [times[i] for i in failed]
    return events, uncertain, peaks, dict(zip(times, upper)), dict(zip(times, background))
