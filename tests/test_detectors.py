import unittest
from datetime import datetime

import numpy as np

from src.adaptive_detector import DEFAULT, WINDOW, adaptive_events, rolling_levels
from src.retweet_data import MINUTE, STEP, read_observations, retweet_sources
from src.retweet_evaluation import forecast_labels, label_series, short_control_minutes
from src.stream_replay import ReplaySeries


START = datetime(2020, 1, 1)
TRIGGER = START + 65 * MINUTE + 2 * STEP


def signal(offsets, missing=()):
    return {TRIGGER + i * STEP: 100 if i in offsets else 1
            for i in range(-392, 100) if i not in missing}


class DetectorTest(unittest.TestCase):
    def test_isolated_and_repeated_spikes(self):
        events, _, peaks, *_ = adaptive_events(signal([0]))
        self.assertEqual(events, [])
        self.assertEqual(peaks, [TRIGGER])
        self.assertFalse(adaptive_events(signal(range(0, 30, 6)))[0])
        self.assertFalse(adaptive_events(signal(range(12)))[0])

    def test_support_hysteresis_and_replay(self):
        samples = signal(set(range(30)) | set(range(34, 41)))
        events, _, peaks, *_ = adaptive_events(samples)
        self.assertEqual(events, [(TRIGGER, TRIGGER + 46 * STEP)])
        self.assertEqual(peaks, [])
        replay = ReplaySeries(samples)
        confirmed = TRIGGER + WINDOW * STEP
        self.assertIsNone(replay.last_confirmed_avalanche(confirmed - STEP))
        self.assertEqual(replay.last_confirmed_avalanche(confirmed), TRIGGER)
        self.assertEqual(replay.activity_threshold(TRIGGER), replay.labelled.thresholds[TRIGGER])

    def test_threshold_uses_only_past(self):
        a = np.arange(500) % 10
        b = a.copy()
        b[400:] = 99999
        np.testing.assert_allclose(rolling_levels(a, DEFAULT)[:401], rolling_levels(b, DEFAULT)[:401])
        self.assertTrue(np.isnan(rolling_levels(a, DEFAULT)[:360]).all())

    def test_gaps_and_truncation(self):
        samples = signal(range(30), missing=range(3, 10))
        _, uncertain, peaks, *_ = adaptive_events(samples)
        self.assertIn(TRIGGER, uncertain)
        self.assertNotIn(TRIGGER, peaks)
        prefix = {t: y for t, y in signal(range(30)).items() if t < TRIGGER + 29 * STEP}
        events, uncertain, peaks, *_ = adaptive_events(prefix)
        self.assertEqual((events, peaks), ([], []))
        self.assertIn(TRIGGER, uncertain)

    def test_forecast_subminute_boundaries(self):
        minutes = [START + i * MINUTE for i in range(160)]
        def labels(events=(), unknown=()):
            return forecast_labels(minutes, events, unknown, START, minutes[120])
        events = [(TRIGGER, TRIGGER + 5 * MINUTE)]
        marked = labels(events)
        self.assertEqual(marked[minutes[35]].target, 0)
        self.assertEqual(marked[minutes[36]].event, TRIGGER)
        self.assertEqual(marked[minutes[60]].event, TRIGGER)
        self.assertNotIn(minutes[61], marked)
        self.assertNotIn(minutes[36], labels(unknown={TRIGGER}))
        self.assertEqual(short_control_minutes([TRIGGER], labels()), set(minutes[36:61]))
        self.assertNotIn(minutes[86], marked)

    def test_original_split_and_reference(self):
        for path, count in zip(retweet_sources(), [0, 5, 0, 0, 0], strict=True):
            obs = read_observations(path)
            old, new = label_series(obs), label_series(obs, 'adaptive')
            self.assertEqual(len(old.events), count)
            self.assertEqual((old.reference_end, old.test_start), (new.reference_end, new.test_start))
            self.assertTrue(all(b < c for (_, b), (c, _) in zip(new.events, new.events[1:])))
            self.assertTrue(all(new.labels[t].target == 0 for t in new.short_controls))
