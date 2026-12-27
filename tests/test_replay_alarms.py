import unittest
from datetime import datetime

from src.stream_replay import StreamReplay


class ReplayAlarmsTest(unittest.TestCase):
    def test_status_matches_history_when_changing_rules(self):
        player = StreamReplay()
        self.addCleanup(player.close)
        minute = player.series.index_at(datetime(2016, 10, 10, 1))
        player._go_to(minute + 1)
        for rule, confirm, expected in [
            ('strict', True, True),
            ('confidence', True, False),
            ('confidence', False, True),
            ('strict', False, True),
        ]:
            with self.subTest(rule=rule, confirm=confirm):
                player.rule.value = rule
                player.confirm.value = confirm
                self.assertEqual('Тревога на горизонте' in player.summary.value, expected)
                spans = player.series.alarm_spans(
                    minute + 1, 1, player._cutoffs(), player._required_indicators(),
                )
                self.assertEqual(any(end == 0 for _, end in spans), expected)

    def test_roc_recalibrates_on_detector_change(self):
        player = StreamReplay()
        self.addCleanup(player.close)
        player.rule.value = 'roc'
        self.assertAlmostEqual(player._cutoffs()['ac1'], 0.885)
        player.detector.value = 'legacy'
        self.assertIn('ROC отключён', player.notice.value)
        player.confirm.value = False
        self.assertAlmostEqual(player._cutoffs()['ac1'], 0.02)
        self.assertEqual(player._required_indicators(), 1)

    def test_complex_replay_uses_only_past_and_matches_chart(self):
        player = StreamReplay()
        self.addCleanup(player.close)
        player.rule.value = 'complex'
        player.layers['score'].value = True
        series = player.series
        minute = series.index_at(datetime(2016, 10, 9, 20, 34))
        player._go_to(minute + 1)
        self.assertIn('Тревога на горизонте', player.summary.value)
        self.assertIn('Ускорение', player.metrics.value)
        self.assertAlmostEqual(player._cutoffs()['complex'], 0.644484055)
        self.assertTrue(series.alarm_spans(minute + 1, 1, player._cutoffs(), 1))
        _, scores = series.score_history(minute, 1, 'complex')
        self.assertAlmostEqual(scores[-1], 0.684506690)
        series.values[minute:] = 1e9
        series._forecasts.clear()
        series._complex_parts.clear()
        _, changed = series.score_history(minute, 1, 'complex')
        self.assertEqual(scores[-1], changed[-1])
        player.rule.value = 'strict'
        self.assertEqual(player._required_indicators(), 2)
