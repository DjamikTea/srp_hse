import asyncio
from bisect import bisect_left, bisect_right
from datetime import datetime
from html import escape
from time import monotonic

import ipywidgets as widgets
import numpy as np

from . import complex_alarm
from .replay_plot import AVALANCHE, DEFAULT_WINDOW, MAX_WINDOW, MIN_WINDOW, SHORT_PEAK, ReplayChart
from .retweet_data import (
    BINS_PER_MINUTE, MINUTE, STEP, dataset_name, output_path, read_observations, retweet_sources,
)
from .retweet_evaluation import (
    MAX_LEAD, MERGE_MINUTES, MIN_LEAD, PERSISTENCE_WINDOW, calibration_cutoffs, label_series, read_scores,
    roc_curve, ScoredMinute,
)
from .warning_signals import (
    CONFIDENCE_CUTOFF, STRICT_CUTOFF, STRICT_INDICATORS, GAP_BINS, METRICS, WINDOW_BINS, bootstrap_draws, compare_windows,
    comparison_windows, indicators, observation_grid,
)


ROC_MAX_FPR = 0.05
WARMUP_STEPS = 2 * WINDOW_BINS + GAP_BINS
TIMESTAMP_FORMAT = '%Y-%m-%d %H:%M:%S'
CONFIRMATION_MINUTES = {
    AVALANCHE: PERSISTENCE_WINDOW,
    # Check the peak's full window and any later candidate that can merge across it.
    SHORT_PEAK: max(2 * PERSISTENCE_WINDOW - 1, MERGE_MINUTES),
}


def score_triggers(score, cutoff):
    return cutoff is not None and np.isfinite(score) and score >= cutoff


def confirmed_roc_cutoff(series, scores):
    # Two votes at a common threshold are equivalent to thresholding the second score.
    rows = []
    for name, record in series.items():
        for timestamp, label in record.labels.items():
            if label.split != 'calibration':
                continue
            values = scores[name].get(timestamp, {})
            valid = sorted(values[m] for m in METRICS if m in values and np.isfinite(values[m]))
            if len(valid) >= STRICT_INDICATORS:
                rows.append(ScoredMinute(name, timestamp, label.target, label.event, valid[-STRICT_INDICATORS]))
    curve = roc_curve(rows)
    if curve is None:
        return None
    allowed = curve.fpr <= ROC_MAX_FPR
    # Thresholds descend from infinity, so a tie favours fewer alarms.
    quality = np.where(allowed, curve.tpr - curve.fpr, -np.inf)
    return curve.thresholds[np.argmax(quality)]


class ReplaySeries:
    def __init__(self, observations, detector='adaptive'):
        self.first, self.values = observation_grid(observations)
        self.last_index = len(self.values) - 1
        self.observed_indices = np.flatnonzero(np.isfinite(self.values))
        self.draws = bootstrap_draws()
        warmup_end = self.time_at(WARMUP_STEPS)
        minute_alignment = (-warmup_end.second) % 60 // STEP.seconds
        self.initial_index = WARMUP_STEPS + minute_alignment
        if self.initial_index > self.last_index:
            self.initial_index = 0
        self._forecasts = {}
        self._complex_parts = {}
        self._background_levels = {}
        try:
            self.labelled = label_series(observations, detector)
        except ValueError:
            self.labelled = None
        self.event_starts = {} if self.labelled is None else {
            AVALANCHE: [start for start, _ in self.labelled.events],
            SHORT_PEAK: self.labelled.short_peaks,
        }

    def time_at(self, index):
        return self.first + index * STEP

    def index_at(self, timestamp):
        if timestamp < self.first or timestamp > self.time_at(self.last_index):
            raise ValueError('Время должно попадать в диапазон выбранного ряда.')
        return (timestamp - self.first) // STEP

    def last_observation(self, index):
        previous = self.observed_indices.searchsorted(index, side='right') - 1
        observed = self.observed_indices[previous]
        return self.time_at(int(observed)), int(self.values[observed])

    def forecast(self, index):
        minute_index = self._minute_index(index)
        if minute_index not in self._forecasts:
            windows = comparison_windows(self.values, minute_index)
            self._forecasts[minute_index] = (
                (indicators(windows[0]), compare_windows(*windows, self.draws))
                if windows is not None else None
            )
        return self.time_at(minute_index), self._forecasts[minute_index]

    def _minute_index(self, index):
        return index - self.time_at(index).second // STEP.seconds

    def background_level(self, index):
        minute_index = self._minute_index(index)
        if minute_index not in self._background_levels:
            windows = comparison_windows(self.values, minute_index)
            self._background_levels[minute_index] = (
                float(np.nanmean(windows[1])) if windows is not None else None
            )
        return self._background_levels[minute_index]

    def activity_threshold(self, current):
        if self.labelled is None:
            return None
        if self.labelled.thresholds is not None:
            value = self.labelled.thresholds.get(current, np.nan)
            return value if np.isfinite(value) else None
        if current < self.labelled.reference_end:
            return None
        return float(self.labelled.threshold)

    def _minute_indices(self, index, window):
        first = max(0, index - int(window * BINS_PER_MINUTE))
        first += (-self.time_at(first).second) % 60 // STEP.seconds
        return np.arange(first, index + 1, BINS_PER_MINUTE)

    def background_history(self, index, window):
        indices = self._minute_indices(index, window)
        values = np.asarray([self.background_level(int(i)) for i in indices], dtype=float)
        if indices.size and indices[-1] < index:
            indices = np.r_[indices, index]
            values = np.r_[values, values[-1]]
        return (indices - index) / BINS_PER_MINUTE, values

    def activity_history(self, index, window):
        current = self.time_at(index)
        if self.labelled is not None and self.labelled.thresholds is not None:
            indices = np.arange(max(0, index - int(window * BINS_PER_MINUTE)), index + 1)
            levels = np.array([self.labelled.thresholds[self.time_at(int(i))] for i in indices])
            return (indices - index) / BINS_PER_MINUTE, levels
        threshold = self.activity_threshold(current)
        if threshold is None:
            return np.empty(0), np.empty(0)
        first = (self.labelled.reference_end - self.first) // STEP
        indices = self._minute_indices(index, window)
        indices = indices[(indices >= first) & (indices < index)]
        indices = np.r_[indices, index]
        return (indices - index) / BINS_PER_MINUTE, np.full(len(indices), threshold / BINS_PER_MINUTE)

    def interval_averages(self, index, window, interval, running=False):
        first = max(0, index - int(window * BINS_PER_MINUTE))
        timestamp = self.time_at(first)
        midnight = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
        seconds = (timestamp - midnight).seconds
        bins = interval // STEP.seconds
        offset = seconds % interval // STEP.seconds
        ends = [*range(first + bins - offset, index + 1, bins), index + 1]
        start = max(0, first - offset)
        origin = start
        averages = []
        for end in ends:
            values = self.values[start:end]
            present = np.isfinite(values)
            if running:
                count = np.cumsum(present)
                total = np.cumsum(np.where(present, values, 0))
                averages.extend(np.divide(total, count, out=np.full(values.shape, np.nan), where=count > 0))
            else:
                averages.append(values[present].mean() if present.any() else np.nan)
            start = end
        indices = np.arange(origin, index + 1) if running else np.asarray(ends) - 1
        return (indices - index) / BINS_PER_MINUTE, np.asarray(averages)

    def complex_parts(self, index):
        minute = self._minute_index(index)
        if minute not in self._complex_parts:
            history = []
            for age in range(complex_alarm.HISTORY):
                previous = minute - age * BINS_PER_MINUTE
                if previous < 0:
                    break
                _, forecast = self.forecast(previous)
                if forecast is None or not np.isfinite(forecast[1][:, 3]).all():
                    break
                history.append(forecast[1][:, 3])
            self._complex_parts[minute] = complex_alarm.components(self.values, minute, history)
        return self._complex_parts[minute]

    def score_history(self, index, window, metric):
        indices = self._minute_indices(index, window)
        if metric == 'complex':
            scores = [complex_alarm.weighted_score(self.complex_parts(int(i))) for i in indices]
            return (indices - index) / BINS_PER_MINUTE, np.asarray(scores)
        metric_index = tuple(METRICS).index(metric)
        scores = []
        for i in indices:
            _, forecast = self.forecast(int(i))
            scores.append(forecast[1][metric_index, 3] if forecast is not None else np.nan)
        return (indices - index) / BINS_PER_MINUTE, np.asarray(scores)

    def alarm_spans(self, index, window, cutoffs, required):
        metrics = ('complex',) if 'complex' in cutoffs else METRICS
        thresholds = [cutoffs.get(metric) for metric in metrics]
        if sum(cutoff is not None and np.isfinite(cutoff) for cutoff in thresholds) < required:
            return []
        first = max(0, index - int(window * BINS_PER_MINUTE))
        spans = []
        for minute in range(self._minute_index(first), index, BINS_PER_MINUTE):
            if 'complex' in cutoffs:
                scores = [complex_alarm.weighted_score(self.complex_parts(minute))]
            else:
                _, forecast = self.forecast(minute)
                if forecast is None:
                    continue
                scores = forecast[1][:, 3]
            votes = sum(score_triggers(score, cutoff) for score, cutoff in zip(scores, thresholds))
            if votes < required:
                continue
            left = (max(first, minute) - index) / BINS_PER_MINUTE
            right = (min(index, minute + BINS_PER_MINUTE) - index) / BINS_PER_MINUTE
            if spans and spans[-1][1] == left:
                left = spans.pop()[0]
            spans.append((left, right))
        return spans

    def history(self, index, window_minutes=60):
        first = max(0, index - int(window_minutes * BINS_PER_MINUTE))
        minutes = np.arange(first - index, 1) / BINS_PER_MINUTE
        return minutes, self.values[first : index + 1]

    def preview(self, index, window_minutes):
        last = min(self.last_index, index + int(window_minutes * BINS_PER_MINUTE))
        minutes = np.arange(last - index + 1) / BINS_PER_MINUTE
        return minutes, self.values[index : last + 1]

    def confirmed_events(self, start, current):
        if self.labelled is None or (
            self.labelled.thresholds is None and current < self.labelled.reference_end
        ):
            return {}
        events = {}
        for kind, times in self.event_starts.items():
            available_until = current - CONFIRMATION_MINUTES[kind] * MINUTE
            events[kind] = times[bisect_left(times, start) : bisect_right(times, available_until)]
        return events

    def last_confirmed_avalanche(self, current):
        starts = self.confirmed_events(self.first, current).get(AVALANCHE, [])
        return starts[-1] if starts else None


def forecast_table(forecast, cutoffs, required_indicators=1):
    cells = ('Индикатор', 'Значение', 'Δ к фону', '95%-й ДИ для Δ', 'Балл', 'Порог', 'Состояние')
    rows = ['<tr>' + ''.join(f'<th scope="col">{cell}</th>' for cell in cells) + '</tr>']
    triggered = []
    available = 0
    for index, (metric, title) in enumerate(METRICS.items()):
        cutoff = cutoffs.get(metric)
        current, delta, low, high, score = (np.nan,) * 5
        if forecast is not None:
            current = forecast[0][index]
            delta, low, high, score = forecast[1][index]
        scored = np.isfinite(score)
        if cutoff is None:
            cutoff_text, state = '—', 'Нет порога'
        elif not scored:
            cutoff_text, state = ('выкл.' if np.isinf(cutoff) else f'{cutoff:.3f}'), 'Нет оценки'
        elif np.isinf(cutoff):
            cutoff_text, state = 'выкл.', 'Тревога отключена'
        else:
            cutoff_text = f'{cutoff:.3f}'
            available += 1
            state = 'Тревоги нет'
            if score_triggers(score, cutoff):
                triggered.append(title)
                state = (
                    '<strong style="color:#a52028">Тревога</strong>'
                    if required_indicators == 1 else 'Порог превышен'
                )
        interval = f'[{low:.4g}; {high:.4g}]' if np.isfinite(low) and np.isfinite(high) else '—'
        cells = (
            title, f'{current:.4g}' if np.isfinite(current) else '—',
            f'{delta:.4g}' if np.isfinite(delta) else '—', interval,
            f'{score:.3f}' if scored else '—', cutoff_text, state,
        )
        rows.append('<tr>' + ''.join(f'<td>{cell}</td>' for cell in cells) + '</tr>')
    if len(triggered) >= required_indicators:
        status = (
            f'<strong style="color:#a52028">Тревога на горизонте {MIN_LEAD}–{MAX_LEAD} мин · '
            + ', '.join(triggered) + '</strong>'
        )
    else:
        status = 'Тревоги нет' if available >= required_indicators else 'Нет оценки тревоги'
    table = '<table style="font:13px system-ui,sans-serif">' + ''.join(rows) + '</table>'
    return status, table


def complex_table(parts, cutoff):
    if parts is None or cutoff is None:
        return 'Нет оценки комплексной тревоги', ''
    score = complex_alarm.weighted_score(parts)
    state = (f'<strong style="color:#a52028">Тревога на горизонте {MIN_LEAD}–{MAX_LEAD} мин</strong>'
             if score_triggers(score, cutoff) else 'Тревоги нет')
    status = f'{state} · балл {score:.5f} · порог {cutoff:.5f}'
    rows = ['<tr><th>Признак</th><th>Балл</th><th>Вес</th><th>Вклад</th></tr>']
    for name, weight in complex_alarm.WEIGHTS.items():
        value = parts[name]
        rows.append(f'<tr><td>{name}</td><td>{value:.3f}</td><td>{weight:.0%}</td>'
                    f'<td>{weight * value:.3f}</td></tr>')
    return status, '<table>' + ''.join(rows) + '</table>'


class StreamReplay:
    def __init__(self):
        self.sources = {dataset_name(path): path for path in retweet_sources()}
        if not self.sources:
            raise FileNotFoundError('В папке Twitter не найдены файлы ретвитов.')
        default = '2016_Rtw2' if '2016_Rtw2' in self.sources else next(iter(self.sources))
        self.dataset = widgets.Dropdown(
            options=list(self.sources), value=default, description='Ряд',
        )
        self.detector = widgets.Dropdown(
            options=[('Адаптивный', 'adaptive'), ('Исходный P99', 'legacy')], description='Детектор',
        )
        self.speed = widgets.IntSlider(value=1, min=1, max=200, description='Скорость ×')
        self.rule = widgets.ToggleButtons(
            options=[('Строгий', 'strict'), ('95%-й ДИ', 'confidence'), ('Пороги ROC', 'roc'),
                     ('Комплексный', 'complex')],
            description='Тревога',
        )
        self.confirm = widgets.Checkbox(
            value=True, description='Подтверждение вторым индикатором', indent=False,
            layout=widgets.Layout(width='330px'),
        )
        self.position = widgets.IntSlider(
            description='Время', readout=False, continuous_update=False,
            layout=widgets.Layout(width='100%'),
        )
        self.history_window = widgets.FloatSlider(
            value=DEFAULT_WINDOW, min=MIN_WINDOW, max=MAX_WINDOW, step=0.1,
            description='Окно ±, мин', readout_format='.2f', continuous_update=False,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='290px'),
        )
        self.y_scale = widgets.Dropdown(
            options=[('Логарифмическая', 'symlog'), ('Линейная', 'linear')],
            description='Ось Y', layout=widgets.Layout(width='220px'),
        )
        self.y_auto = widgets.Checkbox(
            value=True, description='Авто Y', indent=False, layout=widgets.Layout(width='85px'),
        )
        self.y_max = widgets.BoundedIntText(
            value=100, min=1, max=2_147_483_647, disabled=True,
            description='Макс. Y', layout=widgets.Layout(width='160px'),
        )
        self.chart_type = widgets.Dropdown(
            options=[('Линия', 'line'), ('Свечи', 'candles')], description='График',
            layout=widgets.Layout(width='190px'),
        )
        self.candle_interval = widgets.Dropdown(
            options=[('30 с', 30), ('1 мин', 60), ('3 мин', 180), ('5 мин', 300),
                     ('15 мин', 900), ('30 мин', 1800)],
            value=60, description='Интервал', disabled=True, layout=widgets.Layout(width='200px'),
        )
        self.layers = {
            key: widgets.Checkbox(
                value=enabled, description=label, indent=False, layout=widgets.Layout(width=width),
            )
            for key, label, enabled, width in (
                ('observations', 'Полученные данные', True, '175px'),
                ('background', 'Фон y', True, '95px'),
                ('activity', 'Порог активности', True, '155px'),
                ('minute_average', 'Среднее за интервал', False, '180px'),
                ('preview', 'Предпросмотр', True, '130px'),
                ('events', 'Метки событий', True, '135px'),
                ('alarms', 'Зоны тревоги', True, '130px'),
                ('score', 'Балл и порог тревоги', False, '185px'),
            )
        }
        self.score_metric = widgets.Dropdown(
            options=[(label, metric) for metric, label in METRICS.items()], value='skewness',
            description='Индикатор', disabled=True, layout=widgets.Layout(width='230px'),
        )
        self.layer_notice = widgets.HTML()
        self.timestamp = widgets.Text(
            placeholder='ГГГГ-ММ-ДД ЧЧ:ММ:СС', description='Метка',
            layout=widgets.Layout(width='270px'),
        )
        self.mark = widgets.Button(
            description='Поставить метку и перейти', layout=widgets.Layout(width='auto'),
        )
        self.play = widgets.Button(description='Пуск', icon='play', button_style='primary')
        self.pause = widgets.Button(description='Пауза', icon='pause', disabled=True)
        self.step = widgets.Button(description='Шаг +10 с', icon='step-forward')
        self.summary = widgets.HTML()
        self.notice = widgets.HTML()
        self.metrics = widgets.HTML(layout=widgets.Layout(overflow='auto'))
        self.chart = ReplayChart(self._apply_chart_zoom)
        self.view = widgets.VBox([
            widgets.HBox([self.dataset, self.detector, self.speed], layout=widgets.Layout(flex_flow='row wrap')),
            widgets.HBox(
                [self.play, self.pause, self.step], layout=widgets.Layout(flex_flow='row wrap'),
            ),
            self.position,
            widgets.HBox([self.timestamp, self.mark], layout=widgets.Layout(flex_flow='row wrap')),
            self.summary, self.rule, self.confirm, self.notice,
            widgets.HBox(
                [self.history_window, self.y_scale, self.y_auto, self.y_max,
                 self.chart_type, self.candle_interval],
                layout=widgets.Layout(flex_flow='row wrap'),
            ),
            widgets.HBox(
                [*self.layers.values(), self.score_metric],
                layout=widgets.Layout(flex_flow='row wrap'),
            ),
            self.layer_notice, self.chart.view, self.metrics,
        ])

        self.series = None
        self.bookmark = None
        self._task = None
        self._updating_position = False
        self._roc_cutoffs = None
        self._confirmed_cutoff = None
        self._complex_cutoff = None
        self.dataset.observe(self._select_dataset, names='value')
        self.detector.observe(self._change_detector, names='value')
        self.position.observe(self._seek, names='value')
        self.history_window.observe(self._render_status, names='value')
        self.history_window.observe(self._render_chart, names='value')
        self.y_scale.observe(self._reset_chart_y_zoom, names='value')
        self.y_auto.observe(self._toggle_y_autoscale, names='value')
        self.y_max.observe(self._reset_chart_y_zoom, names='value')
        self.chart_type.observe(self._change_layers, names='value')
        self.candle_interval.observe(self._render_chart, names='value')
        for checkbox in self.layers.values():
            checkbox.observe(self._change_layers, names='value')
        self.score_metric.observe(self._render_chart, names='value')
        self.confirm.observe(self._change_rule, names='value')
        self.rule.observe(self._change_rule, names='value')
        self.mark.on_click(self._mark_time)
        self.play.on_click(self._start)
        self.pause.on_click(self._pause)
        self.step.on_click(self._step_once)
        self._select_dataset()

    def _change_detector(self, _):
        self._roc_cutoffs = None
        self._confirmed_cutoff = None
        self._complex_cutoff = None
        self._select_dataset(keep_position=True)

    def _select_dataset(self, _=None, keep_position=False):
        self._pause()
        if not keep_position:
            self.bookmark = None
        self.chart.reset_horizontal_pan()
        self.chart.reset_vertical_zoom()
        try:
            self.series = ReplaySeries(
                read_observations(self.sources[self.dataset.value]), self.detector.value,
            )
        except (OSError, ValueError, KeyError) as error:
            self.series = None
            self.chart.clear()
            self.summary.value = 'Не удалось открыть ряд.'
            self.metrics.value = ''
            self.layer_notice.value = ''
            self.notice.value = escape(str(error))
            self._update_buttons()
            return
        self._updating_position = True
        try:
            self.position.max = self.series.last_index
            if not keep_position:
                self.position.value = self.series.initial_index
        finally:
            self._updating_position = False
        self._set_timestamp_input()
        self._show_rule_notice()
        self._render()

    def _set_timestamp_input(self):
        self.timestamp.value = self.series.time_at(self.position.value).strftime(TIMESTAMP_FORMAT)

    def _mark_time(self, _):
        try:
            requested = datetime.fromisoformat(self.timestamp.value.strip())
        except ValueError:
            self.notice.value = 'Введите дату и время в формате ГГГГ-ММ-ДД ЧЧ:ММ:СС.'
            return
        if requested.tzinfo is not None:
            self.notice.value = 'Укажите время ряда без смещения часового пояса.'
            return
        try:
            self.bookmark = self.series.index_at(requested)
        except ValueError as error:
            self.notice.value = escape(str(error))
            return
        self._pause()
        self._go_to(self.bookmark)
        self._set_timestamp_input()
        self._show_rule_notice()

    def _seek(self, _):
        if not self._updating_position and self.series is not None:
            self._pause()
            self.chart.reset_horizontal_pan()
            self._set_timestamp_input()
            self._show_rule_notice()
            self._render()

    def _go_to(self, index):
        self.chart.reset_horizontal_pan()
        self._updating_position = True
        try:
            self.position.value = index
        finally:
            self._updating_position = False
        self._render()

    def _step_once(self, _):
        self._pause()
        self._go_to(min(self.series.last_index, self.position.value + 1))

    def _change_rule(self, _):
        self._show_rule_notice()
        if self.series is not None:
            self._render_status()
            if self.layers['score'].value or self.layers['alarms'].value:
                self._render_chart()

    def _change_layers(self, _):
        self.score_metric.disabled = not self.layers['score'].value
        self.candle_interval.disabled = (
            self.chart_type.value != 'candles' and not self.layers['minute_average'].value
        )
        self._render_chart()

    def _show_rule_notice(self):
        self.confirm.disabled = self.rule.value in ('strict', 'complex')
        self.confirm.layout.display = 'none' if self.rule.value == 'complex' else ''
        self.score_metric.layout.display = 'none' if self.rule.value == 'complex' else ''
        self.notice.value = ''
        if self.rule.value == 'strict':
            self.notice.value = 'Тревога, если хотя бы два индикатора набрали 0,90 за одну минуту.'
            return
        if self.rule.value == 'confidence':
            self.notice.value = (
                'Два балла от 0,95 в одну минуту.' if self.confirm.value
                else 'Достаточно одного балла от 0,95.'
            )
            return
        if self.rule.value == 'complex':
            if self._complex_cutoff is None:
                self._load_complex()
            if self._complex_cutoff is not None:
                self.notice.value = (
                    'Максимумы трёх баллов за 5 минут, рост за 5, 10 и 15 минут и ускорение. '
                    'Порог выбран по охвату лавин при ограничении 5% ложных минут на калибровке.'
                )
                if self.series and self.series.labelled:
                    self.notice.value += f' Тест с {self.series.labelled.test_start:%d.%m %H:%M}.'
            return
        if self._roc_cutoffs is None:
            self._load_roc()
        if self._roc_cutoffs is None:
            return
        if not self.confirm.value:
            self.notice.value = 'Исходные пороги ROC по отдельным индикаторам. Достаточно одного сигнала.'
        elif self._confirmed_cutoff is None:
            self.notice.value = 'Для калибровки ROC нужны оба класса.'
        elif np.isinf(self._confirmed_cutoff):
            self.notice.value = 'ROC отключён. При лимите 5% ложных минут на калибровке нет порога с положительным индексом Юдена.'
        else:
            self.notice.value = (
                f'Два балла от {self._confirmed_cutoff:.3f} в одну минуту. '
                'При подборе порога ROC допускается до 5% ложных минут на калибровке.'
            )

    def _load_complex(self):
        try:
            rows = complex_alarm.dataset_rows(self.sources, self.detector.value, ('calibration',))
        except (OSError, ValueError, KeyError) as error:
            self.notice.value = f'Проверьте расчёт в 02_warning_signals.ipynb. {escape(str(error))}'
            return
        self._complex_cutoff = complex_alarm.calibrate(rows['calibration'])
        if self._complex_cutoff is None:
            self.notice.value = 'Для комплексного режима нужны оба класса на калибровке.'

    def _load_roc(self):
        score_paths = {name: output_path(path, 'scores.csv') for name, path in self.sources.items()}
        if any(not path.is_file() for path in score_paths.values()):
            self.notice.value = (
                'Для порогов ROC выполните <code>02_warning_signals.ipynb</code>, '
                'затем выберите режим ROC снова. Порог 0,95 доступен сразу.'
            )
            return
        try:
            series = {
                name: label_series(read_observations(path), self.detector.value)
                for name, path in self.sources.items()
            }
            scores = {name: read_scores(path) for name, path in score_paths.items()}
            self._confirmed_cutoff = confirmed_roc_cutoff(series, scores)
            self._roc_cutoffs = calibration_cutoffs(series, scores)
        except (OSError, ValueError, KeyError) as error:
            self.notice.value = f'Не удалось определить пороги ROC. {escape(str(error))}'

    def _cutoffs(self):
        if self.rule.value == 'complex':
            return {'complex': self._complex_cutoff}
        if self.rule.value == 'strict':
            return dict.fromkeys(METRICS, STRICT_CUTOFF)
        if self.rule.value == 'confidence':
            return dict.fromkeys(METRICS, CONFIDENCE_CUTOFF)
        if self.confirm.value:
            return dict.fromkeys(METRICS, self._confirmed_cutoff)
        return self._roc_cutoffs or {}

    def _required_indicators(self):
        if self.rule.value == 'complex':
            return 1
        return STRICT_INDICATORS if self.rule.value == 'strict' or self.confirm.value else 1

    def _update_buttons(self):
        ended = self.series is None or self.position.value >= self.series.last_index
        playing = self._task is not None
        self.play.disabled = ended or playing
        self.pause.disabled = not playing
        self.step.disabled = ended
        self.mark.disabled = self.series is None
        self.position.disabled = self.series is None

    def _render_status(self, _=None):
        if self.series is None:
            return
        index = self.position.value
        moment = self.series.time_at(index)
        observed_at, value = self.series.last_observation(index)
        forecast_at, forecast = self.series.forecast(index)
        if self.rule.value == 'complex':
            status, table = complex_table(self.series.complex_parts(index), self._complex_cutoff)
        else:
            status, table = forecast_table(forecast, self._cutoffs(), self._required_indicators())
        observation = f'y = {value:,}' if observed_at == moment else (
            f'Пропуск · последнее y = {value:,} в {observed_at:%H:%M:%S}'
        )
        marker = ''
        if self.bookmark is not None and self.bookmark <= index:
            marker = f' · Метка {self.series.time_at(self.bookmark):{TIMESTAMP_FORMAT}}'
        ended = ' · Конец ряда' if index == self.series.last_index else ''
        avalanche = self.series.last_confirmed_avalanche(moment)
        if avalanche is None and self.series.activity_threshold(moment) is None:
            event_status = 'Разметка лавин пока недоступна: недостаточно данных для порога.'
        elif avalanche is None:
            event_status = 'К текущему моменту лавины не подтверждены.'
        else:
            event_status = f'Начало последней подтверждённой лавины: {avalanche:%d.%m.%Y %H:%M:%S}.'
            if moment - avalanche > self.history_window.value * MINUTE:
                event_status += ' Начало за пределами окна графика.'
        self.summary.value = (
            f'<div style="font:14px/1.5 system-ui,sans-serif">'
            f'<strong>{moment:{TIMESTAMP_FORMAT}}</strong> · {observation}{marker}{ended}<br>'
            f'{status} · расчёт на {forecast_at:%H:%M}<br>'
            f'{event_status}</div>'
        )
        self.metrics.value = table

    def _render(self):
        self._update_buttons()
        self._render_status()
        self._render_chart()

    def _toggle_y_autoscale(self, _):
        self.y_max.disabled = self.y_auto.value
        self._reset_chart_y_zoom()

    def _reset_chart_y_zoom(self, _=None):
        self.chart.reset_vertical_zoom()
        self._render_chart()

    def _apply_chart_zoom(self, window):
        if self.history_window.value == window:
            self._render_chart()
        else:
            self.history_window.value = window

    def _render_chart(self, _=None):
        if self.series is not None:
            current = self.series.time_at(self.position.value)
            layers = {name for name, checkbox in self.layers.items() if checkbox.value}
            labelled = self.series.labelled
            notice = ''
            if 'activity' in layers and labelled is not None and labelled.thresholds is not None:
                notice = 'Порог старта по предыдущим 60 минутам. Пробелы означают нехватку данных.'
            elif 'activity' in layers and labelled is not None and current < labelled.reference_end:
                notice = f'Порог активности появится после {labelled.reference_end:%d.%m.%Y %H:%M}.'
            self.layer_notice.value = notice
            metric = 'complex' if self.rule.value == 'complex' else self.score_metric.value
            cutoffs = self._cutoffs()
            required = self._required_indicators()
            self.chart.update(
                self.series, self.position.value, self.bookmark, self.history_window.value,
                y_scale=self.y_scale.value, y_max=None if self.y_auto.value else self.y_max.value,
                layers=layers, score_metric=metric, score_cutoff=cutoffs.get(metric),
                candle_interval=self.candle_interval.value if self.chart_type.value == 'candles' else None,
                average_interval=self.candle_interval.value,
                alarm_cutoffs=cutoffs, required_indicators=required,
                playing=self._task is not None,
            )

    def _start(self, _):
        if self.play.disabled:
            return
        self._task = asyncio.create_task(self._run())
        self._update_buttons()
        self._render_chart()

    def _pause(self, _=None):
        was_playing = self._task is not None
        if self._task is not None:
            self._task.cancel()
            self._task = None
        self._update_buttons()
        if was_playing:
            self._render_chart()

    async def _run(self):
        accrued_steps = 0.0
        previous_time = monotonic()
        previous_speed = self.speed.value
        try:
            while self.position.value < self.series.last_index:
                await asyncio.sleep(0.05)
                now = monotonic()
                accrued_steps += (now - previous_time) * previous_speed / STEP.total_seconds()
                previous_time, previous_speed = now, self.speed.value
                steps = int(accrued_steps)
                if steps:
                    accrued_steps -= steps
                    end = min(self.series.last_index, self.position.value + steps)
                    for index in range(self.position.value + 1, end):
                        self.series.forecast(index)
                    self._go_to(end)
        finally:
            if self._task is asyncio.current_task():
                self._task = None
                self._update_buttons()
                self._render_chart()

    def close(self):
        self._pause()

        def close_tree(widget):
            for child in getattr(widget, 'children', ()):
                close_tree(child)
            widget.close()

        close_tree(self.view)
