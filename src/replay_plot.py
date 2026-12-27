from datetime import timedelta
from html import escape
from json import loads
from math import ceil, floor
from pathlib import Path

import ipywidgets as widgets
import numpy as np
from plotly import graph_objects as go
from plotly.offline import get_plotlyjs

from .retweet_data import BINS_PER_MINUTE, MINUTE
from .warning_signals import METRICS


AVALANCHE = 'Лавина'
SHORT_PEAK = 'Короткий всплеск'
DEFAULT_WINDOW = 30
MIN_WINDOW = 1
MAX_WINDOW = 120
EVENT_STYLES = {AVALANCHE: ('#ac3d4a', 'dash'), SHORT_PEAK: ('#177a70', 'dot')}
PLAYHEAD_STYLE = ('#6c35a4', 'solid')
BOOKMARK_STYLE = ('#b45b15', 'dash')
OVERLAY_STYLES = {
    'background': ('Фон y', '#177a70', 'dash'),
    'activity': ('Порог активности', '#bd591e', 'dash'),
    'minute_average': ('Среднее за интервал', '#476f26', 'solid'),
    'score': ('Балл тревоги', '#6943a7', 'solid'),
    'alert': ('Порог тревоги', '#a52058', 'dot'),
}


def vertical_line(x, style, bottom=0, top=1):
    color, dash = style
    return dict(
        type='line', xref='x', yref='paper', x0=x, x1=x, y0=bottom, y1=top,
        line=dict(color=color, dash=dash, width=1.8),
    )


def log_scale(values):
    return np.sign(values) * np.log10(1 + np.abs(values))


def log_ticks(lower, upper):
    raw_range = np.sign([lower, upper]) * (np.power(10.0, np.abs([lower, upper])) - 1)
    decades = np.arange(max(1, int(np.ceil(max(abs(lower), abs(upper))))))
    positive = 10.0 ** decades
    levels = np.r_[-positive[::-1], 0, positive]
    levels = levels[(levels >= raw_range[0]) & (levels <= raw_range[1])]
    if len(levels) < 3:
        levels = np.linspace(*raw_range, 5)
    return log_scale(levels), [f'{level:,.3g}' for level in levels]


class ReplayChart:
    def __init__(self, zoom_changed):
        self._zoom_changed = zoom_changed
        self._window = DEFAULT_WINDOW
        self._x_center = 0
        self._playing = False
        self._y_zoom = None
        self._revision = 0
        traces = [
            go.Scatter(
                mode='lines', name='Полученные данные', line=dict(color='#245b8c', width=1.6),
            ),
            go.Scatter(
                mode='lines', name='Предпросмотр', line=dict(color='#89a4c8', width=1.4),
            ),
        ]
        for name, up, down in (
            ('Полученные данные', '#177a70', '#ac3d4a'),
            ('Предпросмотр', '#9cbab7', '#caa6ad'),
            ('Свечи среднего', '#476f26', '#a47521'),
        ):
            traces.append(go.Candlestick(
                name=name, visible=False, increasing_line_color=up, decreasing_line_color=down,
                hovertemplate='%{text}<extra>%{fullData.name}</extra>',
            ))
        legend_styles = {
            'Текущий момент': PLAYHEAD_STYLE, 'Метка': BOOKMARK_STYLE, **EVENT_STYLES,
        }
        for name, (color, dash) in legend_styles.items():
            traces.append(go.Scatter(
                x=[None], y=[None], mode='lines', name=name, hoverinfo='skip',
                line=dict(color=color, dash=dash, width=2),
            ))
        for key, (name, color, dash) in OVERLAY_STYLES.items():
            traces.append(go.Scatter(
                mode='lines', name=name, visible=False,
                yaxis='y2' if key in ('score', 'alert') else 'y',
                line=dict(color=color, dash=dash, width=1.8),
            ))
        self.figure = go.Figure(traces, layout=dict(
            template='plotly_white', autosize=True, height=470, dragmode='zoom',
            hovermode='closest', margin=dict(l=65, r=65, t=45, b=40),
            xaxis=dict(
                range=[-DEFAULT_WINDOW, DEFAULT_WINDOW], zeroline=False,
                rangeslider=dict(visible=False),
            ),
            yaxis=dict(title='y за 10 с', zeroline=False),
            yaxis2=dict(
                title=dict(text='Балл тревоги', font=dict(color='#6943a7')),
                overlaying='y', side='right', range=[0, 1], dtick=0.25,
                fixedrange=True, visible=False, showgrid=False, zeroline=False,
            ),
            legend=dict(
                orientation='h', x=0, y=1.04, yanchor='bottom',
                itemclick=False, itemdoubleclick=False,
            ),
            annotations=[dict(
                text='Предпросмотр записи', x=0.99, y=0.985, xref='paper', yref='paper',
                xanchor='right', yanchor='top', showarrow=False,
                font=dict(color='#40516a'),
            )],
        ))
        self._overlays = dict(zip(OVERLAY_STYLES, self.figure.data[-len(OVERLAY_STYLES):]))
        self._overlays['background'].update(mode='lines+markers', line_shape='hv', marker_size=3)
        self._overlays['background'].hovertemplate = (
            '%{customdata[0]}<br>y = %{customdata[1]:,.2f}<extra>Фон y</extra>'
        )
        self._overlays['activity'].update(mode='lines+markers', line_shape='hv', marker_size=3)
        self._overlays['activity'].hovertemplate = (
            '%{customdata[0]}<br>%{customdata[1]:,.2f} за 10 с<extra>Порог активности</extra>'
        )
        self._overlays['score'].update(mode='lines+markers', line_shape='hv', marker_size=4)
        self._overlays['minute_average'].update(mode='lines+markers', marker_size=4)
        self._overlays['minute_average'].hovertemplate = (
            '%{customdata[0]}<br>%{customdata[1]:,.2f} за 10 с<extra>%{fullData.name}</extra>'
        )
        self._overlays['score'].hovertemplate = (
            '%{customdata[0]}<br>Балл = %{customdata[1]:.3f}<extra>%{fullData.name}</extra>'
        )
        for trace in self.figure.data[:2]:
            trace.hovertemplate = (
                '%{customdata[0]}<br>y = %{customdata[1]:,.0f}<extra>%{fullData.name}</extra>'
            )
        self._frame_data = widgets.HTML(layout=widgets.Layout(display='none'))
        self._frame_data.add_class('replay-chart-data')
        self._zoom_input = widgets.Text(layout=widgets.Layout(display='none'))
        self._zoom_input.add_class('replay-chart-zoom')
        self._zoom_input.observe(self._layout_changed, names='value')
        script = Path(__file__).with_name('replay_plot.js').read_text(encoding='utf-8')
        page = (
            '<!doctype html><meta charset="utf-8"><style>body{margin:0}</style>'
            '<div id="chart"></div>'
            f'<script>{get_plotlyjs()}</script><script>{script}</script>'
        )
        iframe = widgets.HTML(value=(
            f'<iframe title="График потока ретвитов" srcdoc="{escape(page, quote=True)}" '
            f'style="display:block;width:100%;height:{self.figure.layout.height}px;border:0">'
            '</iframe>'
        ))
        self.view = widgets.VBox([self._frame_data, self._zoom_input, iframe])
        self.view.add_class('replay-chart')

    def _publish(self):
        self._revision += 1
        payload = escape(self.figure.to_json(validate=False), quote=True)
        self._frame_data.value = (
            f'<span data-revision="{self._revision}" data-figure="{payload}"></span>'
        )

    def _layout_changed(self, change):
        layout = loads(change['new'])
        if layout.get('resetY'):
            self.reset_vertical_zoom()
        elif 'yRange' in layout:
            self._y_zoom = tuple(layout['yRange'])

        window = self._window
        if layout.get('resetX'):
            self.reset_horizontal_pan()
            window = DEFAULT_WINDOW
        elif 'xRange' in layout:
            lower, upper = layout['xRange']
            if not self._playing:
                self._x_center = (lower + upper) / 2
            span = (upper - lower) / 2
            window = round(float(np.clip(span, MIN_WINDOW, MAX_WINDOW)), 2)
        self._zoom_changed(window)

    def reset_vertical_zoom(self):
        self._y_zoom = None

    def reset_horizontal_pan(self):
        self._x_center = 0

    def clear(self):
        for trace in self.figure.data[:2]:
            trace.update(x=[], y=[], customdata=[])
        for trace in self.figure.data[2:5]:
            trace.visible = False
        for trace in self._overlays.values():
            trace.visible = False
        self.figure.layout.yaxis2.visible = False
        self.figure.layout.shapes = ()
        self._publish()

    @staticmethod
    def _set_trace(trace, current, minutes, values, log_y, shift):
        if len(minutes) == 0:
            trace.update(x=[], y=[], customdata=[])
            return
        offsets = np.rint(minutes * 60).astype('timedelta64[s]')
        times = np.datetime_as_string(np.datetime64(current, 's') + offsets, unit='s')
        raw_values = [float(value) if np.isfinite(value) else None for value in values]
        trace.update(
            x=minutes + shift, y=log_scale(values) if log_y else values,
            customdata=list(zip(np.char.replace(times, 'T', ' '), raw_values)),
        )

    @staticmethod
    def _set_candles(trace, current, minutes, values, log_y, interval, shift):
        midnight = current.replace(hour=0, minute=0, second=0, microsecond=0)
        seconds = np.rint(minutes * 60).astype(int)
        buckets = ((current - midnight).seconds + seconds) // interval
        boundaries = np.flatnonzero(np.diff(buckets)) + 1
        points, ohlc, labels = [], [], []
        groups = zip(np.split(seconds, boundaries), np.split(values, boundaries))
        for offsets, observations in groups:
            present = np.isfinite(observations)
            if not present.any():
                continue
            samples = observations[present]
            opening, high, low, closing = samples[0], samples.max(), samples.min(), samples[-1]
            start = current + timedelta(seconds=int(offsets[present][0]))
            end = current + timedelta(seconds=int(offsets[present][-1]))
            points.append((offsets[0] + offsets[-1]) / 120 + shift)
            ohlc.append((opening, high, low, closing))
            labels.append(
                f'{start:%d.%m.%Y %H:%M:%S} – {end:%H:%M:%S}<br>'
                f'Первое: {opening:g} · Макс.: {high:g}<br>'
                f'Мин.: {low:g} · Последнее: {closing:g}'
            )
        prices = np.asarray(ohlc).reshape(-1, 4).T
        opening, high, low, closing = log_scale(prices) if log_y else prices
        trace.update(x=points, open=opening, high=high, low=low, close=closing, text=labels)

    def _vertical_axis(self, values, log_y, y_max):
        finite = values[np.isfinite(values)]
        low = min(0, finite.min() * 1.1) if finite.size else 0
        high = max(1, finite.max() * 1.1) if finite.size else 1
        limits = (low, high if y_max is None else y_max)
        if log_y:
            limits = log_scale(limits)
        displayed_y = limits if self._y_zoom is None else self._y_zoom
        axis = dict(range=list(displayed_y), autorange=False, tickmode='auto')
        if log_y:
            positions, labels = log_ticks(*displayed_y)
            axis.update(tickmode='array', tickvals=positions, ticktext=labels)
        return axis

    def _shapes(self, series, current, index, bookmark, left, right, layers, alarm_spans):
        shapes = [dict(
            type='rect', xref='x', yref='paper', x0=start, x1=end, y0=0, y1=1,
            fillcolor='rgba(195, 38, 52, 0.22)', line=dict(width=0), layer='below',
        ) for start, end in alarm_spans]
        if 'preview' in layers and right > 0:
            shapes.append(dict(
                type='rect', xref='x', yref='paper', x0=max(0, left), x1=right, y0=0, y1=1,
                fillcolor='#f1f5fb', line=dict(width=0), layer='below',
            ))
        if 'events' in layers:
            events = series.confirmed_events(current + left * MINUTE, current)
            for kind, starts in events.items():
                bottom = 0.79 if kind == SHORT_PEAK else 0
                for start in starts:
                    offset = (start - current) / MINUTE
                    if offset <= right:
                        shapes.append(vertical_line(offset, EVENT_STYLES[kind], bottom))
        if bookmark is not None and bookmark < index:
            offset = (bookmark - index) / BINS_PER_MINUTE
            if left <= offset <= right:
                shapes.append(vertical_line(offset, BOOKMARK_STYLE))
        shapes.append(vertical_line(0, PLAYHEAD_STYLE))
        return shapes

    def _horizontal_level(self, key, start, end, level, log_y, label):
        trace = self._overlays[key]
        if level is None:
            trace.update(visible=False, x=[], y=[])
            return
        y = float(log_scale(level)) if log_y else level
        trace.update(
            visible=True, x=[start, end], y=[y, y], name=label,
            hovertemplate='%{fullData.name}<extra></extra>',
        )

    def _update_overlays(
        self, series, index, window, shift, log_y, layers, metric, cutoff, interval, candles,
    ):
        current = series.time_at(index)
        background = self._overlays['background']
        background.visible = 'background' in layers
        background_values = []
        if background.visible:
            minutes, background_values = series.background_history(index, window)
            self._set_trace(background, current, minutes, background_values, log_y, shift)
        else:
            background.update(x=[], y=[], customdata=[])

        activity = self._overlays['activity']
        activity_values = []
        if 'activity' in layers:
            minutes, activity_values = series.activity_history(index, window)
        activity.visible = len(activity_values) > 0
        if activity.visible:
            self._set_trace(activity, current, minutes, activity_values, log_y, shift)
        else:
            activity.update(x=[], y=[], customdata=[])
        start = max(-window, (series.first - current) / MINUTE)
        average = self._overlays['minute_average']
        average_candle = self.figure.data[4]
        show_average = 'minute_average' in layers
        average.visible = show_average and not candles
        average_candle.visible = show_average and candles
        average_values = []
        if show_average:
            minutes, average_values = series.interval_averages(index, window, interval, running=candles)
            unit = f'{interval} с' if interval < 60 else f'{interval // 60} мин'
            if candles:
                average_candle.name = f'Свечи среднего за {unit}'
                self._set_candles(average_candle, current, minutes, average_values, log_y, interval, shift)
            else:
                average.name = f'Среднее за {unit}'
                self._set_trace(average, current, minutes, average_values, log_y, shift)
        if not average.visible:
            average.update(x=[], y=[], customdata=[])
        if not average_candle.visible:
            average_candle.update(x=[], open=[], high=[], low=[], close=[], text=[])

        score = self._overlays['score']
        score.visible = 'score' in layers
        self.figure.layout.yaxis2.visible = score.visible
        if score.visible:
            minutes, scores = series.score_history(index, window, metric)
            score.name = 'Комплексный балл' if metric == 'complex' else f'Балл · {METRICS[metric]}'
            self._set_trace(score, current, minutes, scores, False, shift)
        else:
            score.update(x=[], y=[], customdata=[])
        alert = cutoff if score.visible and cutoff is not None and np.isfinite(cutoff) else None
        self._horizontal_level('alert', start + shift, shift, alert, False, (
            f'Порог тревоги = {alert:.3f}' if alert is not None else ''
        ))
        return np.r_[background_values, average_values, activity_values]

    def update(
        self, series, index, bookmark, window, y_scale, y_max, layers, score_metric, score_cutoff,
        candle_interval=None, average_interval=60, alarm_cutoffs=None, required_indicators=1,
        playing=False,
    ):
        self._window = window
        self._playing = playing
        if playing:
            self.reset_horizontal_pan()
        self._x_center = float(np.clip(
            self._x_center, -index / BINS_PER_MINUTE, (series.last_index - index) / BINS_PER_MINUTE,
        ))
        left, right = self._x_center - window, self._x_center + window
        current = series.time_at(index)
        log_y = y_scale == 'symlog'
        ticks = np.linspace(left, right, num=5)

        # Keep all x coordinates relative to the playhead, even when it is offscreen.
        # Fetch only the displayed slice and pad it to include complete edge buckets.
        padding = max(candle_interval or 0, average_interval if 'minute_average' in layers else 0)
        padding /= 60
        past_index = max(0, min(index, index + ceil(min(0, right + padding) * BINS_PER_MINUTE)))
        future_index = min(series.last_index, index + floor(max(0, left - padding) * BINS_PER_MINUTE))
        past_shift = (past_index - index) / BINS_PER_MINUTE
        future_shift = (future_index - index) / BINS_PER_MINUTE
        past_window = max(0, past_shift - min(0, left - padding))
        future_window = max(0, right + padding - future_shift)
        if left > 0:
            layers = layers - {'observations', 'background', 'activity', 'minute_average', 'score', 'alarms'}

        visible_values = []
        sources = [
            ('observations', series.history, past_index, past_window, past_shift),
            ('preview', series.preview, future_index, future_window, future_shift),
        ]
        for i, (layer, source, anchor, span, shift) in enumerate(sources):
            visible = layer in layers and (layer != 'preview' or right >= 0)
            line, candle = self.figure.data[i], self.figure.data[i + 2]
            line.visible = visible and candle_interval is None
            candle.visible = visible and candle_interval is not None
            if visible:
                minutes, values = source(anchor, span)
                if layer == 'preview' and candle.visible and anchor == index:
                    minutes, values = minutes[1:], values[1:]
                visible_values.extend(values)
                if candle.visible:
                    self._set_candles(candle, series.time_at(anchor), minutes, values, log_y, candle_interval, shift)
                else:
                    self._set_trace(line, series.time_at(anchor), minutes, values, log_y, shift)
            if not line.visible:
                line.update(x=[], y=[], customdata=[])
            if not candle.visible:
                candle.update(x=[], open=[], high=[], low=[], close=[], text=[])
        self.figure.layout.annotations[0].visible = 'preview' in layers and right > 0
        for trace in self.figure.data[5:-len(self._overlays)]:
            if trace.name in EVENT_STYLES:
                trace.visible = 'events' in layers
        levels = self._update_overlays(
            series, past_index, past_window, past_shift, log_y, layers, score_metric, score_cutoff, average_interval,
            candles=candle_interval is not None,
        )
        axis_y = self._vertical_axis(np.r_[visible_values, levels], log_y, y_max)
        self.figure.layout.xaxis.update(
            range=[left, right], autorange=False, tickmode='array', tickvals=ticks,
            ticktext=[(current + timedelta(minutes=t)).strftime('%H:%M:%S') for t in ticks],
        )
        self.figure.layout.yaxis.update(axis_y)
        self.figure.layout.dragmode = 'zoom' if playing else 'pan'
        alarm_spans = [
            (start + past_shift, end + past_shift)
            for start, end in series.alarm_spans(past_index, past_window, alarm_cutoffs, required_indicators)
        ] if 'alarms' in layers and alarm_cutoffs is not None else ()
        self.figure.layout.shapes = self._shapes(
            series, current, index, bookmark, left, right, layers, alarm_spans,
        )
        self._publish()
