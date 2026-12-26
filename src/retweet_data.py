import csv
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
STEP = timedelta(seconds=10)
MINUTE = timedelta(minutes=1)
BINS_PER_MINUTE = MINUTE // STEP


def retweet_sources():
    return sorted((ROOT / 'Twitter').glob('* Retweet/Rtw*.csv'))


def dataset_name(source):
    return f'{source.parent.name.split()[0]}_{source.stem}'


def output_path(source, filename):
    return ROOT / 'outputs' / dataset_name(source) / filename


def read_observations(source):
    with source.open(newline='', encoding='utf-8') as stream:
        rows = [(datetime.fromisoformat(row['x']), int(row['y'])) for row in csv.DictReader(stream)]
    if not rows:
        raise ValueError(f'Пустой ряд: {source}')
    timestamps = [timestamp for timestamp, _ in rows]
    if any(timestamp.microsecond or timestamp.second % STEP.seconds for timestamp in timestamps):
        raise ValueError(f'Метка вне 10-секундной сетки: {source}')
    if any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(
            f'Метки должны быть уникальными и идти по возрастанию: {source}',
        )
    return dict(rows)


def missing_count(observations):
    first, last = next(iter(observations)), next(reversed(observations))
    return (last - first) // STEP + 1 - len(observations)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode='w', newline='', encoding='utf-8', dir=path.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
