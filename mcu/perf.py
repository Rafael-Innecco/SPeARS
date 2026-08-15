from pathlib import Path

import numpy as np
import yaml


TIMEFILE = Path('times.yaml')
TOTAL = 'total'


def load_intervals(timefile):
    entries = yaml.safe_load(timefile.read_text()) or {}
    intervals = {}

    for times in entries.values():
        if not isinstance(times, dict):
            continue

        for key, value in times.items():
            intervals.setdefault(key, []).append(float(value))

        intervals.setdefault(TOTAL, []).append(
            sum(float(v) for v in times.values()))

    return entries, intervals


def print_table(n_images, intervals):
    print(f"{'Interval':>10}{'N':>7}{'Median(s)':>13}{'P95(s)':>11}")

    for key, values in intervals.items():
        v = np.array(values)
        print(f"{key:>10}{len(v):>7}{np.median(v):>13.2f}"
              f"{np.percentile(v, 95):>11.2f}")

    print(f"\nimages: {n_images}")


if __name__ == '__main__':
    entries, intervals = load_intervals(TIMEFILE)
    print_table(len(entries), intervals)
