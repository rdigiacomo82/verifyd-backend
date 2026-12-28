"""Offline only. Read local CSV on stdin and emit aggregates only.
Columns: kind,asset,truth,baseline,candidate,baseline_ms,candidate_ms
Use opaque, stable asset IDs and independently labeled, approved holdouts.
One pair per asset. Do not feed this report back into certificate scoring.
"""
import csv
import json
import math
import statistics
import sys


def summarize(rows):
    groups = {}
    seen = set()
    for row in rows:
        kind, asset, truth = row['kind'], row['asset'].strip(), row['truth']
        if kind not in {'video','photo','audio','webcapture','link','document'}:
            raise ValueError("Unknown media type")
        if not asset or (kind, asset) in seen or truth not in {'REAL', 'AI'}:
            raise ValueError("Missing or duplicate asset, or unknown ground truth")
        seen.add((kind, asset))
        for engine in ('baseline', 'candidate'):
            label = row[engine]
            ms = float(row[engine + '_ms'])
            if not math.isfinite(ms) or ms <= 0 or label not in {'AI','REAL','UNDETERMINED'}:
                raise ValueError("Invalid latency or prediction")
            groups.setdefault((kind,engine), []).append((truth, label, ms))
    if not groups:
        raise ValueError("Empty evaluation")
    result = {}
    for (kind, engine), samples in sorted(groups.items()):
        real = sum(t == 'REAL' for t, _, _ in samples)
        ai = len(samples) - real
        if not real or not ai:
            raise ValueError("Require both classes per media type")
        durations = sorted(ms for _, _, ms in samples)
        result.setdefault(kind, {})[engine] = dict(
            real=real, ai=ai,
            real_flagged_ai=sum(t=='REAL' and p=='AI' for t,p,_ in samples),
            ai_called_real=sum(t=='AI' and p=='REAL' for t,p,_ in samples),
            real_undetermined=sum(t=='REAL' and p=='UNDETERMINED' for t,p,_ in samples),
            ai_undetermined=sum(t=='AI' and p=='UNDETERMINED' for t,p,_ in samples),
            correct_fraction=sum(t==p for t,p,_ in samples)/len(samples),
            median_ms=statistics.median(durations),
            p95_ms=durations[math.ceil(.95*len(samples))-1])
    return result


if __name__ == '__main__':
    try:
        print(json.dumps(summarize(csv.DictReader(sys.stdin)), indent=2))
    except (ValueError, KeyError, AttributeError, TypeError, csv.Error):
        raise SystemExit("Invalid paired CSV. Check header, unique IDs, labels, class coverage and timings.")
