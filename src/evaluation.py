"""Pipeline result summaries as pandas tables."""
import pandas as pd


def summarize(results):
    """
    Summary of pipeline results, one row per result.

    results is a dict {name: run_pipeline output}. Columns: image size, number of detections,
    number of tanks with a computed fill level, of which with fill level equal to 1 (no inner
    shadow), and the number of skipped tanks.
    """
    rows = []
    for name, r in results.items():
        h, w = r['image'].shape[:2]
        fills = [t['fill'] for t in r['tanks'] if t['fill'] is not None]
        rows.append({'variant': name, 'size': f'{w}x{h}', 'detections': len(r['tanks']),
                     'fill_computed': len(fills), 'fill_1': sum(v == 1 for v in fills),
                     'skipped': len(r['tanks']) - len(fills)})
    return pd.DataFrame(rows)


def tank_table(results):
    """
    Tank table: fill level, shadow areas [px] and skip reason for each method.

    results is a dict {method: run_pipeline output} for the same image, i.e. with the same
    detections; rows correspond to tank numbers.
    """
    rows = []
    for i in range(len(next(iter(results.values()))['tanks'])):
        row = {'tank': i}
        for m, r in results.items():
            t = r['tanks'][i]
            row[f'{m}_fill'] = t['fill']
            row[f'{m}_S_inner'] = int(t['inner'].sum()) if 'inner' in t else None
            row[f'{m}_S_outer'] = int(t['outer'].sum()) if 'outer' in t else None
            row[f'{m}_reason'] = t['reason']
        rows.append(row)
    return pd.DataFrame(rows).set_index('tank')
