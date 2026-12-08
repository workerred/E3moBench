# Offline evaluation script for free-anchor MLE experiments.
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.nightly_mle_service import NightlyMLEOptimizer


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate free-anchor MLE from SQL dump")
    parser.add_argument("--dump-root", default=str(Path("sql") / "example" / "public"), help="Root directory containing table export folders")
    parser.add_argument("--output-dir", default=str(Path("exports") / "free_anchor_eval"), help="Output directory")
    parser.add_argument("--max-epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--prior-l2-weight", type=float, default=0.15)
    parser.add_argument("--prior-decay", type=float, default=0.20)
    return parser.parse_args()


def parse_insert_values(raw):
    reader = csv.reader([raw], delimiter=',', quotechar="'", skipinitialspace=True)
    values = next(reader)
    converted = []
    for value in values:
        stripped = value.strip()
        lower = stripped.lower()
        if lower == 'null':
            converted.append(None)
        elif lower == 'true':
            converted.append(True)
        elif lower == 'false':
            converted.append(False)
        else:
            converted.append(stripped)
    return converted


def _parse_table_rows(table_dir):
    data_dir = Path(table_dir) / 'data'
    rows = []
    if not data_dir.exists():
        return rows

    pattern = re.compile(r'INSERT INTO .*?\((.*?)\) VALUES\s*\((.*?)\);', re.DOTALL)
    for sql_file in sorted(data_dir.glob('*.sql')):
        text = sql_file.read_text(encoding='utf-8')
        for match in pattern.finditer(text):
            columns = [col.strip().strip('"') for col in match.group(1).split(',')]
            values = parse_insert_values(match.group(2))
            row = dict(zip(columns, values))
            rows.append(row)
    return rows


def convert_comparison_result(result):
    if result == 'video1_greater':
        return 0
    if result == 'draw':
        return 1
    if result == 'video2_greater':
        return 2
    raise ValueError(f'Unknown comparison result: {result}')


def _to_float(value, default=0.0):
    if value is None:
        return default
    return float(value)


def pearson_corr(x, y):
    if len(x) != len(y) or len(x) < 2:
        return None
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
    den_y = math.sqrt(sum((b - my) ** 2 for b in y))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def _rank(values):
    sorted_idx = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(sorted_idx):
        j = i
        while j + 1 < len(sorted_idx) and values[sorted_idx[j + 1]] == values[sorted_idx[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[sorted_idx[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(x, y):
    if len(x) != len(y) or len(x) < 2:
        return None
    return pearson_corr(_rank(x), _rank(y))


def build_dimension_payloads(batch_rows, comparison_rows):
    payloads = {}
    for row in batch_rows:
        key = (row['pool_type'], row['dimension'])
        payloads.setdefault(key, {'items': [], 'comparisons': []})
        payloads[key]['items'].append(row)
    for row in comparison_rows:
        key = (row['pool_type'], row['dimension'])
        if key in payloads:
            payloads[key]['comparisons'].append(row)
    return payloads


def evaluate_category(pool_type, dimension, items, comparisons, max_epochs, patience, prior_l2_weight, prior_decay):
    sorted_items = sorted(items, key=lambda r: int(str(r['video_filename']).replace('.mp4', '')))
    sample_ids = [row['video_filename'] for row in sorted_items]
    prior_mus = [_to_float(row.get('prior_mu'), 5.0) for row in sorted_items]

    formatted = []
    for row in comparisons:
        if row['video1'] not in sample_ids or row['video2'] not in sample_ids:
            continue
        formatted.append(
            {
                'sample_a': row['video1'],
                'sample_b': row['video2'],
                'annotator': str(row['annotator_id']),
                'result': convert_comparison_result(row['result']),
                'weight': _to_float(row.get('weight'), 1.0),
            }
        )

    optimizer = NightlyMLEOptimizer(
        max_epochs=max_epochs,
        patience=patience,
        lam_anchor=prior_l2_weight,
        gamma_decay=prior_decay,
    )
    result = optimizer.optimize(
        comparisons=formatted,
        sample_ids=sample_ids,
        prior_mus=prior_mus,
        golden_mask=[False] * len(sample_ids),
        weights=[row.get('weight', 1.0) for row in formatted] if formatted else None,
    )
    optimized = {sid: float(score) for sid, score in zip(sample_ids, result['scores'])}

    anchor_details = []
    gold_scores = []
    opt_scores = []
    for row in sorted_items:
        if not row.get('is_golden'):
            continue
        golden_score = _to_float(row.get('golden_score'))
        optimized_mu = optimized[row['video_filename']]
        anchor_details.append(
            {
                'video_filename': row['video_filename'],
                'golden_score': golden_score,
                'optimized_mu': optimized_mu,
                'delta_mu': round(optimized_mu - golden_score, 6),
                'comparison_count': int(row.get('comparison_count') or 0),
            }
        )
        gold_scores.append(golden_score)
        opt_scores.append(optimized_mu)

    srcc = spearman_corr(gold_scores, opt_scores)
    plcc = pearson_corr(gold_scores, opt_scores)
    mean_abs_anchor_delta = sum(abs(x['delta_mu']) for x in anchor_details) / len(anchor_details) if anchor_details else 0.0
    max_abs_anchor_delta = max((abs(x['delta_mu']) for x in anchor_details), default=0.0)

    return {
        'pool_type': pool_type,
        'dimension': dimension,
        'sample_count': len(sorted_items),
        'comparison_count': len(formatted),
        'anchor_count': len(anchor_details),
        'srcc': round(srcc, 6) if srcc is not None else None,
        'plcc': round(plcc, 6) if plcc is not None else None,
        'mean_abs_anchor_delta': round(mean_abs_anchor_delta, 6),
        'max_abs_anchor_delta': round(max_abs_anchor_delta, 6),
        'anchor_details': anchor_details,
    }


def main():
    args = parse_args()
    dump_root = Path(args.dump_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_rows = _parse_table_rows(dump_root / 'batch_items')
    comparison_rows = _parse_table_rows(dump_root / 'comparison_results')
    payloads = build_dimension_payloads(batch_rows, comparison_rows)

    summary = {
        'evaluated_at': datetime.now(timezone.utc).isoformat(),
        'settings': {
            'max_epochs': args.max_epochs,
            'patience': args.patience,
            'prior_l2_weight': args.prior_l2_weight,
            'prior_decay': args.prior_decay,
            'golden_fixed': False,
        },
        'categories': {},
    }

    for pool_type in ['evoked', 'expressed']:
        for dimension in ['valence', 'arousal', 'dominance']:
            key = (pool_type, dimension)
            payload = payloads.get(key, {'items': [], 'comparisons': []})
            category_result = evaluate_category(
                pool_type,
                dimension,
                payload['items'],
                payload['comparisons'],
                args.max_epochs,
                args.patience,
                args.prior_l2_weight,
                args.prior_decay,
            )
            name = f'{pool_type}_{dimension}'
            summary['categories'][name] = {k: v for k, v in category_result.items() if k != 'anchor_details'}
            detail_path = out_dir / f'{name}_anchor_details.json'
            detail_path.write_text(json.dumps(category_result, ensure_ascii=False, indent=2), encoding='utf-8')

    summary_path = out_dir / 'free_anchor_eval_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'saved summary: {summary_path}')


if __name__ == '__main__':
    main()
