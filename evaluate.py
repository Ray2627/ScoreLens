"""Evaluate a local checkpoint on the prepared test split."""

import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from scorelens import DEFAULT_CHECKPOINT, Scorer
from scorelens.data import DEFAULT_MANIFEST, load_samples
from scorelens.model import DOMAINS, SIX_DOMAINS


def ranks(values):
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[indices]


def correlations(scores, targets):
    x, y = np.asarray(scores, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError('Need at least two matching predictions and labels')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError('Correlations require finite, nonconstant scores and labels')
    return {'PLCC': float(np.corrcoef(x, y)[0, 1]),
            'SRCC': float(np.corrcoef(ranks(x), ranks(y))[0, 1])}


def average(results):
    return {key: float(np.mean([r[key] for r in results])) for key in ('PLCC', 'SRCC')}


def summarize(rows, scores):
    datasets = {}
    for name in dict.fromkeys(r.domain for r in rows):
        ids = [i for i, row in enumerate(rows) if row.domain == name]
        metrics = correlations(scores[ids], [rows[i].mos for i in ids])
        datasets[name] = dict(n=len(ids), **metrics)
    report = dict(datasets=datasets, mean=average(datasets.values()))
    if datasets.keys() == set(DOMAINS):
        report['original_six_mean'] = average([datasets[name] for name in SIX_DOMAINS])
    return report


def evaluate(scorer, rows, size, workers):
    preprocess = scorer.preprocess
    size = size or (64 if preprocess.edge else 4)
    if not {r.domain for r in rows} <= set(scorer.domains):
        raise ValueError(f'Use --datasets to select from {scorer.domains}')
    loader = DataLoader(list(enumerate(rows)), batch_sampler=preprocess.test_batches(rows, size),
                        collate_fn=preprocess.test_batch, num_workers=workers,
                        pin_memory=scorer.device.type == 'cuda')
    scores = np.full(len(rows), np.nan)
    for ids, batch in tqdm(loader, desc='Scoring', mininterval=2):
        scores[list(ids)] = scorer.predict_batch(batch).cpu().numpy()
    return scores


def print_table(report):
    print(f"{'Dataset':<10} {'Images':>7} {'PLCC':>9} {'SRCC':>9}")
    rows = dict(report['datasets'])
    if 'original_six_mean' in report:
        rows['Mean (6)'] = report['original_six_mean']
    rows['Mean'] = report['mean']
    for name, vals in rows.items():
        print(f"{name:<10} {vals.get('n', ''):>7} {vals['PLCC']:9.4f} {vals['SRCC']:9.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT,
                        help='Local checkpoint directory (default: %(default)s)')
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--datasets', nargs='+', choices=DOMAINS)
    parser.add_argument('--device', help='Defaults to CUDA if available, otherwise CPU')
    parser.add_argument('--batch-size', type=int, help='Defaults to 4 for ScoreLens and 64 for Edge')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, help='Save the metrics as JSON')
    parser.add_argument('--save-predictions', action='store_true', help='Include per-image scores in the JSON')
    args = parser.parse_args()
    if args.workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Expected nonnegative workers and positive batch size')
    if args.save_predictions and not args.output:
        parser.error('--save-predictions requires --output')
    rows = load_samples(args.manifest, 'test', args.datasets)
    scorer = Scorer(args.checkpoint, args.device)
    print(f'{args.checkpoint} on {scorer.device}', flush=True)
    scores = evaluate(scorer, rows, args.batch_size, args.workers)
    report = dict(model_type=scorer.model.spec['model_type'], checkpoint=str(args.checkpoint),
                  manifest=str(args.manifest), split='test', **summarize(rows, scores))
    print_table(report)
    if args.save_predictions:
        report['predictions'] = [dict(dataset=r.domain, image_id=r.image_id, mos=r.mos, score=float(s))
                                 for r, s in zip(rows, scores)]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')


if __name__ == '__main__':
    main()
