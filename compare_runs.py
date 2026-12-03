"""Compare two completed runs of the same processed dataset (descriptive only)."""
import argparse
import json
from pathlib import Path
import pandas as pd


def compare(baseline, improved):
    summaries = [json.loads((p / 'comparison/summary.json').read_text()) for p in (baseline, improved)]
    if summaries[0]['dataset_id'] != summaries[1]['dataset_id']:
        raise ValueError('Runs use different datasets; comparison would not be fair.')
    cols = ['average_precision', 'accuracy', 'precision', 'recall', 'f1', 'false_positive_rate']
    old, new = [pd.read_csv(p / 'comparison/metrics.csv').set_index(['model', 'split']) for p in (baseline, improved)]
    if not old.index.is_unique or not new.index.is_unique or set(old.index) != set(new.index):
        raise ValueError('Runs must contain the same unique model/split pairs.')
    new = new.reindex(old.index)
    comparison = pd.DataFrame(index=old.index)
    for col in cols:
        comparison[f'old_{col}'] = old[col]
        comparison[f'new_{col}'] = new[col]
        comparison[f'delta_{col}'] = new[col] - old[col]
    output = improved / 'comparison' / 'before_after.csv'
    comparison.to_csv(output)
    print(comparison[['old_average_precision', 'new_average_precision', 'delta_average_precision',
                      'old_accuracy', 'new_accuracy', 'delta_accuracy', 'delta_recall',
                      'delta_false_positive_rate']].round(4).to_string())
    print(f'\nSaved {output}. Friday was previously inspected; differences are exploratory, not independent evidence.')
    return comparison


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, default=Path('results'))
    parser.add_argument('--improved-dir', type=Path, default=Path('results_improved'))
    args = parser.parse_args()
    compare(args.baseline_dir, args.improved_dir)
