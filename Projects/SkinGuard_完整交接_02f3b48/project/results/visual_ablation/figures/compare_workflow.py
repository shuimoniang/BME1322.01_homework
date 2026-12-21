"""Rebuild the aggregate comparison from local, already scored DDI records.

Run with arguments scale_private.json and BME1323 oof_probabilities.csv.
No image access, fitting or requests. Only aggregate metrics are exported.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


def compare(archive, predictions):
    records = json.loads(archive.read_bytes())['rows']
    rf = pd.read_csv(predictions).query("model == 'M3a'").set_index('DDI_ID', verify_integrity=True)
    ids = {r['id'] for r in records}
    if len(records) != 651 or len(ids) != 651 or ids != set(rf.index):
        raise ValueError('The two sources must cover the same 651 unique DDI images')
    rows = []
    for r in records:
        i = r['id']
        end = r['arms']['chosen_5']
        for step in r['later']['complete']:
            if not end['gray']:
                break
            end = step
        models = {
            'M3a': {'p': rf.at[i, 'prob'], 'positive': rf.at[i, 'pred_tau80']},
            'ResNet50': r['arms']['resnet_0'],
            'ViT-B/16': r['arms']['vit_0'],
            'SkinGuard': end,
        }
        for model, state in models.items():
            rows.append((i, model, rf.at[i, 'malignant'], rf.at[i, 'skin_tone'],
                         state['p'], int(state['positive']), not end['gray']))
    frame = pd.DataFrame(rows, columns=['id', 'model', 'y', 'skin', 'score', 'pred', 'auto'])
    summary = []
    for model, all_cases in frame.groupby('model', sort=False):
        for cohort, t in [('all', all_cases), ('auto', all_cases[all_cases.auto])]:
            if cohort == 'all' and model == 'SkinGuard':
                continue  # No automatic diagnosis for the 42 handoffs.
            fn = int(((t.pred == 0) & (t.y == 1)).sum())
            fp = int(((t.pred == 1) & (t.y == 0)).sum())
            row = dict(model=model, cohort=cohort, n=len(t), correct=len(t)-fn-fp, fn=fn, fp=fp,
                       auc=roc_auc_score(t.y, t.score))
            for group in (12, 34, 56):
                row[f'sens{group}'] = t.pred[(t.y == 1) & (t.skin == group)].mean()
            summary.append(row)
    matched = frame[frame.auto].pivot(index='id', columns='model', values='pred')
    ok = matched.eq(rf.loc[matched.index, 'malignant'], axis=0)
    print('SkinGuard vs ViT: corrected, harmed',
          (ok.SkinGuard & ~ok['ViT-B/16']).sum(), (~ok.SkinGuard & ok['ViT-B/16']).sum())
    return pd.DataFrame(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('predictions', type=Path)
    args = parser.parse_args()
    result = compare(args.archive, args.predictions)
    result.to_csv(Path(__file__).resolve().parents[2]/'workflow_comparison.csv',
                  index=False, lineterminator='\n')
