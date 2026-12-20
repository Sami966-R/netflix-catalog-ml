"""Independently recompute reported scores from saved row-level evidence."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent
E = ROOT / 'evidence'
checks = []


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    checks.append(message)
    print('PASS:', message)


def main():
    audit = json.loads((E/'00_data_audit/audit.json').read_text())
    check(hashlib.sha256((ROOT/'data/netflix.csv').read_bytes()).hexdigest() == audit['source_sha256'], 'Source SHA-256 matches audit')
    df = pd.read_csv(E/'00_data_audit/cleaned_catalog.csv')
    check(len(df) == audit['source_rows'] - audit['duplicates_removed'], 'Row counts reconcile')
    check(df.show_id.is_unique, 'Cleaned IDs are unique')
    for task in ['02_type_prediction', '03_rating_prediction']:
        p = E / task
        split = pd.read_csv(p/'split_ids.csv')
        train, test = set(split.loc[split.split.eq('train'), 'show_id']), set(split.loc[split.split.eq('test'), 'show_id'])
        check(not train & test and train | test == set(df.show_id), task + ': complete disjoint split')
        results = pd.read_csv(p/'model_comparison.csv')
        metrics = json.loads((p/'metrics.json').read_text())
        trained = results.loc[results.model.ne('majority_baseline')]
        winner = trained.loc[trained.cv_macro_f1.idxmax(), 'model']
        check(winner == metrics['selected_model'], task + ': winner follows CV, not test scores')
        for row in trained.itertuples():
            predictions = pd.read_csv(p/f'{row.model}_predictions.csv')
            check(set(predictions.show_id) == test and predictions.show_id.is_unique, task + '/' + row.model + ': predictions match exact test IDs')
            check(np.isclose(accuracy_score(predictions.actual, predictions.predicted), row.test_accuracy), task + '/' + row.model + ': accuracy recomputes')
            check(np.isclose(f1_score(predictions.actual, predictions.predicted, average='macro'), row.test_macro_f1), task + '/' + row.model + ': macro-F1 recomputes')
    cv = pd.read_csv(E/'05_forecasting/rolling_validation_predictions.csv')
    test = pd.read_csv(E/'05_forecasting/heldout_predictions.csv')
    comp = pd.read_csv(E/'05_forecasting/model_comparison.csv')
    check((cv.year > cv.origin).all() and cv.year.max() < test.year.min(), 'Forecast validation is forward-only and precedes held-out years')
    check(set(cv.year - cv.origin) == {1,2,3}, 'Validation uses the same three-year horizon as final testing')
    for row in comp.itertuples():
        subset = test.loc[test.method.eq(row.method)]
        check(np.isclose(mean_absolute_error(subset.actual, subset.prediction), row.test_mae), 'Forecast MAE recomputes: ' + row.method)
    clusters = pd.read_csv(E/'04_segmentation/cluster_assignments.csv')
    check(set(clusters.show_id) == set(df.show_id) and clusters.show_id.is_unique, 'Every cleaned title has exactly one cluster assignment')
    rec = pd.read_csv(E/'01_recommendations/recommendations_s1.csv')
    check(len(rec) == 5 and rec.show_id.is_unique and 's1' not in set(rec.show_id), 'Recommendation demo has five distinct non-self results')
    nb = json.loads((ROOT/'Netflix_ML_All_Tasks.ipynb').read_text())
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    check(len(code) == 9 and all(c['execution_count'] and c['outputs'] for c in code), 'All nine notebook stages have recorded execution outputs')
    check(not any(o['output_type'] == 'error' for c in code for o in c['outputs']), 'Notebook has no error outputs')
    (E/'verification.json').write_text(json.dumps({'passed': len(checks), 'checks': checks}, indent=2))
    print(f'{len(checks)} evidence checks passed.')


if __name__ == '__main__': main()
