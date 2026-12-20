"""Verify model outputs and build a self-contained report from aggregate data."""
from pathlib import Path
import sqlite3
import pandas as pd
from sklearn.metrics import f1_score, recall_score

root = Path(__file__).resolve().parent
docs = root / 'docs'
df = pd.read_csv(root / 'evidence/00_data_audit/cleaned_catalog.csv', index_col='show_id')
assert df.index.is_unique and len(df) == 8787
with sqlite3.connect(':memory:') as db:
    df.to_sql('catalog', db)
    years = pd.read_sql_query((root / 'audit.sql').read_text(), db)
assert years.titles.sum() == len(df) and years.year_added.notna().all()
assert (years.movies + years.shows == years.titles).all()
years.to_csv(docs / 'additions.csv', index=False)
scores = pd.read_csv(docs / 'robustness.csv')
assert len(scores) == 6
for split, group in scores.groupby('split'):
    test = pd.read_csv(root / 'evidence' / (split.split()[0] + '_audit.csv'), index_col='show_id')
    assert test.index.is_unique and test.actual.equals(df.loc[test.index, 'type'])
    if split == '2021 additions':
        assert set(test.index) == set(df.index[df.date_added.str.startswith('2021')])
    for row in group.itertuples():
        assert len(test) == row.test and row.train + row.test == len(df)
        pred = test[row.features]
        assert abs((pred == test.actual).mean() - row.accuracy) < 1e-9
        assert abs(f1_score(test.actual, pred, average='macro') - row.macro_f1) < 1e-9
        assert abs(recall_score(test.actual, pred, pos_label='TV Show') - row.tv_recall) < 1e-9

html = (root / 'template.html').read_text(encoding='utf8')
html = html.replace('SCORES_JSON', scores.to_json(orient='records', double_precision=15))
html = html.replace('YEAR_TABLE', years.to_html(index=False, border=0))
(docs / 'index.html').write_text(html, encoding='utf8')
print('Verified six sets of predictions and annual SQL totals.')
