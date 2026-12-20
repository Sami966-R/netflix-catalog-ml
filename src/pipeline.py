"""Six transparent experiments on the supplied Netflix catalog snapshot."""
from pathlib import Path
import hashlib
import json
import platform
import re
import time
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, ConfusionMatrixDisplay,
                             f1_score, mean_absolute_error, mean_squared_error, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence'
SEED = 42
plt.rcParams.update({'figure.dpi': 140, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 10})


def folder(name):
    p = OUT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')


def figure(path):
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()


def canonical_genres(text):
    """Remove direct format labels; map a few equivalent catalog categories."""
    tags = []
    for tag in text.lower().split(','):
        tag = re.sub(r'\b(tv|shows?|movies?)\b', '', tag)
        tag = re.sub(r'\s+', ' ', tag).strip()
        # Apply mappings after removing the format words.
        tag = {'children & family': 'kids', 'stand-up comedy & talk': 'stand-up comedy',
               'docuseries': 'documentaries'}.get(tag, tag)
        if tag:
            tags.append(tag.replace(' ', '_'))
    return ' '.join(sorted(set(tags)))


def load_data():
    (ROOT / "models").mkdir(exist_ok=True)
    p = folder('00_data_audit')
    raw = pd.read_csv(ROOT / 'data/netflix.csv')
    required = ['show_id', 'type', 'title', 'director', 'country', 'date_added',
                'release_year', 'rating', 'duration', 'listed_in']
    assert list(raw.columns) == required, 'Unexpected source schema'
    assert raw.show_id.is_unique, 'Source IDs must be unique'
    subset = [c for c in required if c != 'show_id']
    duplicates = raw.duplicated(subset=subset, keep='first')
    raw.loc[duplicates].to_csv(p / 'removed_duplicate_records.csv', index=False)
    df = raw.loc[~duplicates].copy().reset_index(drop=True)
    for col in df.select_dtypes('object'):
        df[col] = df[col].str.strip()
    sentinels = {c: int(df[c].isin(['Not Given', 'Unknown', '']).sum())
                 for c in ['country', 'director']}
    df[['country', 'director']] = df[['country', 'director']].replace({'Not Given': 'Unknown', '': 'Unknown'})
    df['date_added'] = pd.to_datetime(df.date_added, format='%m/%d/%Y', errors='coerce')
    df['duration_value'] = pd.to_numeric(df.duration.str.extract(r'^(\d+)')[0], errors='coerce')
    df['duration_unit'] = np.where(df.duration.str.contains('min'), 'minutes', 'seasons')
    df['canonical_genres'] = df.listed_in.map(canonical_genres)
    df['genre_count'] = df.listed_in.str.count(',') + 1
    df['movie_minutes'] = df.duration_value.where(df.type.eq('Movie'), 0)
    df['tv_seasons'] = df.duration_value.where(df.type.eq('TV Show'), 0)
    df['addition_lag'] = df.date_added.dt.year - df.release_year
    suspicious = df.title.str.match(r'^\d{1,2}-[A-Za-z]{3}$')
    df.loc[suspicious, required].to_csv(p / 'date_like_titles_for_review.csv', index=False)
    assert df.date_added.notna().all() and df.duration_value.notna().all()
    assert set(df.type) == {'Movie', 'TV Show'}
    df.to_csv(p / 'cleaned_catalog.csv', index=False)
    df.rating.value_counts().rename_axis('rating').reset_index(name='count').to_csv(p / 'rating_counts.csv', index=False)
    audit = {'source_rows': len(raw), 'clean_rows': len(df), 'duplicates_removed': int(duplicates.sum()),
             'source_null_cells': int(raw.isna().sum().sum()), 'semantic_missing': sentinels,
             'date_like_titles_flagged': int(suspicious.sum()),
             'negative_addition_lags': int((df.addition_lag < 0).sum()),
             'date_added_min': str(df.date_added.min().date()), 'date_added_max': str(df.date_added.max().date()),
             'source_sha256': hashlib.sha256((ROOT / 'data/netflix.csv').read_bytes()).hexdigest()}
    save_json(p / 'audit.json', audit)
    print(json.dumps({k:v for k,v in audit.items() if k != 'source_sha256'}, indent=2))
    print('Unverifiable title/country values are retained, not silently corrected.')
    return df


def recommendation_text(df, include_genres=True):
    fields = ['country', 'director', 'rating', 'type']
    if include_genres:
        fields = ['listed_in'] + fields
    texts = []
    for _, row in df.iterrows():
        tokens = []
        for col in fields:
            for value in row[col].split(','):
                value = value.strip()
                if value != 'Unknown':
                    token = col + '_' + re.sub(r'\W+', '_', value.lower())
                    tokens.extend([token] * (3 if col == 'listed_in' else 1))
        tokens.append('decade_' + str(int(row.release_year // 10 * 10)))
        texts.append(' '.join(tokens))
    return texts


def recommend(df, vectorizer, matrix, show_id, k=5):
    matches = np.flatnonzero(df.show_id.to_numpy() == show_id)
    if len(matches) != 1:
        raise ValueError('Use a unique show_id from the catalog.')
    i = int(matches[0])
    scores = (matrix[i] @ matrix.T).toarray().ravel()
    scores[i] = -1
    best = np.argsort(-scores, kind='stable')[:k]
    out = df.iloc[best][['show_id', 'title', 'type', 'listed_in', 'country']].copy()
    out['similarity'] = scores[best]
    assert show_id not in set(out.show_id)
    return out


def task1(df):
    p = folder('01_recommendations')
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b')
    matrix = vectorizer.fit_transform(recommendation_text(df))
    sample = recommend(df, vectorizer, matrix, 's1')
    sample.to_csv(p / 'recommendations_s1.csv', index=False)
    rng = np.random.default_rng(SEED)
    queries = rng.choice(len(df), 200, replace=False)
    genres = [set(x.split(', ')) for x in df.listed_in]
    ablation = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b').fit_transform(recommendation_text(df, False))
    evaluations = []
    for i in queries:
        row = {'query_id': df.iloc[i].show_id}
        for label, x in [('full_metadata', matrix), ('without_genres', ablation)]:
            score = (x[i] @ x.T).toarray().ravel()
            score[i] = -1
            ids = np.argsort(-score, kind='stable')[:5]
            row[label] = np.mean([bool(genres[i] & genres[j]) for j in ids])
        ids = rng.choice(np.delete(np.arange(len(df)), i), 5, replace=False)
        row['random'] = np.mean([bool(genres[i] & genres[j]) for j in ids])
        evaluations.append(row)
    ev = pd.DataFrame(evaluations)
    ev.to_csv(p / 'genre_overlap_per_query.csv', index=False)
    metrics = ev.drop(columns='query_id').mean().to_dict()
    save_json(p / 'metrics.json', metrics)
    pd.Series(metrics).plot.bar(color=['#146c94', '#56b4a9', '#adb5bd'], rot=15)
    plt.ylim(0, 1); plt.ylabel('Mean genre-overlap precision@5 (proxy)')
    plt.title('Recommendation consistency: 200 sampled queries')
    figure(p / 'evaluation.png')
    joblib.dump({'vectorizer': vectorizer, 'matrix': matrix, 'catalog': df}, ROOT / 'models/recommender.joblib', compress=3)
    print('Query: Dick Johnson Is Dead (s1)'); print(sample.to_string(index=False))
    print('Genre-overlap proxy:', metrics)
    print('This is metadata consistency, not user relevance or personalized recommendation accuracy.')
    return metrics


def preprocessor(task):
    if task == 'type':
        cats, nums, text = ['country'], ['release_year', 'genre_count'], 'canonical_genres'
    else:
        cats, nums, text = ['country', 'type'], ['release_year', 'movie_minutes', 'tv_seasons', 'genre_count'], 'listed_in'
    return ColumnTransformer([
        ('categories', OneHotEncoder(handle_unknown='ignore'), cats),
        ('numbers', StandardScaler(), nums),
        ('genres', TfidfVectorizer(token_pattern=r'(?u)\b\w+\b'), text)], remainder='drop')


def classification(df, task):
    target = 'type' if task == 'type' else 'rating'
    p = folder('02_type_prediction' if task == 'type' else '03_rating_prediction')
    train, test = train_test_split(np.arange(len(df)), test_size=.2, random_state=SEED, stratify=df[target])
    assert not set(train) & set(test)
    split = pd.DataFrame({'show_id': df.show_id, 'split': 'train'})
    split.loc[test, 'split'] = 'test'
    split.to_csv(p / 'split_ids.csv', index=False)
    Xtrain, Xtest = df.iloc[train], df.iloc[test]
    ytrain, ytest = Xtrain[target], Xtest[target]
    folds = 3 if task == 'type' else 2  # The rarest rating has only two training examples.
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    candidates = {
        'logistic_regression': (LogisticRegression(max_iter=2500, class_weight='balanced', random_state=SEED), {'model__C': [.5, 2.0]}),
        'random_forest': (RandomForestClassifier(n_estimators=160, class_weight='balanced_subsample', random_state=SEED, n_jobs=2),
                          {'model__max_depth': [16, None], 'model__min_samples_leaf': [1, 3]})}
    rows, searches = [], {}
    for name, (model, grid) in candidates.items():
        pipeline = Pipeline([('features', preprocessor(task)), ('model', model)])
        search = GridSearchCV(pipeline, grid, cv=cv, scoring='f1_macro', n_jobs=1, error_score='raise')
        search.fit(Xtrain, ytrain)
        searches[name] = search
        pred = search.predict(Xtest)
        rows.append({'model': name, 'cv_macro_f1': search.best_score_,
                     'test_accuracy': accuracy_score(ytest, pred), 'test_macro_f1': f1_score(ytest, pred, average='macro'),
                     'parameters': json.dumps(search.best_params_)})
        pd.DataFrame(search.cv_results_).to_csv(p / f'{name}_cv_results.csv', index=False)
        pd.DataFrame({'show_id': Xtest.show_id, 'actual': ytest, 'predicted': pred}).to_csv(p / f'{name}_predictions.csv', index=False)
    selected = max(searches, key=lambda x: searches[x].best_score_)  # Test results never select the winner.
    model = searches[selected].best_estimator_
    baseline = DummyClassifier(strategy='most_frequent').fit(np.zeros((len(train), 1)), ytrain)
    bp = baseline.predict(np.zeros((len(test), 1)))
    rows.append({'model': 'majority_baseline', 'cv_macro_f1': np.nan,
                 'test_accuracy': accuracy_score(ytest, bp), 'test_macro_f1': f1_score(ytest, bp, average='macro'), 'parameters': '{}'})
    results = pd.DataFrame(rows)
    results.to_csv(p / 'model_comparison.csv', index=False)
    pred = model.predict(Xtest)
    report = classification_report(ytest, pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(p / 'classification_report.csv')
    fig, ax = plt.subplots(figsize=(10, 8) if task == 'rating' else (6, 5))
    ConfusionMatrixDisplay.from_predictions(ytest, pred, ax=ax, cmap='Blues', colorbar=False, xticks_rotation=90 if task == 'rating' else 0)
    plt.title(f'{target.title()} prediction | untouched 20% test set')
    figure(p / 'confusion_matrix.png')
    model_path = ROOT / f'models/{task}_classifier.joblib'
    joblib.dump(model, model_path, compress=3)
    assert np.array_equal(joblib.load(model_path).predict(Xtest.head(10)), pred[:10])
    metadata = {'selected_model': selected, 'selection': f'{folds}-fold training-only CV macro-F1',
                'train_rows': len(train), 'test_rows': len(test),
                'test_accuracy': accuracy_score(ytest, pred), 'test_macro_f1': f1_score(ytest, pred, average='macro'),
                'best_parameters': searches[selected].best_params_}
    # Explicit feature list is easier to audit than sklearn's internal selector representation.
    metadata['input_columns'] = ['country','release_year','genre_count','canonical_genres'] if task == 'type' else ['country','type','release_year','movie_minutes','tv_seasons','genre_count','listed_in']
    if task == 'type':
        rule = np.where(Xtest.duration_unit.eq('minutes'), 'Movie', 'TV Show')
        metadata['duration_unit_rule_accuracy_DIAGNOSTIC_ONLY'] = accuracy_score(ytest, rule)
    save_json(p / 'metrics.json', metadata)
    print(results.to_string(index=False)); print('Selected on CV:', selected)
    print('Selected test accuracy:', round(metadata['test_accuracy'], 4), 'macro-F1:', round(metadata['test_macro_f1'], 4))
    if task == 'rating':
        print('All 14 rating labels retained. Rare-label scores are unstable; see per-class support.')
    else:
        print('Duration, raw genres, title, ID, director and rating excluded. Genre vocabulary is normalized.')
        print('Duration-unit rule (shortcut diagnostic only):', metadata['duration_unit_rule_accuracy_DIAGNOSTIC_ONLY'])
    return metadata


def task4(df):
    p = folder('04_segmentation')
    prep = ColumnTransformer([
        ('genres', TfidfVectorizer(token_pattern=r'(?u)\b\w+\b'), 'canonical_genres'),
        ('categories', OneHotEncoder(handle_unknown='ignore'), ['country']),
        ('year', StandardScaler(), ['release_year'])], transformer_weights={'year': .3})
    embedding = Pipeline([('features', prep), ('svd', TruncatedSVD(n_components=20, random_state=SEED)), ('normalize', Normalizer())])
    Z = embedding.fit_transform(df)
    candidates, models = [], {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(Z)
        score = silhouette_score(Z, labels, sample_size=1500, random_state=SEED)
        candidates.append({'k': k, 'silhouette': score, 'inertia': km.inertia_})
        models[k] = km
    scores = pd.DataFrame(candidates)
    scores.to_csv(p / 'cluster_selection.csv', index=False)
    k = int(scores.loc[scores.silhouette.idxmax(), 'k'])
    model = models[k]
    labels = model.labels_
    df[['show_id', 'title', 'type', 'country', 'release_year', 'listed_in']].assign(cluster=labels).to_csv(p / 'cluster_assignments.csv', index=False)
    profiles = []
    for cluster in range(k):
        group = df.loc[labels == cluster]
        genres = group.listed_in.str.split(', ').explode().value_counts()
        profiles.append({'cluster': cluster, 'titles': len(group), 'movie_share': group.type.eq('Movie').mean(),
                         'median_year': group.release_year.median(), 'top_country': group.country.mode().iloc[0],
                         'top_genres': '; '.join(genres.head(3).index)})
    profiles = pd.DataFrame(profiles)
    profiles.to_csv(p / 'cluster_profiles.csv', index=False)
    coords = PCA(n_components=2, random_state=SEED).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(9, 5))
    for c in range(k):
        ax.scatter(coords[labels == c, 0], coords[labels == c, 1], s=5, alpha=.35, label=str(c))
    ax.set(xlabel='Principal component 1', ylabel='Principal component 2', title=f'Catalog segments | k={k} (2D projection only)')
    ax.legend(title='Cluster', markerscale=3)
    figure(p / 'clusters.png')
    joblib.dump(Pipeline([('embedding', embedding), ('cluster', model)]), ROOT / 'models/segmentation.joblib', compress=3)
    metrics = {'selected_k': k, 'sampled_silhouette': float(scores.silhouette.max()), 'selection_sample': 1500,
               'svd_explained_variance': float(embedding.named_steps['svd'].explained_variance_ratio_.sum())}
    save_json(p / 'metrics.json', metrics)
    print(scores.to_string(index=False)); print(profiles.to_string(index=False))
    print('Exploratory catalog groups, not validated audience segments. Labels are arbitrary.')
    return metrics


def forecast(history, horizon, method):
    values = np.asarray(history, dtype=float)
    if method == 'last_value':
        return np.repeat(values[-1], horizon)
    if method == 'three_year_mean':
        return np.repeat(values[-3:].mean(), horizon)
    recent = values[-10:]
    model = Ridge(alpha=1.0).fit(np.arange(len(recent)).reshape(-1, 1), recent)
    return np.maximum(0, model.predict(np.arange(len(recent), len(recent) + horizon).reshape(-1, 1)))


def task5(df):
    p = folder('05_forecasting')
    all_counts = df.groupby('release_year').size()
    all_counts.rename('titles').to_csv(p / 'all_release_year_counts.csv')
    series = all_counts.reindex(range(2000, 2021), fill_value=0)
    series.rename('titles').to_csv(p / 'model_series_2000_2020.csv')
    methods = ['last_value', 'three_year_mean', 'ridge_trend']
    records = []
    for cutoff in [2008, 2011, 2014]:
        train, valid = series.loc[:cutoff], series.loc[cutoff + 1:cutoff + 3]
        for method in methods:
            pred = forecast(train, len(valid), method)
            for year, actual, value in zip(valid.index, valid, pred):
                records.append({'origin': cutoff, 'year': year, 'method': method, 'actual': int(actual), 'prediction': float(value), 'absolute_error': float(abs(actual - value))})
    validation = pd.DataFrame(records)
    validation.to_csv(p / 'rolling_validation_predictions.csv', index=False)
    val_scores = validation.groupby('method').absolute_error.mean().sort_values()
    selected = str(val_scores.index[0])
    train, test = series.loc[:2017], series.loc[2018:2020]
    comparisons, predictions = [], []
    for method in methods:
        pred = forecast(train, 3, method)
        comparisons.append({'method': method, 'validation_mae': val_scores[method], 'test_mae': mean_absolute_error(test, pred),
                            'test_rmse': np.sqrt(mean_squared_error(test, pred)), 'selected_on_validation': method == selected})
        predictions.extend({'year': int(y), 'actual': int(a), 'prediction': float(v), 'method': method} for y, a, v in zip(test.index, test, pred))
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(p / 'model_comparison.csv', index=False)
    pd.DataFrame(predictions).to_csv(p / 'heldout_predictions.csv', index=False)
    future = forecast(series, 3, selected)
    future_table = pd.DataFrame({'year': [2021, 2022, 2023], 'illustrative_snapshot_count': future})
    future_table.to_csv(p / 'illustrative_forecast.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 4.7))
    ax.plot(series.index, series, 'o-', color='#146c94', label='Observed release counts in snapshot')
    ax.plot(test.index, forecast(train, 3, selected), 's--', color='#d08028', label='2018-2020 held-out forecast')
    ax.plot(future_table.year, future, 'o--', color='#299c80', label='Illustrative 2021-2023 extrapolation')
    ax.axvspan(2017.5, 2020.5, color='#d08028', alpha=.08)
    ax.set(xlabel='Release year', ylabel='Titles present in supplied catalog', title='Historical release-count exercise | not a current Netflix forecast')
    ax.legend(fontsize=8)
    figure(p / 'forecast.png')
    result = comparisons.loc[comparisons.method == selected].iloc[0].to_dict()
    save_json(p / 'metrics.json', result)
    save_json(ROOT / 'models/forecast_config.json', {'selected_method': selected, 'history': series.to_dict(), 'horizon': 3, 'cutoff': 2020})
    print(comparisons.to_string(index=False)); print(future_table.to_string(index=False))
    print('2021 excluded as incomplete. 2021-2023 values are a historical exercise, not a live forecast.')
    print('A static catalog is biased by catalog inclusion/removal and cannot recover total Netflix production.')
    return result


def task6(df, results):
    p = folder('06_analytics_engine')
    type_counts = df.type.value_counts()
    country_counts = df.loc[df.country.ne('Unknown'), 'country'].value_counts()
    genres = df.listed_in.str.split(', ').explode().value_counts()
    lag = df.loc[df.addition_lag.ge(0), 'addition_lag']
    cards = {'titles': len(df), 'movie_share': float(df.type.eq('Movie').mean()),
             'median_nonnegative_addition_lag_years': float(lag.median()),
             'unknown_director_share': float(df.director.eq('Unknown').mean()),
             'top_recorded_country': country_counts.index[0], 'top_recorded_country_count': int(country_counts.iloc[0]),
             'top_genre': genres.index[0], 'top_genre_count': int(genres.iloc[0]),
             'commercial_success_measurable': False}
    save_json(p / 'insights.json', cards)
    df[['show_id','genre_count','movie_minutes','tv_seasons','addition_lag','canonical_genres']].to_csv(p / 'engineered_features.csv', index=False)
    comparison = pd.DataFrame([{'task': k, **v} for k, v in results.items() if k in ['task2', 'task3']])
    comparison.to_csv(p / 'cross_task_model_registry.csv', index=False)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    type_counts.plot.bar(ax=axs[0,0], color=['#146c94', '#299c80'], rot=0, title='Catalog composition')
    country_counts.head(6).sort_values().plot.barh(ax=axs[0,1], color='#146c94', title='Recorded countries (unknown excluded)')
    genres.head(6).sort_values().plot.barh(ax=axs[1,0], color='#299c80', title='Genre assignments (multi-label)')
    df.groupby(df.date_added.dt.year).size().plot.bar(ax=axs[1,1], color='#d08028', title='Catalog additions (2021 incomplete)')
    for ax in axs.flat:
        ax.set_xlabel(''); ax.set_ylabel('')
    figure(p / 'analytics_dashboard.png')
    insights = [
        f"Movies account for {cards['movie_share']:.1%} of the deduplicated catalog. This measures supply, not preference.",
        f"The largest recorded country is {cards['top_recorded_country']} ({cards['top_recorded_country_count']:,} titles); country provenance is unverified.",
        f"The most frequent genre assignment is {cards['top_genre']} ({cards['top_genre_count']:,}); one title can appear in several genres.",
        f"Director information is unknown for {cards['unknown_director_share']:.1%} of records; do not treat absence as a person's identity.",
        'Use similarity recommendations and segments to organize a discovery interface, then evaluate with consented user interaction data.',
        'To measure success, obtain a defined target (watch-hours, completion, retention or revenue), exposure dates and a time-based evaluation split. No success score is invented here.'
    ]
    (p / 'automated_insights.txt').write_text('\n\n'.join(insights), encoding='utf-8')
    print('\n'.join(insights))
    return cards


def finalize(results, started):
    import scipy
    versions = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'scikit-learn': sklearn.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__, 'joblib': joblib.__version__}
    manifest = {'utc_run_completed': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': round(time.time() - started, 2),
                'random_seed': SEED, 'versions': versions, 'results': results,
                'checks': ['unique source IDs', 'semantic duplicate removal', 'valid parsed dates and durations',
                           'disjoint classification splits', 'no self recommendation', 'saved classifier reload parity']}
    save_json(OUT / 'run_manifest.json', manifest)
    print('Completed all six tasks. Actual metrics, split IDs, predictions, figures and models saved.')
    print('Runtime:', manifest['elapsed_seconds'], 'seconds')
    return manifest
