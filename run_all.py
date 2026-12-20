"""Execute notebook cells and save their real stdout and generated chart outputs.

Run from any directory: python run_all.py
The notebook can also be opened and rerun in Jupyter or Colab.
"""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

STEPS = [
    ('Setup', 'Run from the extracted project folder. Each task below is executed in order. The source functions are in src/pipeline.py; this notebook keeps the workflow readable.',
     'import time\nfrom src.pipeline import *\nstarted = time.time()\nresults = {}', []),
    ('Data audit', 'Keep source bytes unchanged. Remove duplicate content rows ignoring show_id; normalize semantic missing values; flag suspicious titles without inventing replacements.',
     'df = load_data()\nprint(df.head(3).to_string(index=False))', []),
    ('Task 1 - Content recommendations', 'Field-prefixed TF-IDF tokens encode genre, country, director, rating, type and decade. Cosine similarity ranks five other titles. Genre-overlap precision@5 is only a consistency proxy; compare random recommendations and a no-genre ablation. No user histories exist.',
     'results["task1"] = task1(df)', ['01_recommendations/evaluation.png']),
    ('Task 2 - Movie or TV Show', 'Use an 80/20 stratified split and training-only three-fold cross-validation. Compare logistic regression and random forest with a majority baseline. Remove duration, raw genre format labels and rating to reduce target shortcuts. Select by CV macro-F1 before inspecting test scores.',
     'results["task2"] = classification(df, "type")', ['02_type_prediction/confusion_matrix.png']),
    ('Task 3 - Audience rating classification', 'Predict the original 14 audience-rating categories, not viewer star ratings. Train-only two-fold tuning accommodates the rarest classes. Report macro-F1 and per-class support as well as accuracy. Country, type, genre, release year, separate minutes/seasons and genre count are inputs.',
     'results["task3"] = classification(df, "rating")', ['03_rating_prediction/confusion_matrix.png']),
    ('Task 4 - Content segmentation', 'Encode genres/country and scale year with a 0.3 weight. Reduce to 20 dimensions, normalize, and compare K-Means k=2..7. Choose by sampled silhouette. Interpret cluster profiles; the 2D chart is only a projection.',
     'results["task4"] = task4(df)', ['04_segmentation/clusters.png']),
    ('Task 5 - Historical trend forecasting', 'Count release years in the observed catalog, using 2000-2020. Use rolling validation origins 2008, 2011 and 2014 (three-year horizons); hold out 2018-2020. Compare last-value, trailing-three-year mean and ridge trend. Refit the validation winner to extrapolate 2021-2023 as a historical exercise. Incomplete 2021 data and selection bias prevent reliable current business forecasts.',
     'results["task5"] = task5(df)', ['05_forecasting/forecast.png']),
    ('Task 6 - Analytics engine', 'Reuse the evaluated models, engineer transparent features, generate descriptive insights and a visual dashboard. Commercial success cannot be measured: no audience, engagement, cost or revenue target is supplied. This completes the feasible analytics workflow while stating that limitation.',
     'results["task6"] = task6(df, results)', ['06_analytics_engine/analytics_dashboard.png']),
    ('Evidence manifest', 'Record package versions, seed, runtime, checks and metrics. Train/test IDs and per-row predictions are in evidence/. The models remain fitted on training data so their holdout claims stay reproducible.',
     'manifest = finalize(results, started)', [])
]


def main():
    cells, log, namespace = [], [], {'__name__': '__notebook__'}
    for number, (title, explanation, code, images) in enumerate(STEPS, 1):
        print(f'Running: {title}', flush=True)
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': f'## {title}\n\n{explanation}'})
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                exec(compile(code, f'<notebook cell {number}>', 'exec'), namespace)
        except Exception:
            print(output.getvalue())
            raise
        text = output.getvalue()
        print(text, flush=True)
        log.append(f'=== {title} ===\n{text}')
        outputs = [{'output_type': 'stream', 'name': 'stdout', 'text': text}]
        for relative in images:
            outputs.append({'output_type': 'display_data', 'metadata': {}, 'data': {
                'image/png': base64.b64encode((ROOT / 'evidence' / relative).read_bytes()).decode(),
                'text/plain': f'Generated chart: {relative}'}})
        notebook_code = code
        if images:
            notebook_code += '\nfrom IPython.display import display, Image as NotebookImage'
            for relative in images:
                notebook_code += f'\ndisplay(NotebookImage(filename="evidence/{relative}"))'
        cells.append({'cell_type': 'code', 'execution_count': number, 'metadata': {}, 'source': notebook_code, 'outputs': outputs})
    notebook = {'nbformat': 4, 'nbformat_minor': 4, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': namespace['manifest']['versions']['python']}}, 'cells': cells}
    (ROOT / 'Netflix_ML_All_Tasks.ipynb').write_text(json.dumps(notebook, indent=1), encoding='utf-8')
    (ROOT / 'evidence/run_log.txt').write_text('\n'.join(log), encoding='utf-8')


if __name__ == '__main__':
    main()
