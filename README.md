# Netflix catalog analysis

**[Open the six interactive workflows](https://sami966-r.github.io/netflix-catalog-ml/)** · [Download the complete project](https://github.com/Sami966-R/netflix-catalog-ml/archive/refs/heads/main.zip)

Search for *Money Heist* in **Similar titles**. In **Movie or TV** and **Age ratings**, choose a country, genre and year, then select **Estimate**. The browser finds 25 neighbors in the corresponding training partition. The age estimate also filters by format. These exploratory votes have no validated accuracy. Search the separate random forest panel to inspect actual test predictions.

Use **Clusters** to inspect group membership, **Forecasts** to compare three methods by year, and **Catalog** to filter titles or expand the SQL audit. Inputs stay in the browser.

## Project files

- [Original dataset](data/netflix.csv) · 8,790 rows from the supplied training snapshot. No additional data license is granted.
- [Executed notebook](Netflix_ML_All_Tasks.ipynb) · all six tasks with charts
- [Technical report](reports/Netflix_ML_Professional_Report.pdf) · original six-task analysis
- [Models](models/) · four trained artifacts and forecast settings. Prefer rebuilding locally. Only load trusted joblib files.
- [Evidence archive](evidence.zip) · extracted outputs, assignments, test predictions, charts and checks. The source fingerprint is omitted from public results.
- [Scores](docs/robustness.csv) · [Annual counts](docs/additions.csv) · [SQL](audit.sql)

## Format prediction

**Can we distinguish movies from TV shows without reading the duration?** In this snapshot, minutes and seasons reveal the answer. I excluded duration and compared a random forest with and without genre features.

## What changes when we remove genres?

| Test set | Always movie | Country and release year | Add genre tags and count | Macro F1 with genres |
|---|---:|---:|---:|---:|
| 1,498 additions in 2021 | 66.29% | 73.83% | 88.79% | 0.875 |
| 1,758 stratified random titles | 69.68% | 70.82% | 89.36% | 0.873 |

On the 2021 split, adding genres improved accuracy by **14.95 percentage points** using unrounded scores. Genre names can still reveal format. Before using this for missing metadata, I would check whether those tags exist when format is unknown.

The date split trains on 7,289 earlier additions and evaluates through 25 September 2021. Model settings came from the random experiment, which included later records. This retrospective comparison needs independent validation on a fresh snapshot.

## Six workflows

| Analysis | Result or limitation |
|---|---|
| Content similarity | TF-IDF and cosine similarity. Without genre inputs, 47.8% of top-five suggestions shared a genre across 200 queries. This measures tag overlap only. |
| Format classification | Compare logistic regression and random forest, then check feature dependence across splits. |
| Maturity rating | 47.61% accuracy and 0.320 macro F1 highlight weak performance across rating classes. |
| Clustering | Five K-means groups with sampled silhouette around 0.245. Treat the groups as exploratory. |
| Release-year counts | For 2018–2020, the last-value baseline beat Ridge with mean absolute error of 64 versus 131.84 titles. |
| Catalog reporting | Summarize metadata and audit additions by year in [SQLite](audit.sql). The snapshot contains no viewing histories or revenue. |

## Reproduce the analysis

Use Python 3.12 in a virtual environment. From the extracted project root, run the following commands to regenerate evidence and models. No separate data download is needed. The checks expect the bundled snapshot. Run without Python optimization.

```sh
python -m pip install -r requirements.txt
python run_all.py
python verify_evidence.py
python robustness.py
python dashboard.py
python export_web.py
```

Open `docs/index.html` with both JavaScript files in the same folder. The bundled dashboard also works without Python. To regenerate the optional PDF, install `requirements-report.txt` and run `python build_report.py`. The report generator uses DejaVu fonts on Linux.

Muhammad Samiullah · Independent portfolio extension of machine learning training tasks. No affiliation with Netflix.
