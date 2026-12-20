# Netflix catalog analysis

**Can we distinguish movies from TV shows without reading the duration?** In this snapshot, minutes and seasons reveal the answer. I excluded duration and compared a random forest with and without genre features.

[Download the interactive dashboard](https://github.com/Sami966-R/netflix-catalog-ml/raw/refs/heads/main/docs/index.html) and open the saved HTML in a browser. It works offline. You can also inspect the [scores](docs/robustness.csv) and [annual counts](docs/additions.csv) directly on GitHub.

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

Use Python 3.12 in a virtual environment. Supply your own authorized copy of the training CSV at `data/netflix.csv`. This repository includes aggregate results. The original data, row-level outputs, generated notebook and model files stay local.

Required columns are `show_id,type,title,director,country,date_added,release_year,rating,duration,listed_in`. Dates use month/day/year. Checks target the original 8,790 rows, with 8,787 remaining after deduplication. Other versions may fail those checks.

Source SHA-256 is `90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3`.

```sh
python -m pip install -r requirements.txt
python run_all.py
python verify_evidence.py
python robustness.py
python dashboard.py
```

The runner builds an executed notebook and writes local evidence. The last two scripts refit the format classifiers, verify scores against individual predictions and generate the offline dashboard. Run without Python optimization so assertions remain active.

Muhammad Samiullah · Independent portfolio extension of machine learning training tasks. No affiliation with Netflix.
