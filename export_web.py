"""Export exact TF-IDF neighbors and saved random forest test predictions."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.pipeline import recommendation_text

root = Path(__file__).resolve().parent
e = root / 'evidence'
df = pd.read_csv(e/'00_data_audit/cleaned_catalog.csv',keep_default_na=False)
def read(folder):
    return pd.read_csv(e/folder,index_col='show_id')
for key,folder in [('format','02_type_prediction'),('rating_est','03_rating_prediction')]:
    df[key] = df.show_id.map(read(folder+'/random_forest_predictions.csv').predicted).fillna('')
df['cluster'] = df.show_id.map(read('04_segmentation/cluster_assignments.csv').cluster)
x = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b').fit_transform(recommendation_text(df))
neighbors = []
for i in range(0,len(df),64):
    scores = (x[i:i+64] @ x.T).toarray()
    for j,row in enumerate(scores):
        row[i+j] = -1
        neighbors.append([[int(k),round(row[k],4)] for k in np.argsort(-row,kind='stable')[:5]])
assert [df.show_id[k] for k,s in neighbors[0]] == pd.read_csv(e/'01_recommendations/recommendations_s1.csv').show_id.tolist()
columns = 'show_id title type country release_year listed_in rating cluster format rating_est'.split()
payload = dict(rows=df[columns].values.tolist(), neighbors=neighbors,
               forecasts=pd.read_csv(e/'05_forecasting/heldout_predictions.csv').values.tolist())
(root/'docs/catalog.js').write_text('const db='+json.dumps(payload,separators=(',',':'))+';\n')
