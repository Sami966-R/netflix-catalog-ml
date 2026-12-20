"""Exploratory sensitivity analysis. Refit fixed models on each split."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from src.pipeline import preprocessor, ROOT, SEED

def run():
    root = ROOT / 'evidence'
    df = pd.read_csv(root/'00_data_audit/cleaned_catalog.csv',parse_dates=['date_added']).fillna({'canonical_genres':''})
    split = pd.read_csv(root/'02_type_prediction/split_ids.csv').set_index('show_id').split
    assert df.show_id.is_unique and set(df.show_id)==set(split.index)
    masks={'Stratified':df.show_id.map(split).eq('test'),'2021 additions':df.date_added.ge('2021-01-01')}
    output=[]
    for name,mask in masks.items():
        train, test = df[~mask],df[mask]
        if name=="Stratified":
            train,test=train_test_split(df,test_size=.2,random_state=SEED,stratify=df.type)
            assert set(test.show_id)==set(df[mask].show_id)
        if name=='2021 additions':
            assert train.date_added.max()<test.date_added.min()
        preds = pd.DataFrame({'show_id':test.show_id,'actual':test.type})
        for mode in ['Majority','Country + year','With genres']:
            if mode=='Majority':
                pred=[train.type.mode()[0]]*len(test)
            else:
                prep=preprocessor('type')
                if mode=='Country + year':
                    prep.transformers=[prep.transformers[0],('year',prep.transformers[1][1],['release_year'])]
                forest=RandomForestClassifier(n_estimators=160, max_depth=16,min_samples_leaf=1,
                    random_state=SEED,class_weight='balanced_subsample',n_jobs=2)
                model=make_pipeline(prep,forest)
                cols=['country','release_year']+(['genre_count','canonical_genres'] if mode=='With genres' else [])
                model.fit(train[cols],train.type)
                pred=model.predict(test[cols])
            preds[mode]=pred
            output.append(dict(split=name,features=mode,train=len(train),test=len(test),
                accuracy=accuracy_score(test.type,pred),macro_f1=f1_score(test.type,pred,average='macro'),
                tv_recall=recall_score(test.type,pred,pos_label='TV Show')))
        preds.to_csv(root/(name.split()[0]+'_audit.csv'),index=False)
    results=pd.DataFrame(output)
    results.to_csv(ROOT/'docs/robustness.csv',index=False)
    print(results.to_string(index=False))

if __name__=='__main__':
    run()
