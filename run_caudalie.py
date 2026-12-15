"""Reproduce the local Caudalie text-classification experiment and exploratory topics."""
import csv, json, os, warnings
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import NMF
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_score, recall_score

HERE=Path(__file__).resolve().parent
DATA=HERE/'caudalie_experiment_private'
def read(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    return [r['text'] for r in rows],np.array([int(r['label_low_rating']) for r in rows])

def main():
    train,y=read('train')
    test,y_test=read('test')
    assert set(y)==set(y_test)=={0,1}
    vector=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=6000,sublinear_tf=True)
    X=vector.fit_transform(train); X_test=vector.transform(test)
    rng=np.random.default_rng(42)
    minority=np.flatnonzero(y==1); majority=np.flatnonzero(y==0)
    idx=np.concatenate([majority,rng.choice(minority,len(majority),replace=True)])
    rng.shuffle(idx)
    # No test examples enter the vocabulary, oversampling, or training.
    models=[
        ('Majority',DummyClassifier(strategy='most_frequent'),False),
        ('TF-IDF + LogisticRegression',LogisticRegression(max_iter=500,random_state=42),True),
        ('TF-IDF + MLP (64, 16)',MLPClassifier(hidden_layer_sizes=(64,16),alpha=.01,max_iter=45,random_state=42,solver='adam'),True),
    ]
    metrics={}
    print(f'scikit-learn={sklearn.__version__}; train={len(y)}; test={len(y_test)}; features={X.shape[1]}',flush=True)
    for name,model,balanced in models:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always',ConvergenceWarning)
            model.fit(X[idx] if balanced else X,y[idx] if balanced else y)
        pred=model.predict(X_test)
        result=dict(accuracy=round(accuracy_score(y_test,pred),4),macro_f1=round(f1_score(y_test,pred,average='macro'),4),
                    f1_1_to_3=round(f1_score(y_test,pred,pos_label=1,zero_division=0),4),
                    precision_1_to_3=round(precision_score(y_test,pred,pos_label=1,zero_division=0),4),
                    recall_1_to_3=round(recall_score(y_test,pred,pos_label=1,zero_division=0),4),
                    confusion_actual_rows_pred_cols_4to5_then_1to3=confusion_matrix(y_test,pred,labels=[0,1]).tolist(),
                    convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in captured))
        metrics[name]=result
        print(name,json.dumps(result),flush=True)

    stop='и в не на с я у за для но как к по из а то это что очень мне его от все все бы еще ещё так этот она он до при после или уже тоже всем можно my the and a of to in is it for'.split()
    tv=TfidfVectorizer(ngram_range=(1,1),stop_words=stop,min_df=5,max_df=.85,max_features=2000)
    T=tv.fit_transform(train)
    nmf=NMF(n_components=5,init='nndsvda',max_iter=450,random_state=42)
    W=nmf.fit_transform(T)
    vocab=tv.get_feature_names_out()
    counts=np.bincount(W[W.sum(axis=1)>0].argmax(axis=1),minlength=5)
    topics=[dict(topic=i+1,terms=vocab[row.argsort()[-8:][::-1]].tolist(),train_docs=int(counts[i]))
            for i,row in enumerate(nmf.components_)]
    (DATA/'experiment_results.json').write_text(json.dumps({'sklearn':sklearn.__version__,'metrics':metrics,'topics_exploratory_train_only':topics},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Done. Aggregate metrics and exploratory topic words: caudalie_experiment_private/experiment_results.json')

if __name__=='__main__':main()
