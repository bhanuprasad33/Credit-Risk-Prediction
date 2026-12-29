from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import joblib
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['income','debt_ratio','credit_history_years','late_payments']
def generate(n=5000):
    rng=np.random.default_rng(42)
    x=pd.DataFrame(dict(income=rng.lognormal(10.8,.6,n),debt_ratio=rng.beta(2,5,n),credit_history_years=rng.uniform(0,30,n),late_payments=rng.poisson(1,n)))
    p=1/(1+np.exp(-(-2+4*x.debt_ratio+.45*x.late_payments-.06*x.credit_history_years-.000008*x.income)))
    x['default']=rng.binomial(1,p)
    return x

def train():
    for folder in ('data','reports','models'):
        (ROOT/folder).mkdir(exist_ok=True)
    df=generate(); df.to_csv(ROOT/'data/synthetic.csv',index=False)
    X,y=df[FEATURES],df.default
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    a,v,c,w=train_test_split(a,c,test_size=.25,random_state=42,stratify=c)
    candidates={'Logistic regression':LogisticRegression(max_iter=1000),'Random forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=10,random_state=42)}
    try:
        from xgboost import XGBClassifier
        candidates['XGBoost']=XGBClassifier(n_estimators=100,max_depth=3,random_state=42,n_jobs=2)
    except ImportError: pass
    scores=[]; fitted={}
    for name,est in candidates.items():
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est); model.fit(a,c)
        p=model.predict_proba(v)[:,1]; pred=p>=.5
        scores.append(dict(model=name,roc_auc=roc_auc_score(w,p),precision=precision_score(w,pred,zero_division=0),recall=recall_score(w,pred,zero_division=0),f1=f1_score(w,pred,zero_division=0))); fitted[name]=model
    results=pd.DataFrame(scores).sort_values('roc_auc',ascending=False); results.to_csv(ROOT/'reports/validation.csv',index=False)
    name=results.iloc[0].model; model=fitted[name]; model.fit(pd.concat([a,v]),pd.concat([c,w])); p=model.predict_proba(b)[:,1]; pred=p>=.5
    pd.DataFrame([dict(model=name,roc_auc=roc_auc_score(d,p),precision=precision_score(d,pred,zero_division=0),recall=recall_score(d,pred,zero_division=0),f1=f1_score(d,pred,zero_division=0))]).to_csv(ROOT/'reports/test.csv',index=False)
    b.assign(default_probability=p).sort_values('default_probability').to_csv(ROOT/'reports/risk_ranking.csv',index=False); joblib.dump(model,ROOT/'models/model.joblib'); print(results)
if __name__=='__main__': train()
