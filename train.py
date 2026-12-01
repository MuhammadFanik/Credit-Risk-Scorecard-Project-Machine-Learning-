"""Reproducible educational credit-risk benchmark; never use for actual lending."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse, json, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, precision_score, recall_score, f1_score
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parent
COLS='checking duration history purpose amount savings employment installment status guarantor residence property age other_plans housing credits job dependents telephone foreign target'.split()
# Limit demonstration to financial/application variables; exclude demographic and proxy-rich fields.
NUM=['duration','amount','installment','credits']; CAT=['checking','history','purpose','savings','employment','other_plans']; FEATURES=NUM+CAT
URL='https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'
SEED=42
class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Fit only on training fold; greedily remove redundant columns."""
    def __init__(self, threshold=.95): self.threshold=threshold
    def fit(self,X,y=None):
        c=np.nan_to_num(np.abs(np.corrcoef(X,rowvar=False))); keep=[]
        for j in range(X.shape[1]):
            if not any(c[j,k]>self.threshold for k in keep): keep.append(j)
        self.keep_=np.array(keep); return self
    def transform(self,X): return X[:,self.keep_]
def data(smoke=False):
    if not smoke:
        p=ROOT/'data/german.data'
        if not p.exists(): urllib.request.urlretrieve(URL,p)
        d=pd.read_csv(p,sep=r'\s+',names=COLS)
        if len(d)!=1000 or set(d.target)!={1,2}: raise ValueError('Unexpected dataset schema')
        return d[FEATURES],(d.target==2).astype(int)
    rng=np.random.default_rng(SEED); n=800
    d=pd.DataFrame({'duration':rng.integers(6,61,n),'amount':rng.integers(300,15000,n),'installment':rng.integers(1,5,n),'credits':rng.integers(1,5,n)})
    for c,levels in zip(CAT,[['A11','A12','A13','A14'],['A30','A31','A32','A33','A34'],['A40','A41','A42','A43','A44','A45','A46','A48','A49','A410'],['A61','A62','A63','A64','A65'],['A71','A72','A73','A74','A75'],['A141','A142','A143']]): d[c]=rng.choice(levels,n)
    z=-2+.035*(d.duration-20)+.00012*d.amount+.85*(d.checking=='A11')+.5*(d.history=='A30')
    return d,pd.Series(rng.binomial(1,1/(1+np.exp(-z))))
def pipe(model):
    # Rare category pooling is fitted in each CV fold; no target statistics used.
    pre=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=5,sparse_output=False,drop=None))]),CAT)])
    return Pipeline([('pre',pre),('variance',VarianceThreshold()),('correlation',CorrelationFilter()),('model',model)])
class CatAdapter(ClassifierMixin, BaseEstimator):
    def fit(self,X,y):
        from catboost import CatBoostClassifier
        self.model_=CatBoostClassifier(iterations=50,depth=4,thread_count=1,random_seed=42,verbose=False,allow_writing_files=False).fit(X,y)
        self.classes_=np.array([0,1]); return self
    def predict_proba(self,X): return self.model_.predict_proba(X)
    def predict(self,X): return self.predict_proba(X).argmax(axis=1)
def models():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    return {'Dummy':DummyClassifier(strategy='prior'),'Logistic':LogisticRegression(max_iter=1000),'kNN':KNeighborsClassifier(n_neighbors=15),'Naive Bayes':GaussianNB(),'Decision Tree':DecisionTreeClassifier(max_depth=4,random_state=42),'Random Forest':RandomForestClassifier(n_estimators=60,max_depth=6,random_state=42,n_jobs=1),'AdaBoost':AdaBoostClassifier(n_estimators=40,random_state=42),'Gradient Boosting':GradientBoostingClassifier(n_estimators=60,max_depth=2,random_state=42),'XGBoost':XGBClassifier(n_estimators=50,max_depth=3,n_jobs=1,random_state=42,verbosity=0),'LightGBM':LGBMClassifier(n_estimators=50,num_leaves=15,n_jobs=1,random_state=42,verbosity=-1),'CatBoost':CatAdapter()}
def cost(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,np.asarray(p)>=t,labels=[0,1]).ravel(); return int(fp+5*fn)
def stats(y,p,t):
    pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(roc_auc=roc_auc_score(y,p),pr_auc=average_precision_score(y,p),brier=brier_score_loss(y,p),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),cost=cost(y,p,t),confusion=[int(x) for x in [tn,fp,fn,tp]])
def run(smoke=False,full=False):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X,y=data(smoke); Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr,Xval,ytr,yval=train_test_split(Xdev,ydev,test_size=.25,stratify=ydev,random_state=42)
    cv=StratifiedKFold(3,shuffle=True,random_state=42)
    candidates={n:pipe(m) for n,m in models().items()}
    base=[(n,candidates[n]) for n in ['Logistic','Random Forest','Gradient Boosting']]
    candidates['Voting']=VotingClassifier(base,voting='soft'); candidates['Stacking']=StackingClassifier(base,final_estimator=LogisticRegression(),cv=cv)
    # Nested tuning: outer validation never contributes to inner Optuna search.
    def tune(x,y):
        def objective(trial):
            p=pipe(LogisticRegression(C=trial.suggest_float('C',.001,100,log=True),max_iter=1000))
            return cross_val_score(p,x,y,cv=cv,scoring='roc_auc').mean()
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42)); study.optimize(objective,n_trials=15 if full else 5)
        return pipe(LogisticRegression(**study.best_params,max_iter=1000))
    nested=[]
    for a,b in cv.split(Xtr,ytr):
        m=tune(Xtr.iloc[a],ytr.iloc[a]); m.fit(Xtr.iloc[a],ytr.iloc[a]); nested.append(roc_auc_score(ytr.iloc[b],m.predict_proba(Xtr.iloc[b])[:,1]))
    candidates['Tuned Logistic']=tune(Xtr,ytr)
    rows=[]; fitted={}
    for name,m in candidates.items():
        oof=cross_val_predict(m,Xtr,ytr,cv=cv,method='predict_proba')[:,1]
        # Calibrate within training only, validation used for model/threshold selection.
        cal=CalibratedClassifierCV(m,method='sigmoid',cv=cv); cal.fit(Xtr,ytr); fitted[name]=cal
        p=cal.predict_proba(Xval)[:,1]; rows.append(dict(model=name,cv_auc=roc_auc_score(ytr,oof),**stats(yval,p,1/6)))
        print(name,flush=True)
    # Blending: base fit on one subset; meta fit on disjoint subset, evaluate on validation.
    a,b,ya,yb=train_test_split(Xtr,ytr,test_size=.3,stratify=ytr,random_state=7)
    blend=[clone(m).fit(a,ya) for _,m in base]; meta=LogisticRegression().fit(np.column_stack([m.predict_proba(b)[:,1] for m in blend]),yb)
    bp=lambda x:meta.predict_proba(np.column_stack([m.predict_proba(x)[:,1] for m in blend]))[:,1]
    rows.append(dict(model='Blending',cv_auc=None,**stats(yval,bp(Xval),1/6)))
    # Select by validation cost at theoretical calibrated cutoff, then optimize cutoff on validation only.
    winner=min(rows,key=lambda r:(r['cost'],-r['roc_auc']))['model']; predict=bp if winner=='Blending' else lambda x:fitted[winner].predict_proba(x)[:,1]
    pv=predict(Xval); t=float(min(np.linspace(.01,.99,99),key=lambda q:cost(yval,pv,q))); pt=predict(Xtest)
    # Paired exact McNemar test against fixed logistic benchmark at same cutoff.
    pa=fitted['Logistic'].predict_proba(Xtest)[:,1]; aa=(pt>=t)==ytest.to_numpy(); bb=(pa>=t)==ytest.to_numpy(); n01=int(sum(~aa&bb)); n10=int(sum(aa&~bb))
    # VIF diagnostic on train-only numerical values, using regression R².
    from sklearn.linear_model import LinearRegression
    vif={c:float(1/max(1-LinearRegression().fit(Xtr[NUM].drop(columns=c),Xtr[c]).score(Xtr[NUM].drop(columns=c),Xtr[c]),1e-12)) for c in NUM}
    out=ROOT/'artifacts'/('smoke' if smoke else 'real'); out.mkdir(parents=True,exist_ok=True)
    result=dict(mode='SYNTHETIC SMOKE ONLY' if smoke else 'UCI historical benchmark',n=len(X),split=[len(Xtr),len(Xval),len(Xtest)],positive_rate=float(y.mean()),winner=winner,threshold=t,test=stats(ytest,pt,t),test_at_half=stats(ytest,pt,.5),nested_auc=nested,vif=vif,mcnemar=dict(discordant=[n01,n10],p=float(binomtest(n01,n01+n10,.5).pvalue) if n01+n10 else 1.0),rows=rows)
    # A separate transparent logistic scorecard is exported for browser parity, not presented as champion.
    score=candidates['Tuned Logistic'].fit(Xtr,ytr); joblib.dump(score,out/'scorecard.joblib'); joblib.dump({'winner':winner,'threshold':t,'model':(blend,meta) if winner=='Blending' else fitted[winner]},out/'champion.joblib')
    export_browser(score,Xtr,out,smoke)
    result['scorecard_test']=stats(ytest,score.predict_proba(Xtest)[:,1],1/6)
    (out/'results.json').write_text(json.dumps(result,indent=2)); pd.DataFrame(rows).to_csv(out/'leaderboard.csv',index=False)
    pd.DataFrame({'actual':ytest.to_numpy(),'probability':pt}).to_csv(out/'test_predictions.csv',index=False)
    Xtr.assign(target=ytr).to_csv(out/'training_data.csv',index=False)
    explain(score,Xtr,Xtest,out,full)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
def export_browser(score,X,out,smoke):
    pre=score.named_steps['pre']; enc=pre.named_transformers_['categorical'].named_steps['encode']; scaler=pre.named_transformers_['numeric'].named_steps['scale']; model=score.named_steps['model'];
    # Export additive raw-feature effects by evaluating each category / unit change through fitted pipeline.
    ref={c:float(X[c].median()) for c in NUM}; ref.update({c:str(X[c].mode()[0]) for c in CAT}); df=pd.DataFrame([ref]); intercept=float(score.decision_function(df)[0]); effects={}
    for c in NUM:
        r=ref.copy(); r[c]+=1; effects[c]=float(score.decision_function(pd.DataFrame([r]))[0]-intercept)
    for c in CAT:
        effects[c]={}
        for v in sorted(X[c].unique()):
            r=ref.copy(); r[c]=v; effects[c][v]=float(score.decision_function(pd.DataFrame([r]))[0]-intercept)
    payload=dict(mode='SYNTHETIC DEMO — NOT REAL CREDIT RESULTS' if smoke else 'Historical UCI benchmark — educational only',ref=ref,intercept=intercept,effects=effects,bounds={c:[float(X[c].min()),float(X[c].max())] for c in NUM})
    # Verify exact exported logit on all training rows.
    logits=[intercept+sum(effects[c]*(r[c]-ref[c]) for c in NUM)+sum(effects[c][r[c]] for c in CAT) for _,r in X.iterrows()]; assert np.allclose(logits,score.decision_function(X),atol=1e-8)
    (out/'browser_model.json').write_text(json.dumps(payload)); template=(ROOT/'browser_template.html').read_text(); (out/'index.html').write_text(template.replace('__MODEL__',json.dumps(payload)))
def explain(score,Xtr,Xtest,out,full):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.inspection import PartialDependenceDisplay
    PartialDependenceDisplay.from_estimator(score,Xtr,['duration','amount']); plt.tight_layout(); plt.savefig(out/'pdp.png'); plt.close('all')
    # Exact independent-background linear SHAP in transformed log-odds space.
    transform=score[:-1]; a=transform.transform(Xtr); b=transform.transform(Xtest); coef=score.named_steps['model'].coef_[0]; phi=(b-a.mean(axis=0))*coef
    assert np.allclose(phi.sum(axis=1)+score.named_steps['model'].intercept_[0]+a.mean(axis=0)@coef,score.decision_function(Xtest))
    names=score.named_steps['pre'].get_feature_names_out()[score.named_steps['variance'].get_support()][score.named_steps['correlation'].keep_]
    pd.DataFrame({'feature':names,'mean_abs_shap':abs(phi).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False).to_csv(out/'linear_shap.csv',index=False)
    if full:
        from lime.lime_tabular import LimeTabularExplainer
        exp=LimeTabularExplainer(a,feature_names=list(names),class_names=['good','bad'],random_state=42).explain_instance(b[0],score.named_steps['model'].predict_proba,num_features=8)
        (out/'lime.json').write_text(json.dumps(exp.as_list()))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--full',action='store_true'); args=p.parse_args(); from train import run as execute; execute(args.smoke,args.full)
