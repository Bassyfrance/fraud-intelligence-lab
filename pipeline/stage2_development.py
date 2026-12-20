"""Reproduce the five frozen development baselines; no holdout scoring entry point.

Derived from original experimental cells 25–31. All generated artifacts are private.
"""
from pathlib import Path
import hashlib
import json
import platform
import pandas as pd
import numpy as np
import sklearn
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
    precision_score, recall_score, f1_score, matthews_corrcoef, balanced_accuracy_score, confusion_matrix)
from .config import cli, sha256, load, dump, require, environment, EXPECTED_HASH, COUNTS, SPLITS, RECORD_HASHES
from .checkpoints import Checkpoints
from . import stage1_split, stage0_audit, config, checkpoints

SEED=42
MODELS={
 'B0_dummy':{'strategy':'prior'},
 'B1_logistic':{'C':1.0,'solver':'lbfgs','max_iter':400,'class_weight':'balanced','random_state':SEED},
 'B2_tree':{'max_depth':6,'min_samples_leaf':100,'class_weight':'balanced','random_state':SEED},
 'B3_forest':{'n_estimators':80,'max_depth':10,'min_samples_leaf':50,'class_weight':'balanced','random_state':SEED,'n_jobs':2},
 'B4_xgboost':{'n_estimators':120,'max_depth':4,'learning_rate':0.1,'tree_method':'hist','objective':'binary:logistic','eval_metric':'logloss','random_state':SEED,'n_jobs':2}
}
INPUTS=['type','amount']
_DEV=None
NAMES=list(MODELS)+['06_freeze']
FILES={n:{'model.joblib','validation_metrics.json','validation_scores.csv'} for n in MODELS}
FILES['06_freeze']={'validation_comparison.csv','freeze.json'}
DEPS={n:() for n in MODELS}
DEPS['06_freeze']=tuple(MODELS)
REFERENCE_ENV={'python':'3.13.18','pandas':'2.2.3','numpy':'2.4.6','sklearn':'1.6.1','joblib':'1.6.0','xgboost':'3.4.1'}
def get_data(part,metadata=False):
    require(part in ("train", "validation"), "Development-only: holdout reads prohibited.")
    # Files checked against the reviewed Stage 1 checkpoint before reading.
    files=load(S1/'02_export'/'_COMPLETE.json')['files']
    fname=f'{part}.csv'
    require(sha256(DATA/fname)==files[fname],f'Data changed: {part}')
    d=pd.read_csv(DATA/fname,dtype={'type':'string','amount':'float64','isFraud':'int64'},float_precision='round_trip')
    require(d.columns.tolist()==INPUTS+['isFraud'] and d.notna().all().all() and d.type.isin(['TRANSFER','CASH_OUT']).all()
        and np.isfinite(d.amount).all() and d.amount.ge(0).all() and d.isFraud.isin([0,1]).all(),f'Invalid data: {part}')
    require((len(d),int(d.isFraud.sum()))==COUNTS[part],f'Counts changed: {part}')
    X=d[INPUTS].copy();y=d.isFraud.to_numpy(dtype=np.int8)
    if not metadata:return X,y
    mf=f'{part}_metadata.csv'
    require(sha256(DATA/mf)==files[mf],f'Metadata changed: {part}')
    m=pd.read_csv(DATA/mf,dtype={'source_row_id':'int64','step':'int64'})
    require(m.columns.tolist()==['source_row_id','step'] and len(m)==len(y) and m.source_row_id.is_monotonic_increasing and m.source_row_id.is_unique
        and m.step.between(*SPLITS[part]).all(),f'Metadata invalid: {part}')
    return X,y,m

def make_model(name,y):
    # Explicit feature allowlist; a pipeline fitted only on training data.
    amount=Pipeline([('log1p',FunctionTransformer(np.log1p,validate=False)),('scale',StandardScaler())]) if name=='B1_logistic' else 'passthrough'
    pre=ColumnTransformer([('type',OneHotEncoder(handle_unknown='error',sparse_output=False),['type']),('amount',amount,['amount'])],remainder='drop')
    constructors={'B0_dummy':DummyClassifier,'B1_logistic':LogisticRegression,'B2_tree':DecisionTreeClassifier,'B3_forest':RandomForestClassifier,'B4_xgboost':None}
    if name=="B4_xgboost":
        from xgboost import XGBClassifier
        constructors[name]=XGBClassifier
    params=dict(MODELS[name])
    if name=='B4_xgboost':params['scale_pos_weight']=float((y==0).sum()/(y==1).sum())
    return Pipeline([('preprocess',pre),('model',constructors[name](**params))]),params

def scores(model,X):
    require(X.columns.tolist()==INPUTS,'Predictor schema changed.')
    require(list(model.classes_)==[0,1],'Unexpected model class ordering.')
    s=model.predict_proba(X)[:,1].astype(float)
    require(np.isfinite(s).all() and ((s>=0)&(s<=1)).all(),'Invalid model scores.')
    return s

def threshold(y,s):
    p,r,t=precision_recall_curve(y,s)
    f=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros(len(t)),where=(p[:-1]+r[:-1])>0)
    require(len(t)>0,'No score thresholds.')
    # t is ascending; highest threshold in exact F1 tie.
    i=np.flatnonzero(f==f.max())[-1]
    return float(t[i])

def measures(y,s,t):
    pred=(s>=t).astype(np.int8)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return {'n':len(y),'fraud':int(y.sum()),'prevalence':float(y.mean()),'average_precision':float(average_precision_score(y,s)),
        'roc_auc':float(roc_auc_score(y,s)),'threshold':float(t),'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),
        'mcc':float(matthews_corrcoef(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'tn':tn,'fp':fp,'fn':fn,'tp':tp,'alert_rate':float(pred.mean())}

def dev():
    global _DEV
    if _DEV is None:
        _DEV=(*get_data('train'),*get_data('validation',metadata=True))
    return _DEV

def train_model(name,out):
    import time,warnings
    Xtr,ytr,Xv,yv,mv=dev()
    model,params=make_model(name,ytr)
    tick=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(Xtr,ytr)
    fit_sec=time.perf_counter()-tick
    # Optimizer non-convergence is not a successful baseline.
    from sklearn.exceptions import ConvergenceWarning
    require(not any(issubclass(w.category,ConvergenceWarning) for w in caught),f'{name} did not converge. Resolve before continuing.')
    s=scores(model,Xv);t=threshold(yv,s)
    metric=measures(yv,s,t)
    metric.update(model=name,partition='validation',params=params,fit_seconds=fit_sec,warnings=[str(w.message) for w in caught])
    joblib.dump(model,out/'model.joblib',compress=3)
    pd.DataFrame({'source_row_id':mv.source_row_id,'step':mv.step,'y_true':yv,'score':s,'prediction':(s>=t).astype(np.int8)}).to_csv(out/'validation_scores.csv',index=False)
    dump(out/'validation_metrics.json',metric)

def freeze(out):
    # Same validation-only selection and score threshold as original cell 31.
    rows=[]
    for name in MODELS:
        m=load(RUN/name/'validation_metrics.json')
        require(m['partition']=='validation' and m['model']==name and (m['n'],m['fraud'])==COUNTS['validation'],'Invalid validation record.')
        rows.append({k:v for k,v in m.items() if k not in ['params','warnings']})
    table=pd.DataFrame(rows).sort_values(['average_precision','model'],ascending=[False,True])
    table.to_csv(out/'validation_comparison.csv',index=False)
    frozen={'champion':str(table.iloc[0].model),'criterion':PROTOCOL['selection'],'threshold_rule':PROTOCOL['threshold'],
        'models':{n:{'threshold':float(table.loc[table.model.eq(n),'threshold'].iloc[0]),'model_sha256':sha256(RUN/n/'model.joblib'),
                     'checkpoint_sha256':sha256(RUN/n/'_COMPLETE.json')} for n in MODELS},
        'protocol_sha256':PROTOCOL_HASH,'stage1_reproduction_validation_sha256':VALIDATION_HASH,
        'status':'Reproduction freeze on validation only. No holdout authorisation.'}
    dump(out/'freeze.json',frozen)


def main():
    global S1,DATA,RUN,PROTOCOL,PROTOCOL_HASH,VALIDATION_HASH,_DEV
    import xgboost
    env={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__,'xgboost':xgboost.__version__}
    require(env==REFERENCE_ENV,f'Environment differs from original modelling environment. Actual: {env}; expected: {REFERENCE_ENV}')
    raw,root=cli(__doc__)
    S1=root/'stage1'
    DATA=S1/'02_export'
    validation=root/'stage1_reproduction_validation.json'
    v=load(validation)
    VALIDATION_HASH=sha256(validation)
    require(v['status']=='PASS' and v['source_sha256']==EXPECTED_HASH and v['partition_record_sha256']==RECORD_HASHES and v['partition_fingerprints_matched']==4,'Stage 1 reproduction not verified.')
    require(sha256(S1/'03_validate'/'partition_validation.json')==v['reproduced_validation_sha256'],'Stage 1 reproduction validation changed.')
    parent=root/'stage0'
    parent_engine=stage0_audit.make_engine(parent)
    require(all(parent_engine.verified(n) for n in stage0_audit.NAMES),'Stage 0 reproduction failed integrity check.')
    plan={'revision':'stage1_v1_0','splits':{k:list(v) for k,v in SPLITS.items()},'population':stage1_split.KEEP,'predictors':INPUTS,'target':'isFraud','metadata_only':stage1_split.META_COLUMNS,'status':'Historical plan reproduction; no new approval','stress_test':'Audit-informed late period; not external validation.'}
    context={'revision':'stage1_v1_0_reproduction','source_sha256':EXPECTED_HASH,'stage0_marker_sha256':sha256(parent/'06_summary'/'_COMPLETE.json'),'plan':plan,'environment':environment(),'code_sha256':{p.name:sha256(p) for p in [Path(stage1_split.__file__),Path(config.__file__),Path(checkpoints.__file__)]}}
    engine1=Checkpoints(S1,context,stage1_split.FILES,stage1_split.DEPS)
    # Verify private partition bytes by hash, never parse or score holdout rows.
    require(all(engine1.verified(n) for n in stage1_split.NAMES),'Stage 1 reproduction checkpoint integrity failed.')
    parent_marker=sha256(S1/'04_summary'/'_COMPLETE.json')
    PROTOCOL={'revision':'stage2_v1_0_development_reproduction','source_sha256':EXPECTED_HASH,'stage1_reproduction_validation_sha256':VALIDATION_HASH,
        'stage1_summary_marker_sha256':parent_marker,'predictors':INPUTS,'target':'isFraud','population':['TRANSFER','CASH_OUT'],'models':MODELS,
        'preprocessing':'Train-only one-hot type; log1p amount + standard scaling for logistic; raw amount for other models.',
        'weighting':'Balanced class weights for B1–B3; training negative/positive ratio for B4; B0 unweighted.',
        'selection':'Highest validation average precision; ties ascending model ID.',
        'threshold':'Max validation F1 over unique score thresholds; ties highest threshold. Score >= threshold predicts fraud.',
        'holdout_policy':'No holdout parsing or scoring in development reproduction.','seed':SEED}
    PROTOCOL_HASH=hashlib.sha256(json.dumps(PROTOCOL,sort_keys=True).encode()).hexdigest()
    RUN=root/'stage2_development'
    ctx={'protocol':PROTOCOL,'protocol_sha256':PROTOCOL_HASH,'environment':env,'code_sha256':{p.name:sha256(p) for p in [Path(__file__),Path(config.__file__),Path(checkpoints.__file__)]}}
    require(not (RUN/'_HOLDOUT_STARTED.json').exists(),'Holdout already started; no development retraining.')
    _DEV=None
    engine=Checkpoints(RUN,ctx,FILES,DEPS)
    for n in MODELS:
        engine.run(n,lambda out,n=n:train_model(n,out))
    engine.run('06_freeze',freeze)
    require(all(engine.verified(n) for n in NAMES) and sha256(raw)==EXPECTED_HASH and sha256(validation)==VALIDATION_HASH and sha256(S1/'04_summary'/'_COMPLETE.json')==parent_marker and all(engine1.verified(n) for n in stage1_split.NAMES),'Final integrity verification failed.')
    engine.status()
    print(pd.read_csv(RUN/'06_freeze'/'validation_comparison.csv')[['model','average_precision','roc_auc','threshold','precision','recall','f1']].to_string(index=False))
    print('Reproduction champion:',load(RUN/'06_freeze'/'freeze.json')['champion'])
    print('STOP: independent reference comparison required; no holdout scoring.')

if __name__=='__main__':
    main()
