"""Historical holdout reproduction only; never select, fit, or adjust a model.
Derived from source cells 34, 37. Requires an explicit bound reproduction approval.
"""
from pathlib import Path
import json
import platform
import os
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import sklearn
import joblib
from .config import cli, sha256, load, dump, require, EXPECTED_HASH, COUNTS, SPLITS, RECORD_HASHES
from .checkpoints import Checkpoints
from .stage2_development import scores, measures, MODELS, INPUTS, REFERENCE_ENV
from . import stage2_development, stage1_split, config, checkpoints

AUTHORISED=False
PREREG={'champion':'B4_xgboost','frozen_threshold':0.9889674782752991,
        'bootstrap':{'metric':'average_precision','replications':1000,'confidence_level':0.95,'seed':42,'resampling_unit':'simulation_hour','interval_method':'percentile','limitation':'Approximate interval; hourly resampling may not capture longer temporal dependencies.'},
        'sensitivity':{'exclusion':'amount == 10000000','retraining':False,'threshold_adjustment':False}}
prereg=PREREG
FILES={n:{'metrics.csv',*[f'{m}_scores.csv' for m in MODELS]} for n in ['07_test','08_stress']}
FILES['10_supplement']={'10m_sensitivity_results.csv','ap_bootstrap_confidence_intervals.csv','supplemental_review.json'}
FILES['06_diagnostic']={'exact_10m_diagnostic.csv'}
DEPS={'06_diagnostic':(), '07_test':('06_diagnostic',), '08_stress':('06_diagnostic',), '10_supplement':('07_test','08_stress')}

def get_data(part,metadata=False):
    verify_holdout_binding()
    require(part in ("test","stress_test"), "Holdout data loader restricted to test and stress test.")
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

def eval_holdout(part,out):
    verify_holdout_binding()
    X,y,meta=get_data(part,metadata=True)
    rows=[]
    for name,entry in frozen['models'].items():
        p=DEV_RUN/name/'model.joblib'
        require(sha256(p)==entry['model_sha256'] and sha256(DEV_RUN/name/'_COMPLETE.json')==entry['checkpoint_sha256'],'Frozen model changed.')
        model=joblib.load(p)
        s=scores(model,X);t=entry['threshold']
        metric=measures(y,s,t)
        metric.update(model=name,partition=part,validation_champion=(name==frozen['champion']))
        rows.append(metric)
        pd.DataFrame({'source_row_id':meta.source_row_id,'step':meta.step,'y_true':y,'score':s,
                      'prediction':(s>=t).astype(np.int8)}).to_csv(out/f'{name}_scores.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)

def hourly_bootstrap_ap(y,score,step,lo,hi):
    # Each resample draws complete simulation hours with replacement.
    # Keep tied scores together, using weighted non-interpolated AP.
    rng=np.random.default_rng(prereg['bootstrap']['seed'])
    y=np.asarray(y,dtype=np.int64);score=np.asarray(score,dtype=float)
    step=np.asarray(step,dtype=np.int64)
    hours=hi-lo+1
    require(len(y)==len(score)==len(step) and np.all((step>=lo)&(step<=hi)),'Bootstrap alignment failed.')
    _,group=np.unique(-score,return_inverse=True)
    n_group=int(group.max())+1
    hour_index=step-lo
    estimates=[]
    for _ in range(prereg['bootstrap']['replications']):
        multiplicities=rng.multinomial(hours,np.full(hours,1/hours))
        weights=multiplicities[hour_index]
        positive=np.bincount(group,weights=weights*y,minlength=n_group)
        total=np.bincount(group,weights=weights,minlength=n_group)
        n_positive=positive.sum()
        if n_positive==0 or n_positive==total.sum():continue
        cp=np.cumsum(positive);ct=np.cumsum(total)
        precision=np.divide(cp,ct,out=np.zeros_like(cp),where=ct>0)
        estimates.append(float(np.dot(precision,positive)/n_positive))
    # Record valid count rather than concealing degenerate resamples.
    require(len(estimates)>=950,'Under 950 valid bootstrap replications; report limitation, do not change method post hoc.')
    return {'ci_lower':float(np.percentile(estimates,2.5)),
            'ci_upper':float(np.percentile(estimates,97.5)),
            'valid_replications':len(estimates),'requested_replications':1000,
            'resampling_unit':'simulation_hour'}

def supplemental_analysis(out):
    verify_holdout_binding()
    results=[];intervals=[]
    for part,checkpoint_name in [('test','07_test'),('stress_test','08_stress')]:
        X,y,meta=get_data(part,metadata=True)
        pred=pd.read_csv(RUN/checkpoint_name/f'{champion}_scores.csv',float_precision='round_trip')
        require(np.array_equal(pred.source_row_id,meta.source_row_id) and np.array_equal(pred.step,meta.step) and np.array_equal(pred.y_true,y),'Saved prediction alignment failed.')
        s=pred.score.to_numpy(dtype=float)
        require(np.isfinite(s).all() and ((s>=0)&(s<=1)).all(),'Saved scores invalid.')
        require(np.array_equal(pred.prediction,(s>=frozen_threshold).astype(np.int8)),'Frozen threshold mismatch.')
        exact=X.amount.eq(10_000_000).to_numpy()
        for label,mask in [('full_population',np.ones(len(y),dtype=bool)),('excluding_exact_10M',~exact)]:
            row={'partition':part,'analysis':label,'model':champion,'excluded_transactions':int((~mask).sum()),
                 'excluded_fraud':int(y[~mask].sum()),'excluded_legitimate':int((~mask).sum()-y[~mask].sum()),
                 'n':int(mask.sum()),'fraud':int(y[mask].sum()),'threshold':frozen_threshold}
            if len(np.unique(y[mask]))==2:
                row.update(measures(y[mask],s[mask],frozen_threshold));row['status']='defined'
            else:row['status']='undefined: absent class'
            results.append(row)
        # Check full result against original holdout metrics, never rescore/refit.
        full=results[-2]
        ref=pd.read_csv(RUN/checkpoint_name/'metrics.csv').set_index('model').loc[champion]
        require(all(np.isclose(full[k],ref[k],rtol=1e-10,atol=1e-12) for k in ['average_precision','roc_auc','f1','precision','recall','mcc','tn','fp','fn','tp']),'Full-population metrics disagree with frozen evaluation.')
        ci=hourly_bootstrap_ap(y,s,meta.step.to_numpy(),*SPLITS[part])
        intervals.append({'partition':part,'model':champion,'average_precision':full['average_precision'],**ci})
    pd.DataFrame(results).to_csv(out/'10m_sensitivity_results.csv',index=False)
    pd.DataFrame(intervals).to_csv(out/'ap_bootstrap_confidence_intervals.csv',index=False)
    dump(out/'supplemental_review.json',{'reproduction_authorisation_sha256':sha256(AUTHORISATION),'champion':champion,
         'threshold':frozen_threshold,'model_retrained':False,'threshold_changed':False,
         'bootstrap_limitation':prereg['bootstrap']['limitation']})

def development_diagnostic(out):
    verify_holdout_binding()
    rows=[]
    stage2_development.S1=S1
    stage2_development.DATA=DATA
    for part,expected in [('train',(72,72)),('validation',(2852,12))]:
        X,y=stage2_development.get_data(part)
        mask=X.amount.eq(10_000_000).to_numpy()
        require((int(mask.sum()),int(y[mask].sum()))==expected,'Original exact-10M diagnostic differs.')
        for label,selected in [('exact_10M',mask),('other_amounts',~mask)]:
            total=int(selected.sum()); fraud=int(y[selected].sum())
            rows.append({'partition':part,'group':label,'transactions':total,'fraud':fraud,'legitimate':total-fraud,
                         'fraud_rate_pct':100*fraud/total if total else None,'share_of_all_fraud_pct':100*fraud/y.sum()})
    pd.DataFrame(rows).to_csv(out/'exact_10m_diagnostic.csv',index=False)


def verify_holdout_binding():
    require(AUTHORISED,'Holdout reproduction not authorised.')
    require(sha256(AUTHORISATION)==AUTH_HASH and sha256(EQUIVALENCE)==EQ_HASH and sha256(FREEZE)==FREEZE_HASH,
            'Reproduction approval, comparison or freeze changed.')
    require(load(STARTED)==BINDING,'Holdout start record changed.')
    require(DEV_ENGINE.verified('06_freeze'),'Development freeze invalid.')
    require(sha256(S1/'03_validate'/'partition_validation.json')==STAGE1_HASH,'Partition validation changed.')

def main():
    global S1,DATA,RUN,DEV_RUN,AUTHORISATION,EQUIVALENCE,FREEZE,AUTH_HASH,EQ_HASH,FREEZE_HASH,STAGE1_HASH,STARTED,BINDING,DEV_ENGINE,AUTHORISED,frozen,champion,frozen_threshold
    import xgboost
    env={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__,'xgboost':xgboost.__version__}
    require(env==REFERENCE_ENV,'Restore original modelling environment before holdout reproduction.')
    raw,root=cli(__doc__)
    S1=root/'stage1'; DATA=S1/'02_export'; DEV_RUN=root/'stage2_development'; RUN=root/'stage2_holdouts'
    EQUIVALENCE=root/'stage2_development_equivalence'/'equivalence_review.json'
    FREEZE=DEV_RUN/'06_freeze'/'freeze.json'
    AUTHORISATION=root/'stage2_holdout_reproduction_authorisation.json'
    require(AUTHORISATION.is_file(),'Explicit reproduction authorisation missing.')
    EQ_HASH=sha256(EQUIVALENCE); FREEZE_HASH=sha256(FREEZE); AUTH_HASH=sha256(AUTHORISATION)
    eq=load(EQUIVALENCE); frozen=load(FREEZE)
    require(eq['status']=='PASS' and eq['source_sha256']==EXPECTED_HASH and eq['models_passed']==5 and eq['champion_match'] is True and eq['decision_mismatches']==0 and eq['scores_outside_tolerance']==0 and eq['reproduced_freeze_sha256']==FREEZE_HASH,'Development equivalence failed.')
    require(eq['validation_predictions_compared']==1805905 and eq['score_absolute_tolerance']==1e-12 and eq['metric_absolute_tolerance']==1e-12 and eq['threshold_absolute_tolerance']==1e-12,'Unexpected comparison scope or tolerance.')
    require(frozen['champion']==PREREG['champion'] and frozen['models'][frozen['champion']]['threshold']==PREREG['frozen_threshold'],'Unexpected freeze decision.')
    require(set(frozen['models'])==set(MODELS),'Unexpected frozen inventory.')
    champion=frozen['champion']; frozen_threshold=PREREG['frozen_threshold']
    vpath=root/'stage1_reproduction_validation.json'; v=load(vpath)
    require(v['status']=='PASS' and v['source_sha256']==EXPECTED_HASH and v['partition_record_sha256']==RECORD_HASHES,'Partition reproduction failed.')
    STAGE1_HASH=sha256(S1/'03_validate'/'partition_validation.json')
    require(STAGE1_HASH==v['reproduced_validation_sha256'],'Partition validation changed.')
    require(frozen['stage1_reproduction_validation_sha256']==sha256(vpath),'Freeze not bound to reproduced partitions.')
    # The approved stage1 marker binds all files, including metadata.
    ctx1=load(S1/'04_summary'/'_COMPLETE.json')['context']
    require(ctx1['source_sha256']==EXPECTED_HASH and ctx1['plan']['splits']=={k:list(x) for k,x in SPLITS.items()},'Unexpected partition context.')
    engine1=Checkpoints(S1,ctx1,stage1_split.FILES,stage1_split.DEPS)
    require(all(engine1.verified(n) for n in stage1_split.NAMES),'Partition checkpoints failed integrity verification.')
    ctx=load(DEV_RUN/'06_freeze'/'_COMPLETE.json')['context']
    require(ctx['environment']==env and ctx['protocol']['source_sha256']==EXPECTED_HASH and ctx['protocol']['stage1_reproduction_validation_sha256']==sha256(vpath) and ctx['protocol']['stage1_summary_marker_sha256']==sha256(S1/'04_summary'/'_COMPLETE.json'),'Development context differs.')
    require(ctx['code_sha256']=={p.name:sha256(p) for p in [Path(stage2_development.__file__),Path(config.__file__),Path(checkpoints.__file__)]},'Development code changed.')
    DEV_ENGINE=Checkpoints(DEV_RUN,ctx,stage2_development.FILES,stage2_development.DEPS)
    require(DEV_ENGINE.verified('06_freeze'),'Development checkpoints failed integrity verification.')
    expected={'purpose':'Historical holdout and supplement reproduction only; no new independent evaluation.',
              'source_sha256':EXPECTED_HASH,'equivalence_sha256':EQ_HASH,'freeze_sha256':FREEZE_HASH,
              'protocol':PREREG,'authorised':True}
    require(load(AUTHORISATION)==expected,'Authorisation differs from required binding.')
    STARTED=DEV_RUN/'_HOLDOUT_STARTED.json'
    BINDING={'authorisation_sha256':AUTH_HASH,'equivalence_sha256':EQ_HASH,'freeze_sha256':FREEZE_HASH,'stage1_validation_sha256':STAGE1_HASH}
    if STARTED.exists():
        require(load(STARTED)==BINDING,'Existing holdout start binding differs; do not change.')
    else:
        require(not any((RUN/n).exists() for n in FILES),'Holdout artifacts exist without binding.')
        # exclusive creation; do not overwrite a prior authorisation.
        with STARTED.open('x',encoding='utf-8') as f: json.dump(BINDING,f,indent=2)
    AUTHORISED=True
    verify_holdout_binding()
    context={'revision':'stage2_v1_0_holdout_reproduction','binding':BINDING,'environment':env,'code_sha256':{p.name:sha256(p) for p in [Path(__file__),Path(stage2_development.__file__),Path(config.__file__),Path(checkpoints.__file__)]}}
    engine=Checkpoints(RUN,context,FILES,DEPS)
    engine.run('06_diagnostic',development_diagnostic)
    engine.run('07_test',lambda out:eval_holdout('test',out))
    engine.run('08_stress',lambda out:eval_holdout('stress_test',out))
    engine.run('10_supplement',supplemental_analysis)
    verify_holdout_binding()
    require(all(engine.verified(n) for n in FILES) and all(engine1.verified(n) for n in stage1_split.NAMES) and sha256(raw)==EXPECTED_HASH,'Final integrity verification failed.')
    engine.status()
    for n in ['07_test','08_stress']:
        print(n); print(pd.read_csv(RUN/n/'metrics.csv')[['model','average_precision','precision','recall','f1','tn','fp','fn','tp']].to_string(index=False))
    print(pd.read_csv(RUN/'10_supplement'/'ap_bootstrap_confidence_intervals.csv').to_string(index=False))
    print('STOP: compare with historical evidence. No retraining, no threshold adjustment.')

if __name__=='__main__':
    main()
