"""Stage 1: reproduce approved chronological splits from original cells 14-18. Exports contain row-level data: keep all generated files private."""
from pathlib import Path
from itertools import zip_longest
import hashlib
import pandas as pd
import numpy as np
from .config import cli, sha256, load, dump, require, environment, SPLITS, COUNTS, RECORD_HASHES, EXPECTED_HASH, FEATURE_POLICY
from .checkpoints import Checkpoints
from . import stage0_audit

KEEP=['TRANSFER','CASH_OUT']
ALL_TYPES=['CASH_IN','CASH_OUT','DEBIT','PAYMENT','TRANSFER']
MODEL_COLUMNS=['type','amount','isFraud']
META_COLUMNS=['source_row_id','step']
CHUNK=250_000
FILES={
 '01_profile':{'split_plan.json','partition_distribution.csv','filtered_by_step.csv','population_by_type.csv','profile.json'},
 '02_export':{f'{n}{s}' for n in SPLITS for s in ['.csv','_metadata.csv']},
 '03_validate':{'partition_validation.json','verified_distribution.csv'},
 '04_summary':{'stage1_summary.json','stage1_report.md'}
}
DEPS={'01_profile':(), '02_export':('01_profile',), '03_validate':('01_profile','02_export'), '04_summary':('01_profile','02_export','03_validate')}
NAMES=list(FILES)

def source_chunks():
    offset=0; previous=0
    for d in pd.read_csv(RAW,usecols=['step','type','amount','isFraud'],dtype={'step':'int64','type':'string','amount':'float64','isFraud':'int64'},chunksize=CHUNK,float_precision='round_trip'):
        require(d.notna().all().all(),'Missing input values.')
        require(d['step'].between(1,AUDIT['step_max']).all() and d['step'].is_monotonic_increasing and int(d.step.iloc[0])>=previous,'Invalid step ordering.')
        require(d['type'].isin(ALL_TYPES).all() and d.isFraud.isin([0,1]).all(),'Invalid type or target.')
        require(np.isfinite(d.amount).all() and d.amount.ge(0).all(),'Invalid amount.')
        previous=int(d.step.iloc[-1])
        d['source_row_id']=np.arange(offset,offset+len(d),dtype=np.int64)
        offset+=len(d)
        yield d
    require(offset==AUDIT['rows'],'Raw row count mismatch.')

def profile(out):
    # Count by simulation step and class, including excluded categories.
    maxstep=AUDIT['step_max']
    all_counts=np.zeros((maxstep+1,2),dtype=np.int64)
    kept_counts=all_counts.copy()
    type_counts={t:[0,0] for t in ALL_TYPES}
    zeros=0
    def accumulate(arr,d):
        for label in [0,1]:
            a=d.loc[d.isFraud.eq(label),'step'].to_numpy()
            arr[:,label]+=np.bincount(a,minlength=maxstep+1)
    for d in source_chunks():
        accumulate(all_counts,d)
        for (t,y),num in d.groupby(['type','isFraud']).size().items(): type_counts[str(t)][int(y)]+=int(num)
        k=d[d.type.isin(KEEP)]
        accumulate(kept_counts,k)
        zeros+=int(k.amount.eq(0).sum())
    require(int(all_counts.sum())==AUDIT['rows'] and int(all_counts[:,1].sum())==AUDIT['fraud'],'Raw totals mismatch.')
    require(int(kept_counts[:,1].sum())==AUDIT['fraud'] and zeros==16,'Filtered population lost fraud or zero-amount rows.')
    ref=pd.read_csv(PARENT/'03_distribution'/'fraud_by_type.csv').set_index('type')
    require(all(sum(type_counts[t])==int(ref.loc[t,'total']) and type_counts[t][1]==int(ref.loc[t,'fraud']) for t in ALL_TYPES),'Type counts disagree with Stage 0.')
    by_step=pd.DataFrame({'step':range(1,maxstep+1),'legitimate':kept_counts[1:,0],'fraud':kept_counts[1:,1],'all_transactions':all_counts[1:].sum(axis=1)})
    by_step['total']=by_step.legitimate+by_step.fraud
    by_step['fraud_rate_pct']=100*by_step.fraud/by_step.total.replace(0,np.nan)
    by_step.to_csv(out/'filtered_by_step.csv',index=False)
    rows=[]
    for name,(lo,hi) in SPLITS.items():
        l,f=map(int,kept_counts[lo:hi+1].sum(axis=0))
        n=l+f
        require(l>0 and f>0,f'{name} lacks one class. Stop for review.')
        rows.append({'partition':name,'step_start':lo,'step_end':hi,'hours':hi-lo+1,'total':n,'legitimate':l,'fraud':f,'fraud_rate_pct':100*f/n})
    table=pd.DataFrame(rows)
    require(int(table.total.sum())==int(kept_counts.sum()) and int(table.fraud.sum())==AUDIT['fraud'],'Partition counts fail reconciliation.')
    table.to_csv(out/'partition_distribution.csv',index=False)
    pd.DataFrame([{'type':t,'legitimate':l,'fraud':f,'total':l+f,'retained':t in KEEP} for t,(l,f) in type_counts.items()]).to_csv(out/'population_by_type.csv',index=False)
    dump(out/'split_plan.json',PLAN)
    dump(out/'profile.json',{'raw_rows':AUDIT['rows'],'retained_rows':int(kept_counts.sum()),'excluded_rows':int(all_counts.sum()-kept_counts.sum()),'retained_fraud':int(kept_counts[:,1].sum()),'retained_zero_amounts':zeros,'all_partitions_have_both_classes':True})
    require(sha256(RAW)==SOURCE_HASH,'Raw source changed during profiling.')

def export(out):
    for name in SPLITS:
        pd.DataFrame(columns=MODEL_COLUMNS).to_csv(out/f'{name}.csv',index=False)
        pd.DataFrame(columns=META_COLUMNS).to_csv(out/f'{name}_metadata.csv',index=False)
    for d in source_chunks():
        d=d[d.type.isin(KEEP)]
        for name,(lo,hi) in SPLITS.items():
            p=d.loc[d.step.between(lo,hi)]
            if p.empty: continue
            p[MODEL_COLUMNS].to_csv(out/f'{name}.csv',mode='a',header=False,index=False)
            p[META_COLUMNS].to_csv(out/f'{name}_metadata.csv',mode='a',header=False,index=False)
    require(sha256(RAW)==SOURCE_HASH,'Raw source changed during export.')

def validate(out):
    expected=pd.read_csv(RUN/'01_profile'/'partition_distribution.csv').set_index('partition')
    step_ref=pd.read_csv(RUN/'01_profile'/'filtered_by_step.csv').set_index('step')
    results=[]; prev_global=-1; all_zero=0
    type_counts={t:[0,0] for t in KEEP}
    for name,(lo,hi) in SPLITS.items():
        data=RUN/'02_export'/f'{name}.csv'
        meta=RUN/'02_export'/f'{name}_metadata.csv'
        require(pd.read_csv(data,nrows=0).columns.tolist()==MODEL_COLUMNS,f'Invalid modelling schema: {name}')
        require(pd.read_csv(meta,nrows=0).columns.tolist()==META_COLUMNS,f'Invalid provenance schema: {name}')
        xiter=pd.read_csv(data,chunksize=CHUNK,dtype={'type':'string','amount':'float64','isFraud':'int64'},float_precision='round_trip')
        miter=pd.read_csv(meta,chunksize=CHUNK,dtype={'source_row_id':'int64','step':'int64'})
        n=f=z=0; first=None; last=None; previous_step=lo
        counts=np.zeros((AUDIT['step_max']+1,2),dtype=np.int64)
        for x,m in zip_longest(xiter,miter):
            require(x is not None and m is not None and len(x)==len(m),f'Row alignment failure: {name}')
            if x.empty: continue
            require(x.notna().all().all() and m.notna().all().all(),f'Missing output: {name}')
            require(x.type.isin(KEEP).all() and x.isFraud.isin([0,1]).all() and np.isfinite(x.amount).all() and x.amount.ge(0).all(),f'Invalid features or labels: {name}')
            ids=m.source_row_id.to_numpy()
            require(ids[0]>prev_global and (np.diff(ids)>0).all() and ids[-1]<AUDIT['rows'],f'Overlapping or invalid source row IDs: {name}')
            prev_global=int(ids[-1])
            require(m.step.between(lo,hi).all() and m.step.is_monotonic_increasing and int(m.step.iloc[0])>=previous_step,f'Invalid time order: {name}')
            previous_step=int(m.step.iloc[-1])
            if first is None: first=int(ids[0])
            last=int(ids[-1])
            for label in [0,1]:
                counts[:,label]+=np.bincount(m.step.to_numpy()[x.isFraud.to_numpy()==label],minlength=AUDIT['step_max']+1)
            for (t,y),num in x.groupby(['type','isFraud']).size().items(): type_counts[str(t)][int(y)]+=int(num)
            n+=len(x); f+=int(x.isFraud.sum()); z+=int(x.amount.eq(0).sum())
        r=expected.loc[name]
        require(n==int(r.total) and f==int(r.fraud) and n-f==int(r.legitimate) and 0<f<n,f'Counts do not reconcile: {name}')
        require(np.array_equal(counts[lo:hi+1,0],step_ref.loc[lo:hi,'legitimate'].to_numpy()) and np.array_equal(counts[lo:hi+1,1],step_ref.loc[lo:hi,'fraud'].to_numpy()),f'Per-step class mismatch: {name}')
        all_zero+=z
        results.append({'partition':name,'step_start':lo,'step_end':hi,'total':n,'legitimate':n-f,'fraud':f,
                        'fraud_rate_pct':100*f/n,'zero_amounts':z,'first_source_row_id':first,'last_source_row_id':last})
    table=pd.DataFrame(results)
    pop=pd.read_csv(RUN/'01_profile'/'population_by_type.csv').set_index('type')
    require(all(type_counts[t]==[int(pop.loc[t,'legitimate']),int(pop.loc[t,'fraud'])] for t in KEEP),'Exported type counts differ.')
    require(int(table.total.sum())==load(RUN/'01_profile'/'profile.json')['retained_rows'] and int(table.fraud.sum())==AUDIT['fraud'] and all_zero==16,'Export totals do not reconcile.')
    # Independent streaming comparison to the source, including the exact positional row IDs.
    def digest_rows(h,df):
        # pandas CSV serialisation gives one deterministic record per line.
        h.update(df.to_csv(index=False,header=False,lineterminator='\n').encode('utf-8'))
    expected_hashes={n:hashlib.sha256() for n in SPLITS}
    actual_hashes={n:hashlib.sha256() for n in SPLITS}
    combined=MODEL_COLUMNS+META_COLUMNS
    for d in source_chunks():
        d=d[d.type.isin(KEEP)]
        for name,(lo,hi) in SPLITS.items():
            part=d.loc[d.step.between(lo,hi),combined]
            if not part.empty: digest_rows(expected_hashes[name],part)
    for name in SPLITS:
        xiter=pd.read_csv(RUN/'02_export'/f'{name}.csv',chunksize=CHUNK,dtype={'type':'string','amount':'float64','isFraud':'int64'},float_precision='round_trip')
        miter=pd.read_csv(RUN/'02_export'/f'{name}_metadata.csv',chunksize=CHUNK,dtype={'source_row_id':'int64','step':'int64'})
        for x,m in zip_longest(xiter,miter):
            require(x is not None and m is not None and len(x)==len(m),'Source comparison alignment failed.')
            digest_rows(actual_hashes[name],pd.concat([x.reset_index(drop=True),m.reset_index(drop=True)],axis=1)[combined])
        require(expected_hashes[name].hexdigest()==actual_hashes[name].hexdigest(), f'Exact parsed row content/ordering comparison failed: {name}')
    require(sha256(RAW)==SOURCE_HASH,'Raw source changed during validation.')
    require({n:h.hexdigest() for n,h in actual_hashes.items()} == RECORD_HASHES, 'Published reference partition record hashes differ')
    require({p['partition']:(p['total'],p['fraud']) for p in results} == COUNTS, 'Published reference partition totals differ')
    table.to_csv(out/'verified_distribution.csv',index=False)
    dump(out/'partition_validation.json',{'schema_allowlist_passed':True,'chronological_order_passed':True,'disjoint_source_row_ids':True,
        'per_step_class_counts_match':True,'exact_parsed_row_content_match':True,'partition_record_sha256':{n:h.hexdigest() for n,h in actual_hashes.items()},
        'row_counts_match':True,'all_frauds_retained':True,'all_zero_amounts_retained':True,'both_classes_each_partition':True,
        'source_unchanged':True,'no_encoding_scaling_resampling_or_model_training':True,'partitions':results})

def summary(out):
    validation=load(RUN/'03_validate'/'partition_validation.json')
    profile=load(RUN/'01_profile'/'profile.json')
    result={'revision':'stage1_v1_0','run_kind':'reproduction','source_sha256':SOURCE_HASH,'plan':PLAN,'profile':profile,'validation':validation,'stage1_review_status':'Reproduction output; no new modelling approval.', 'model_input_policy':{'X':['type','amount'],'y':'isFraud','metadata_excluded':META_COLUMNS}}
    dump(out/'stage1_summary.json',result)
    lines=['# Stage 1 reproduction — chronological partitioning','','No model fitted. Row-level exports are private.','','| Partition | Steps | Rows | Fraud |','|---|---|---:|---:|']
    for p in validation['partitions']:
        lines.append(f"| {p['partition']} | {p['step_start']}–{p['step_end']} | {p['total']:,} | {p['fraud']:,} |")
    (out/'stage1_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    global RAW,RUN,PARENT,SOURCE_HASH,AUDIT,PLAN
    from . import config, checkpoints
    RAW,root=cli(__doc__)
    SOURCE_HASH=EXPECTED_HASH
    PARENT=root/'stage0'
    parent=stage0_audit.make_engine(PARENT)
    require(all(parent.verified(n) for n in stage0_audit.NAMES),'Run and verify Stage 0 reproduction first')
    AUDIT=load(PARENT/'06_summary'/'audit_summary.json')
    require(AUDIT['sha256']==SOURCE_HASH and AUDIT['feature_policy']==FEATURE_POLICY and AUDIT['rows']==6362620 and AUDIT['fraud']==8213 and AUDIT['step_max']==743 and AUDIT['zero_amount_diagnostics']['total']==16 and AUDIT['zero_amount_diagnostics']['fraudulent']==16,'Unexpected reproduced audit profile')
    PLAN={'revision':'stage1_v1_0','splits':{k:list(v) for k,v in SPLITS.items()},'population':KEEP,'predictors':['type','amount'],'target':'isFraud','metadata_only':META_COLUMNS,'status':'Historical plan reproduction; no new approval','stress_test':'Audit-informed late period; not external validation.'}
    RUN=root/'stage1'
    parent_hash=sha256(PARENT/'06_summary'/'_COMPLETE.json')
    context={'revision':'stage1_v1_0_reproduction','source_sha256':SOURCE_HASH,'stage0_marker_sha256':parent_hash,'plan':PLAN,'environment':environment(),'code_sha256':{p.name:sha256(p) for p in [Path(__file__),Path(config.__file__),Path(checkpoints.__file__)]}}
    engine=Checkpoints(RUN,context,FILES,DEPS)
    for name,fn in zip(NAMES,[profile,export,validate,summary]):
        engine.run(name,fn)
    require(sha256(RAW)==SOURCE_HASH and sha256(PARENT/'06_summary'/'_COMPLETE.json')==parent_hash and all(parent.verified(n) for n in stage0_audit.NAMES) and all(engine.verified(n) for n in NAMES),'Final reproduction verification failed')
    engine.status()
    print('PASS: All four published partition record hashes match.')

if __name__=='__main__':
    main()
