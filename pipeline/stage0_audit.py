"""Stage 0: reproduce reviewed PaySim audit. Calculations from original cells 3-8, reviewed policy/zero diagnostic from cell 10. No new historical approval is created."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .config import cli, sha256, load as read_json, dump, require, environment, FEATURE_POLICY, EXPECTED_HASH
from .checkpoints import Checkpoints

COLUMNS = ['step','type','amount','nameOrig','oldbalanceOrg','newbalanceOrig','nameDest',
           'oldbalanceDest','newbalanceDest','isFraud','isFlaggedFraud']
BALANCES = ['oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest']
TYPES = ['CASH_IN','CASH_OUT','DEBIT','PAYMENT','TRANSFER']
EXPECTED = {'CASH_IN':1399284,'CASH_OUT':2237500,'DEBIT':41432,'PAYMENT':2151495,'TRANSFER':532909}
NAMES = ['01_integrity','02_duplicates_ids','03_distribution','04_flag_rule','05_balance','06_summary']
EXPECTED_FILES = {
    '01_integrity': {'integrity.json'},
    '02_duplicates_ids': {'duplicates_ids.json'},
    '03_distribution': {'fraud_by_type.csv','fraud_by_step.csv','distribution.json','temporal_profile.png'},
    '04_flag_rule': {'flag_rule.json','flag_rule_comparison.csv'},
    '05_balance': {'balance_diagnostics.csv','origin_balance_inconsistency.csv','balance.json','balance_diagnostics.png'},
    '06_summary': {'audit_summary.json','audit_report.md','zero_amount_distribution.csv'},
}
DEPENDENCIES = {
    '01_integrity': (),
    '02_duplicates_ids': ('01_integrity',),
    '03_distribution': ('01_integrity',),
    '04_flag_rule': ('01_integrity',),
    '05_balance': ('01_integrity',),
    '06_summary': tuple(NAMES[:-1]),
}
_DF = None


def frame():
    global _DF
    if _DF is None:
        print('Reading raw CSV into runtime memory...')
        header = pd.read_csv(RAW,nrows=0).columns.tolist()
        if len(header)!=len(COLUMNS) or set(header)!=set(COLUMNS):
            raise ValueError(f'Unexpected CSV columns: {header}')
        d = pd.read_csv(RAW, dtype={'nameOrig':'category','nameDest':'category','type':'category'}, low_memory=False)[COLUMNS]
        if d.empty: raise ValueError('Empty CSV.')
        for c in ['step','amount',*BALANCES,'isFraud','isFlaggedFraud']:
            d[c] = pd.to_numeric(d[c],errors='raise')
        if d[['step','amount',*BALANCES,'isFraud','isFlaggedFraud']].isin([np.inf,-np.inf]).any().any():
            raise ValueError('Infinite numerical values.')
        if not d.isFraud.isin([0,1]).all() or not d.isFlaggedFraud.isin([0,1]).all():
            raise ValueError('Missing or invalid binary labels.')
        if d.step.isna().any() or (d.step%1!=0).any() or (d.step<0).any():
            raise ValueError('Missing or invalid simulation steps.')
        if d.type.isna().any() or not d.type.isin(TYPES).all():
            raise ValueError('Missing or unexpected transaction types.')
        d['step']=d.step.astype('int64')
        d['isFraud']=d.isFraud.astype('int8')
        d['isFlaggedFraud']=d.isFlaggedFraud.astype('int8')
        _DF=d
    return _DF

def integrity(out):
    d=frame()
    n=len(d); f=int(d.isFraud.sum())
    r={'file':RAW.name,'size_bytes':RAW.stat().st_size,'sha256':SOURCE_HASH,'rows':n,'columns':len(d.columns),
       'dtypes':d.dtypes.astype(str).to_dict(),'missing_values':{k:int(v) for k,v in d.isna().sum().items()},
       'fraud':f,'legitimate':n-f,'fraud_prevalence_pct':100*f/n,
       'negative_amounts':int(d.amount.lt(0).sum()),'zero_amounts':int(d.amount.eq(0).sum()),
       'negative_balances':{c:int(d[c].lt(0).sum()) for c in BALANCES},
       'amount_missing':int(d.amount.isna().sum()),
       'step_min':int(d.step.min()),'step_max':int(d.step.max()),'distinct_observed_steps':int(d.step.nunique()),
       'rows_in_nonmonotonic_step_order':int(d.step.diff().lt(0).sum())}
    dump(out/'integrity.json',r)

def duplicate_ids(out):
    d=frame()
    ids={}
    for c in ['nameOrig','nameDest']:
        count=int(d[c].count()); unique=int(d[c].nunique())
        ids[c]={'unique_nonmissing':unique,'nonmissing':count,'unique_fraction_of_nonmissing':unique/count if count else None}
    dump(out/'duplicates_ids.json',{'exact_parsed_duplicate_rows_after_first':int(d.duplicated().sum()),'account_ids':ids})

def distribution(out):
    d=frame()
    t=d.groupby('type',observed=True).isFraud.agg(total='size',fraud='sum').reindex(TYPES,fill_value=0).astype('int64')
    t['legitimate']=t.total-t.fraud
    t['fraud_rate_pct']=100.0*t.fraud/t.total.replace(0,np.nan)
    t['expected_standard_count']=pd.Series(EXPECTED)
    t['matches_expected']=t.total.eq(t.expected_standard_count)
    s=d.groupby('step').isFraud.agg(total='size',fraud='sum').astype('int64')
    if int(d.step.max())-int(d.step.min()) > 100000:
        raise ValueError('Unexpectedly large simulation step range; investigate before allocating a dense timeline.')
    s=s.reindex(pd.RangeIndex(int(d.step.min()),int(d.step.max())+1,name='step'),fill_value=0)
    s['legitimate']=s.total-s.fraud
    if int(t.total.sum())!=len(d) or int(s.total.sum())!=len(d) or int(t.fraud.sum())!=int(d.isFraud.sum()) or int(s.fraud.sum())!=int(d.isFraud.sum()):
        raise RuntimeError('Grouped counts fail reconciliation with raw totals.')
    s['fraud_rate_pct']=100.0*s.fraud/s.total.replace(0,np.nan)
    for rates in [t.fraud_rate_pct,s.fraud_rate_pct]:
        if not rates.dropna().between(0,100).all(): raise RuntimeError('Invalid prevalence.')
    t.to_csv(out/'fraud_by_type.csv'); s.to_csv(out/'fraud_by_step.csv')
    dump(out/'distribution.json',{'standard_counts_match':bool(len(d)==6362620 and d.isFraud.sum()==8213 and t.matches_expected.all()),
        'unobserved_steps_between_min_and_max':int(s.total.eq(0).sum()),'fraud_outside_transfer_cash_out':int(t.loc[['CASH_IN','DEBIT','PAYMENT'],'fraud'].sum())})
    fig,ax=plt.subplots(3,1,figsize=(11,9),sharex=True,layout='constrained')
    ax[0].plot(s.index,s.total.where(s.total>0),color='#276b86'); ax[0].set_yscale('log'); ax[0].set_ylabel('Transactions (log)')
    ax[1].plot(s.index,s.fraud,color='#8054a0'); ax[1].set_ylabel('Fraud count')
    ax[2].plot(s.index,s.fraud_rate_pct,color='#bd5144'); ax[2].set_ylabel('Fraud rate (%)'); ax[2].set_xlabel('Simulation step (hour)')
    fig.suptitle('PaySim temporal profile; gaps in volume indicate unobserved steps')
    fig.savefig(out/'temporal_profile.png',dpi=160); plt.close(fig)

def flag_rule(out):
    d=frame()
    eligible=d.type.ne('TRANSFER') | d.amount.notna()
    recorded=d.isFlaggedFraud.eq(1)
    hypothetical=d.type.eq('TRANSFER') & d.amount.gt(200000)
    table=pd.crosstab(recorded[eligible],hypothetical[eligible]).reindex(index=[False,True],columns=[False,True],fill_value=0)
    table.index.name='recorded_flag'; table.columns.name='hypothetical_transfer_over_200000'
    table.to_csv(out/'flag_rule_comparison.csv')
    dump(out/'flag_rule.json',{'recorded_flag_count':int(recorded.sum()),
         'recorded_flags_on_fraud':int((recorded & d.isFraud.eq(1)).sum()),
         'hypothetical_rule_count':int(hypothetical.sum()),'rule_comparable_rows':int(eligible.sum()),
         'rule_unassessable_rows':int((~eligible).sum()),
         'recorded_flags_on_legitimate':int((recorded & d.isFraud.eq(0)).sum()),
         'interpretation':'Hypothetical strict TRANSFER amount > 200000, not a reconstruction of the simulator flag.' ,
         'rule_mismatches':int((recorded.ne(hypothetical)&eligible).sum())})

def balance(out):
    d=frame()
    diag=d.loc[d.type.isin(['TRANSFER','CASH_OUT']),['type','isFraud','amount',*BALANCES]]
    rows=[]; errors=[]
    for scope in ['TRANSFER','CASH_OUT','COMBINED']:
        scoped=diag if scope=='COMBINED' else diag.loc[diag.type.eq(scope)]
        for label in [0,1]:
            g=scoped.loc[scoped.isFraud.eq(label)]
            for c in BALANCES:
                v=g[c].dropna()
                rows.append({'scope':scope,'isFraud':label,'column':c,'nonmissing':len(v),
                             'zero_pct':100*float(v.eq(0).mean()) if len(v) else None,
                             'median':float(v.median()) if len(v) else None})
            eligible=g[['oldbalanceOrg','amount','newbalanceOrig']].notna().all(axis=1)
            v=g.loc[eligible]
            # Arithmetic residual, NOT standalone proof of fraud or leakage.
            mismatch=(v.oldbalanceOrg-v.amount-v.newbalanceOrig).abs().gt(0.01)
            k=int(mismatch.sum()); n=len(v)
            errors.append({'scope':scope,'isFraud':label,'total':len(g),'assessable':n,
                           'unassessable':len(g)-n,'inconsistent':k,'inconsistency_pct':100*k/n if n else None})
    b=pd.DataFrame(rows); e=pd.DataFrame(errors)
    b.to_csv(out/'balance_diagnostics.csv',index=False)
    e.to_csv(out/'origin_balance_inconsistency.csv',index=False)
    dump(out/'balance.json',{'scope':'TRANSFER and CASH_OUT; separate and pooled','tolerance':0.01,
                            'origin_balance_inconsistency':errors,'interpretation':'Arithmetic diagnostics only. All balance variables excluded from modelling.'})
    p=e.pivot(index='scope',columns='isFraud',values='inconsistency_pct').reindex(['TRANSFER','CASH_OUT','COMBINED'])
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    # Explicit bars also allow an entirely missing diagnostic to produce a valid empty plot.
    x=np.arange(len(p))
    for label,offset,color,name in [(0,-0.18,'#276b86','Legitimate'),(1,0.18,'#bd5144','Fraud')]:
        ax.bar(x+offset,p[label].astype(float),width=0.36,color=color,label=name)
    ax.set_xticks(x,p.index); ax.set_ylim(0,100)
    ax.set_ylabel('Inconsistency among assessable rows (%)'); ax.set_title('Origin balance arithmetic diagnostic')
    ax.legend(); fig.savefig(out/'balance_diagnostics.png',dpi=160); plt.close(fig)

def summary(out):
    require(sha256(RAW)==SOURCE_HASH, 'Source changed during audit')
    result={'audit_revision':'stage0_v1_4', 'run_kind':'reproduction', 'source_sha256_unchanged':True}
    for stage,f in [('01_integrity','integrity.json'),('02_duplicates_ids','duplicates_ids.json'),('03_distribution','distribution.json'),('04_flag_rule','flag_rule.json'),('05_balance','balance.json')]:
        result.update(read_json(RUN/stage/f))
    result.pop('interpretation',None)
    result['flag_rule_interpretation']=read_json(RUN/'04_flag_rule'/'flag_rule.json')['interpretation']
    result['balance_interpretation']=read_json(RUN/'05_balance'/'balance.json')['interpretation']
    result['feature_policy']=FEATURE_POLICY
    zero=frame().loc[frame()['amount'].eq(0), ['step','type','amount','isFraud']].copy()
    zero_distribution=zero.groupby(['type','isFraud'],observed=True).size().reset_index(name='count')
    import json
    result['zero_amount_diagnostics']={'total':int(len(zero)), 'fraudulent':int(zero.isFraud.sum()), 'legitimate':int(zero.isFraud.eq(0).sum()), 'distribution':json.loads(zero_distribution.to_json(orient='records')), 'decision':'Retain all zero-amount transactions.'}
    require(result['standard_counts_match'] and result['rows']==6362620 and result['fraud']==8213 and result['step_min']==1 and result['step_max']==743, 'Unexpected dataset profile')
    require(len(zero)==16 and int(zero.isFraud.sum())==16 and zero.type.eq('CASH_OUT').all(), 'Unexpected zero-amount profile')
    require(not any(result['missing_values'].values()) and result['exact_parsed_duplicate_rows_after_first']==0 and result['rows_in_nonmonotonic_step_order']==0 and result['unobserved_steps_between_min_and_max']==0 and result['negative_amounts']==0 and not any(result['negative_balances'].values()), 'Integrity reference differs')
    require(result['fraud_outside_transfer_cash_out']==0 and result['recorded_flag_count']==16 and result['recorded_flags_on_fraud']==16 and result['hypothetical_rule_count']==409110 and result['rule_mismatches']==409094, 'Flag or type reference differs')
    pooled={r['isFraud']:r['inconsistent'] for r in result['origin_balance_inconsistency'] if r['scope']=='COMBINED'}
    require(pooled=={0:2500006,1:45}, 'Balance reference differs')
    result['limitations']=['Synthetic dataset; no real-bank generalisation established.', 'Balance diagnostics do not prove causal leakage; strong separation is consistent with a simulator artefact.', 'Fraud prevalence changes alone do not establish concept drift.', 'Recorded flag does not establish the full simulator rule.', 'No rows deleted; no model fitted.']
    result['audit_review_status']='Reproduction output; not a new historical human approval.'
    result['summary_environment']=environment()
    dump(out/'audit_summary.json',result)
    zero_distribution.to_csv(out/'zero_amount_distribution.csv',index=False)
    (out/'audit_report.md').write_text('# Stage 0 reproduction — PaySim audit\n\n' + f"Rows: {result['rows']:,}; frauds: {result['fraud']:,}\n\n" + 'Predictors: type and amount only. Step for chronology only.\n\n' + '\n'.join('- '+s for s in result['limitations'])+'\n',encoding='utf-8')


def make_engine(root):
    from . import config, checkpoints
    context={'revision':'stage0_v1_4_reproduction', 'source_sha256':EXPECTED_HASH, 'environment':environment(), 'code_sha256':{p.name:sha256(p) for p in [Path(__file__),Path(config.__file__),Path(checkpoints.__file__)]}}
    return Checkpoints(root,context,EXPECTED_FILES,DEPENDENCIES)


def main():
    global RAW,RUN,SOURCE_HASH
    RAW,root=cli(__doc__)
    RUN=root/'stage0'
    SOURCE_HASH=EXPECTED_HASH
    engine=make_engine(RUN)
    for name,fn in zip(NAMES,[integrity,duplicate_ids,distribution,flag_rule,balance,summary]):
        engine.run(name,fn)
    require(sha256(RAW)==SOURCE_HASH and all(engine.verified(n) for n in NAMES),'Final audit verification failed')
    engine.status()

if __name__=='__main__':
    main()
