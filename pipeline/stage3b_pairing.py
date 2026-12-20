"""Historical pairing audit; only train/validation, no feature construction or model fitting.
Account keys are temporary in-memory equality encodings; exports are aggregate only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from .config import sha256, load, dump, require, EXPECTED_HASH as SOURCE_HASH, FILENAME, SPLITS, COUNTS, environment
from .checkpoints import Checkpoints
from . import stage1_split, stage3a_shap

DEV=['train','validation']
WINDOWS=[1,24,168]
SEED=42
KEY=np.dtype([('account','<i8'),('cents','<i8'),('step','<i8')])
TIMINGS=['past_1','past_24','past_168','all_past','same_step','subsequent_in_partition']
FIGS=['Figure_01_Past_Matching_Coverage','Figure_02_Account_Linked_Timing']
FILES={'01_verify':{'verification.json'},'02_pairing_audit':{'coverage.csv','temporal_patterns.csv','fraud_to_fraud_retrospective.csv','audit.json'},'03_figures':{f'{n}.{e}' for n in FIGS for e in ['png','pdf','svg']}|{'figure_manifest.json'},'04_summary':{'stage3b_pairing_summary.json','stage3b_pairing_report.md'}}
NAMES=list(FILES)
DEPS={n:NAMES[max(0,i-1):i] for i,n in enumerate(NAMES)}


def cents(a):
    v=np.asarray(a,dtype=float)*100;rounded=np.rint(v)
    require(np.isfinite(v).all() and (v>=0).all() and (np.abs(v-rounded)<=1e-4).all() and (rounded<2**53).all(),'Non-cent-valued or invalid amount; stop instead of fuzzy matching.')
    return rounded.astype(np.int64)

def keys(a,c,s):
    k=np.empty(len(c),dtype=KEY);k['account']=a;k['cents']=c;k['step']=s;return k

def match_counts(ta,tc,ts,qa,qc,qs,qend):
    # Label-free source index, no query labels accepted by this function.
    k=np.sort(keys(ta,tc,ts),order=['account','cents','step'])
    def at(bound):return np.searchsorted(k,keys(qa,qc,bound),side='left')
    lo=at(qs); hi=at(qs+1)
    result={f'past_{w}':lo-at(np.maximum(1,qs-w)) for w in WINDOWS}
    result['all_past']=lo-at(np.ones_like(qs));result['same_step']=hi-lo
    result['subsequent_in_partition']=at(qend+1)-hi
    require(all((v>=0).all() for v in result.values()),'Negative candidate count.')
    require((result['past_1']<=result['past_24']).all() and (result['past_24']<=result['past_168']).all() and (result['past_168']<=result['all_past']).all(),'Window monotonicity failed.')
    return result

def brute_one(ta,tc,ts,a,c,t,end):
    h=ts[(ta==a)&(tc==c)]
    return {**{f'past_{w}':int(((h>=t-w)&(h<t)).sum()) for w in WINDOWS},'all_past':int((h<t).sum()),'same_step':int((h==t).sum()),'subsequent_in_partition':int(((h>t)&(h<=end)).sum())}

def check_oracle(ta,tc,ts,qa,qc,qs,qe,counts,indices):
    for i in indices:
        b=brute_one(ta,tc,ts,qa[i],qc[i],qs[i],qe[i]);require(all(int(counts[k][i])==v for k,v in b.items()),f'Independent oracle mismatch at query {i}.')

def synthetic_oracle():
    # Deliberate collisions in amount, other accounts, repeated candidates, same step and future cutoff.
    a=np.array([1,1,1,1,2,1,1,1]);c=np.array([100]*7+[200]);t=np.array([1,2,25,25,25,26,169,25]);qa=np.array([1,2,1,3]);qc=np.array([100,100,200,100]);qt=np.array([25,25,25,25]);qe=np.array([26,26,26,26]);z=match_counts(a,c,t,qa,qc,qt,qe)
    check_oracle(a,c,t,qa,qc,qt,qe,z,range(len(qa)));require(z['past_24'][0]==2 and z['same_step'][0]==2 and z['subsequent_in_partition'][0]==1,'Boundary test failed.')
    perm=np.array([7,2,0,6,1,3,5,4]);zz=match_counts(a[perm],c[perm],t[perm],qa,qc,qt,qe);require(all(np.array_equal(z[k],zz[k]) for k in TIMINGS),'Row permutation failed.')
    z2=match_counts(a,c,np.where(t>=25,t+10,t),qa,qc,qt,qe);require(all(np.array_equal(z[k],z2[k]) for k in TIMINGS if k.startswith('past') or k=='all_past'),'Future/current perturbation changed past counts.')
    print('PASS: independent oracle, same-step exclusion, window boundaries, account collision, future cutoff, permutation and future perturbation.')

def read_development():
    blocks=[];offset=0;last=0
    for b in pd.read_csv(RAW,usecols=['step','type','amount','nameOrig','nameDest'],dtype={'step':'int16','type':'string','amount':'float64','nameOrig':'string','nameDest':'string'},float_precision='round_trip',chunksize=400000):
        require(b.step.is_monotonic_increasing and int(b.step.iloc[0])>=last,'Raw step order invalid.');last=int(b.step.iloc[-1]);keep=b.step.le(336);take=keep&b.type.isin(['TRANSFER','CASH_OUT'])
        d=b.loc[take].copy();d.insert(0,'source_row_id',offset+np.flatnonzero(take.to_numpy()));blocks.append(d);offset+=len(b)
        if not keep.all():break
    x=pd.concat(blocks,ignore_index=True);del blocks
    require(x.notna().all().all() and x.source_row_id.is_unique and x.source_row_id.is_monotonic_increasing,'Invalid development rows.')
    labs=[];part=[]
    for p in DEV:
        d=pd.read_csv(S1/'02_export'/f'{p}.csv',float_precision='round_trip');m=pd.read_csv(S1/'02_export'/f'{p}_metadata.csv');q=x.loc[x.step.between(*SPLITS[p])]
        require(d.columns.tolist()==['type','amount','isFraud'] and m.columns.tolist()==['source_row_id','step'],'Stage 1 schema mismatch.')
        require((len(q),int(d.isFraud.sum()))==COUNTS[p] and len(m)==len(q),'Stage 1 counts mismatch.')
        require(np.array_equal(q.source_row_id,m.source_row_id) and np.array_equal(q.step,m.step) and np.array_equal(q.type,d.type) and np.array_equal(q.amount,d.amount),'Stage 1 source alignment failed.')
        labs.append(d.isFraud.to_numpy(dtype=np.int8));part.append(np.full(len(d),p,dtype=object))
    x['isFraud']=np.concatenate(labs);x['partition']=np.concatenate(part);return x

def audit(out):
    x=read_development();t=x[x.type.eq('TRANSFER')];q=x[x.type.eq('CASH_OUT')].reset_index(drop=True); print('TRANSFER rows:',len(t),'CASH_OUT rows:',len(q))
    tc=cents(t.amount);qc=cents(q.amount);ts=t.step.to_numpy(dtype=np.int64);qs=q.step.to_numpy(dtype=np.int64);qe=np.where(q.partition.eq('train'),288,336)
    # Joint factorisation is equality encoding only; integer codes never exported or fitted.
    ac,_=pd.factorize(pd.concat([t.nameDest,q.nameOrig],ignore_index=True),sort=False);ta=ac[:len(t)].astype(np.int64);qa=ac[len(t):].astype(np.int64);require((ac>=0).all(),'Missing grouping key.');del ac,x
    rng=np.random.default_rng(SEED);ix=[]
    for p in DEV:
        for y in [0,1]:
            g=np.flatnonzero(q.partition.eq(p).to_numpy()&q.isFraud.eq(y).to_numpy());ix.extend(rng.choice(g,min(16,len(g)),replace=False).tolist())
    arrays={};coverage=[];patterns=[]
    for mode,ta0,qa0 in [('amount_only',np.zeros_like(ta),np.zeros_like(qa)),('account_linked',ta,qa)]:
        print('Matching:',mode,flush=True);counts=match_counts(ta0,tc,ts,qa0,qc,qs,qe);check_oracle(ta0,tc,ts,qa0,qc,qs,qe,counts,ix);arrays[mode]=counts
        for p in DEV:
            for y in [0,1]:
                for cohort,cm in [('all',np.ones(len(q),bool)),('excluding_exact_10M',qc!=1000000000),('exact_10M',qc==1000000000)]:
                    m=q.partition.eq(p).to_numpy()&q.isFraud.eq(y).to_numpy()&cm;n=int(m.sum())
                    for timing,z in counts.items():
                        a=z[m];matched=int((a>0).sum());unique=int((a==1).sum());multi=int((a>1).sum());coverage.append({'partition':p,'isFraud':y,'cohort':cohort,'mode':mode,'timing':timing,'n_cashout':n,'matched':matched,'unique_candidate':unique,'multiple_candidates':multi,'unmatched':n-matched,'coverage':matched/n if n else np.nan,'median_candidates_if_matched':float(np.median(a[a>0])) if matched else np.nan,'max_candidates':int(a.max()) if n else 0,'predictor_eligible':timing not in ['same_step','subsequent_in_partition']})
                    past=counts['all_past'][m]>0;same=counts['same_step'][m]>0;future=counts['subsequent_in_partition'][m]>0
                    for label,mask in [('any_past',past),('same_step_only_no_past_or_future',~past&same&~future),('later_only_no_past_or_same',~past&~same&future),('same_and_later_but_no_past',~past&same&future),('no_observed_candidate',~past&~same&~future)]:
                        nn=int(mask.sum());patterns.append({'partition':p,'isFraud':y,'cohort':cohort,'mode':mode,'pattern':label,'n_cashout':n,'count':nn,'fraction':nn/n if n else np.nan})
    for k in TIMINGS:require((arrays['account_linked'][k]<=arrays['amount_only'][k]).all(),'Account linkage exceeds amount-only candidates.')
    # Separate retrospective label oracle: fraud-to-fraud candidate matching, NEVER a feature.
    isft=t.isFraud.eq(1).to_numpy();fc=match_counts(ta[isft],tc[isft],ts[isft],qa,qc,qs,qe);fr=[]
    for p in DEV:
        for y in [0,1]:
            m=q.partition.eq(p).to_numpy()&q.isFraud.eq(y).to_numpy();n=int(m.sum())
            for k in TIMINGS:
                require((fc[k]<=arrays['account_linked'][k]).all(),'Label-restricted candidates exceed label-free candidates.')
                hit=int((fc[k][m]>0).sum());fr.append({'partition':p,'cashout_isFraud':y,'timing':k,'n_cashout':n,'has_fraud_transfer_candidate':hit,'fraction':hit/n if n else np.nan,'predictor_eligible':False})
    cv=pd.DataFrame(coverage);pt=pd.DataFrame(patterns);require((pt.groupby(['partition','isFraud','cohort','mode'])['count'].sum()==pt.groupby(['partition','isFraud','cohort','mode']).n_cashout.first()).all(),'Temporal categories do not reconcile.')
    cv.to_csv(out/'coverage.csv',index=False);pt.to_csv(out/'temporal_patterns.csv',index=False);pd.DataFrame(fr).to_csv(out/'fraud_to_fraud_retrospective.csv',index=False)
    require(sha256(RAW)==SOURCE_HASH and sha256(A3_REVIEW)==A3_HASH,'Source or prior approval changed.')
    dump(out/'audit.json',{'source_rows_exactly_aligned_with_stage1':True,'raw_amounts_cent_valued':True,'source_rows_development':int(len(t)+len(q)),'transfer_rows':len(t),'cashout_rows':len(q),'cashout_partition_counts':q.groupby('partition').size().astype(int).to_dict(),'oracle_queries_per_mode':len(ix),'oracle_query_seed':SEED,'synthetic_boundary_and_invariance_tests_passed':True,'window_bounds_passed':True,'account_link_subset_passed':True,'temporal_categories_reconciled':True,'same_and_future_diagnostics_forbidden_as_predictors':True,'future_right_censoring':'Partition end; validation past may use training, training subsequent cannot use validation.','no_row_level_artifacts':True,'no_models_trained':True,'holdouts_not_analysed':True,'limitations':['Candidate matches do not establish pairing; repeated amounts and many-to-many links may create ambiguity.','Same-step order unknown; same-hour and future matching cannot be used for real-time prediction.','Fraud-to-fraud result is retrospective label-assisted evidence only.','CASH_OUT query features cannot identify the preceding TRANSFER prospectively.','PaySim is synthetic.']})

def figures(out):
    cv=pd.read_csv(RUN/'02_pairing_audit'/'coverage.csv');pt=pd.read_csv(RUN/'02_pairing_audit'/'temporal_patterns.csv');cap={}
    def save(fig,i,caption):
        name=FIGS[i];cap[name]=caption;fig.text(.5,-.04,caption,ha='center',va='top',fontsize=8,color='#53606C')
        for e in ['png','pdf','svg']:fig.savefig(out/f'{name}.{e}',dpi=300,bbox_inches='tight',pad_inches=.18,facecolor='white')
        plt.close(fig)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig,axs=plt.subplots(2,2,figsize=(11,7),sharey=True,layout='constrained');tim=['past_1','past_24','past_168','all_past'];xx=np.arange(4)
        for row,p in enumerate(DEV):
            for col,mode in enumerate(['amount_only','account_linked']):
                ax=axs[row,col]
                for y,color,mark in [(0,'#0072B2','o'),(1,'#D55E00','s')]:
                    d=cv[(cv.partition==p)&(cv.cohort=='all')&(cv['mode']==mode)&(cv.isFraud==y)].set_index('timing').loc[tim];ax.plot(xx,d.coverage,marker=mark,color=color,linewidth=1.8,label=f'{"Fraud" if y else "Legitimate"} (n={int(d.n_cashout.iloc[0]):,})')
                ax.set_xticks(xx,['1h','24h','168h','All past']);ax.set_ylim(0,1.05);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2);ax.set_title(f'{p.title()} | {mode.replace("_"," ")}',loc='left',fontweight='bold');ax.legend(frameon=False,fontsize=8)
                if col==0:ax.set_ylabel('CASH_OUT with ≥1 candidate')
        fig.suptitle('Strictly earlier TRANSFER matching coverage',fontweight='bold',fontsize=14);save(fig,0,'Train and validation CASH_OUT rows; exact amount in cents; account-linked = prior destination matches current origin. No model fitted.')
        fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharey=True);fig.subplots_adjust(left=.12,right=.98,bottom=.25,top=.82,wspace=.20);patterns=['any_past','same_step_only_no_past_or_future','later_only_no_past_or_same','same_and_later_but_no_past','no_observed_candidate'];labels=['Any past','Same step only','Later only','Same + later, no past','No candidate'];colors=['#009E73','#E69F00','#D55E00','#CC79A7','#AAB2BD']
        for ax,p in zip(axs,DEV):
            left=np.zeros(2);base=pt[(pt.partition==p)&(pt.cohort=='all')&(pt['mode']=='account_linked')]
            for patt,lab,color in zip(patterns,labels,colors):
                d=base[base.pattern==patt].set_index('isFraud').loc[[0,1]];vals=d.fraction.fillna(0).to_numpy();bars=ax.barh([0,1],vals,left=left,color=color,label=lab,height=.5)
                for j,z in enumerate(vals):
                    if z>=.08:ax.text(left[j]+z/2,j,f'{z:.1%}',ha='center',va='center',fontsize=9,color='#17212B')
                left+=vals
            ax.set_yticks([0,1],['Legitimate','Fraud']);ax.set_ylim(1.5,-.5);ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1));nn=base.groupby('isFraud').n_cashout.first();ax.set_title(f'{p.title()} | n={int(nn.sum()):,}, fraud={int(nn.loc[1]):,}',loc='left',fontweight='bold');ax.set_xlabel('Fraction of CASH_OUT transactions');ax.grid(axis='x',alpha=.15)
        handles,labels2=axs[0].get_legend_handles_labels();fig.legend(handles,labels2,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False,fontsize=8)
        fig.suptitle('Account-linked candidate timing: eligible past vs retrospective matches',fontweight='bold',fontsize=13);save(fig,1,'Equal amount and intermediate account; same/later categories are descriptive only, never predictors; later search ends at partition boundary.')
    dump(out/'figure_manifest.json',{'captions':cap,'png_dpi':300,'formats':['PNG','PDF','SVG'],'audit_checkpoint_sha256':sha256(RUN/'02_pairing_audit'/'_COMPLETE.json')})

def summary(out):
    audit_data=load(RUN/'02_pairing_audit'/'audit.json');cv=pd.read_csv(RUN/'02_pairing_audit'/'coverage.csv');pt=pd.read_csv(RUN/'02_pairing_audit'/'temporal_patterns.csv')
    result={'revision':'stage3b_pairing_audit_v1_0','protocol':POLICY,'protocol_sha256':PH,'stage3a_approval_sha256':A3_HASH,'audit':audit_data,'selected_descriptive_coverage':json.loads(cv[(cv.cohort=='all')&cv.timing.isin(['past_24','all_past','same_step'])].to_json(orient='records')),'account_linked_temporal_patterns':json.loads(pt[(pt.cohort=='all')&(pt['mode']=='account_linked')].to_json(orient='records')),'checkpoint_hashes':{n:sha256(RUN/n/'_COMPLETE.json') for n in NAMES[:-1]},'status':'Historical pairing audit reproduction; original rejected feature policy unchanged.','feature_construction_authorised':False,'model_training_authorised':False,'holdout_evaluation_authorised':False}
    dump(out/'stage3b_pairing_summary.json',result)
    lines=['# Stage 3B-I — Transaction pairing audit','',result['status'],'','## Coverage by partition, class and matching method','', '| Partition | Fraud label | Mode | Timing | Matched | CASH_OUT n | Coverage |','|---|---:|---|---|---:|---:|---:|']
    for r in result['selected_descriptive_coverage']:lines.append(f"| {r['partition']} | {r['isFraud']} | {r['mode']} | {r['timing']} | {r['matched']} | {r['n_cashout']} | {r['coverage']:.4f} |")
    lines+=['','## Review limitations']+['- '+x for x in audit_data['limitations']]+['','## Next gate','Compare original locked evidence. Pairing features remain rejected; no training or holdout evaluation authorised.']
    (out/'stage3b_pairing_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def main():
    global RAW,S1,RUN,A3_REVIEW,A3_HASH,POLICY,PH
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--review-sha256',required=True)
    args=parser.parse_args()
    data=args.data_dir.resolve(); output=args.output_dir.resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parents[1]) and not output.is_relative_to(data) and not data.is_relative_to(output),'Use private output separate from source and data.')
    RAW=data/FILENAME
    require(sha256(RAW)==SOURCE_HASH,'Raw source differs.')
    root=output/'paysim_reproduction_v1'/SOURCE_HASH
    S1=root/'stage1'; RUN=root/'stage3b_pairing'
    A3_REVIEW=root/'stage3a_reproduction_review.json'; A3_HASH=args.review_sha256
    require(sha256(A3_REVIEW)==A3_HASH,'Stage 3A reproduction review changed.')
    r=load(A3_REVIEW)
    require(r['status']=='APPROVED_EXACT_NUMERICAL_EQUIVALENCE' and r['source_sha256']==SOURCE_HASH and r['next_authorised_stage']=='P1R.7_STAGE3B_I_PAIRING_AUDIT_REPRODUCTION' and r['new_feature_construction_authorised'] is False and r['new_model_training_authorised'] is False and r['new_holdout_evaluation_authorised'] is False,'Pairing audit authorisation not valid.')
    sh=root/'stage3a_shap'
    require(set(r['reproduced_checkpoint_hashes'])==set(stage3a_shap.NAMES),'SHAP checkpoint inventory mismatch.')
    for name,h in r['reproduced_checkpoint_hashes'].items():
        require(sha256(sh/name/'_COMPLETE.json')==h,'SHAP checkpoint changed.')
    sh_marker=load(sh/'06_summary'/'_COMPLETE.json')
    require(Checkpoints(sh,sh_marker['context'],stage3a_shap.FILES,stage3a_shap.DEPS).verified('06_summary'),'Stage 3A chain invalid.')
    s1_marker=load(S1/'04_summary'/'_COMPLETE.json')
    require(Checkpoints(S1,s1_marker['context'],stage1_split.FILES,stage1_split.DEPS).verified('04_summary'),'Stage 1 chain invalid.')
    require(sha256(S1/'02_export'/'_COMPLETE.json')==load(sh/'02_validation'/'_COMPLETE.json')['context']['validation_export_sha256'],'Stage 1 input not bound to SHAP reproduction.')
    POLICY={'revision':'stage3b_pairing_audit_v1_0_reproduction','source_sha256':SOURCE_HASH,'stage3a_reproduction_review_sha256':A3_HASH,'development_steps':[1,336],'candidate_queries':'CASH_OUT rows only','candidate_history':'TRANSFER rows only','match_amount':'Exact integer cents; verify raw amounts are cent-valued, no fuzzy matching','match_modes':['amount_only','account_linked'],'account_link':'Earlier TRANSFER nameDest equals current CASH_OUT nameOrig; raw IDs are temporary grouping keys only','past_windows':[1,24,168],'past_window_definition':'t-N <= s < t; all_past uses s<t; previous train transactions available to validation','same_hour':'s=t, retrospective only','subsequent':'t<s<=partition end (288 or 336), retrospective only, right censored; train future diagnostics never access validation','labels':'Stage 1 labels used only to stratify aggregate results and separately audit fraud-to-fraud candidate associations; never a matching predictor input','audit_grouping':['partition','isFraud','all/excluding_10M/exact_10M'],'no_row_level_outputs':True,'holdout_rule':'No test or stress features/analysis; integrity hashes only','feature_policy_status':'Original rejection remains locked; no new feature construction or training authorised'}
    PH=hashlib.sha256(json.dumps(POLICY,sort_keys=True).encode()).hexdigest()
    context={'protocol':POLICY,'protocol_sha256':PH,'environment':environment(),'code_sha256':sha256(Path(__file__)),'stage1_summary_sha256':sha256(S1/'04_summary'/'_COMPLETE.json')}
    synthetic_oracle()
    E=Checkpoints(RUN,context,FILES,DEPS)
    E.run('01_verify',lambda out:dump(out/'verification.json',context))
    E.run('02_pairing_audit',audit)
    E.run('03_figures',figures)
    E.run('04_summary',summary)
    require(all(E.verified(n) for n in NAMES),'Pairing checkpoint integrity failure.')
    require(context['stage1_summary_sha256']==sha256(S1/'04_summary'/'_COMPLETE.json') and sha256(RAW)==SOURCE_HASH and sha256(A3_REVIEW)==A3_HASH,'Protected input changed.')
    E.status()
    print('Historical pairing audit reproduced; independent reference comparison pending. No training, feature construction or holdout evaluation.')

if __name__=='__main__':
    main()
